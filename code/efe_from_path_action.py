"""Expected free energy from the path action (doc 60; recovery-spine row 6).

Run:  /usr/bin/python3 efe_from_path_action.py > ../results/efe_from_path_action.out.txt

Setting (exact, linear-Gaussian, discrete time dt, horizon T, x_0 given):
  passive path measure P0:   x_{n+1} = A x_n + w_n,            w ~ N(0, Sw), Sw = 2 Gamma kT dt
  policy pi (a force):       x_{n+1} = A x_n + B u_n(x_n) + w_n  (u = displacement = drift x dt)
  outcomes:                  o_n ~ N(C x_n, R(x_n))
  preferences:               p~(o) = N(o*, Sp)   (in Friston's self-consistent case: the steady-state
                                                  blanket density; doc 57: -ln p~ = holding work / kT)
  expected surprise of a path:   eps[x] = sum_n dt * E_{p(o|x_n)}[-ln p~(o)]       (quadratic in x)
  preferred state-path measure:  P~ = P0 e^{-eps} / Z            (path-space Boltzmann; energy =
                                                  path action -ln P0 + eps)
  EFE (risk over states + ambiguity; Da Costa et al. 2020; Parr, Pezzulo & Friston 2022):
        G(pi) = KL[Q_pi || P~] + Amb(pi),   Amb = sum_n dt * E_Q H[p(o|x_n)].

CLAIM (doc 60 s2):
  (a) Path-space Gibbs identity: KL[Q_pi || P~] = E_Q eps + KL[Q_pi || P0] + ln Z   (any pi), so
        G(pi) = { E_Q eps + KL[Q_pi||P0] }  -  (-ln Z)  +  Amb(pi)
              = Kappen control free energy  -  path free energy  +  ambiguity.
  (b) Girsanov: KL[Q_pi || P0] = sum_n 1/2 E (B u)^T Sw^-1 (B u) = sum dt v^2/(4 Gamma kT): the
      control force's dissipation (x 1/4, units kT). No free metric: the noise sets it (FDT).
  (c) Kappen: min_pi {E eps + KL} >= -ln Z (Gibbs variational on path space; Lean doc 42), with
      equality in the continuum limit iff the control acts through every noisy direction.
  (d) Ambiguity is policy-independent for constant R (EFE -> pure KL control, no curiosity);
      with state-dependent R it pulls the policy towards precise sensing (epistemic term).

E1  (a), (b) for random time-varying linear feedback policies, all terms computed independently
    (stacked path Gaussians vs moment sums vs Girsanov sum); KL[Q||P~] >= 0.
E2  (c) full actuation: optimal policy (Riccati) gap J* + ln Z = KL[Q*||P~] -> 0 as dt -> 0,
    first order (discrete-time tilts also reshape transition covariance; a force cannot).
E3  (c) negative control: 2-D, noise in both directions, force only on one (FDT channel mismatch):
    gap stays finite as dt -> 0.
E4  -ln Z by Monte Carlo over passive paths vs closed form.
E5  EFE is not the expected future VFE: E[VFE after observing] = G + I(X;O), I > 0
    (Millidge, Tschantz & Buckley 2021); the path derivation does not use expected VFE.
E6  (d): constant R -> Amb identical across policies (control); R(x) = R0 + r1 (x - xs)^2 -> Amb
    minimised near xs and the G-optimal set point moves towards xs.
"""
import numpy as np
from numpy.linalg import inv, slogdet, solve
import os

rng = np.random.default_rng(60)
OUT = []


def log(s):
    print(s)
    OUT.append(s)


# ---------------------------------------------------------------- machinery
def stack(A, B, Sw, x0, Ls, ls):
    """Path X = (x_1..x_N) under x_{n+1} = (A + B L_n) x_n + B l_n + w_n: stacked mean, cov, per-step moments."""
    d, N = A.shape[0], len(Ls)
    F = [A + B @ L for L in Ls]
    g = [B @ l for l in ls]
    means, covs = [x0.copy()], [np.zeros((d, d))]
    for n in range(N):
        means.append(F[n] @ means[-1] + g[n])
        covs.append(F[n] @ covs[-1] @ F[n].T + Sw)
    S = np.zeros((N * d, N * d))
    for i in range(1, N + 1):
        P = covs[i]
        S[(i - 1) * d:i * d, (i - 1) * d:i * d] = P
        for j in range(i + 1, N + 1):
            P = F[j - 1] @ P
            S[(j - 1) * d:j * d, (i - 1) * d:i * d] = P
            S[(i - 1) * d:i * d, (j - 1) * d:j * d] = P.T
    return np.concatenate(means[1:]), S, means, covs


def kl_gauss(m1, S1, m2, S2):
    k = len(m1)
    S2i = inv(S2)
    dm = m2 - m1
    return 0.5 * (np.trace(S2i @ S1) + dm @ S2i @ dm - k + slogdet(S2)[1] - slogdet(S1)[1])


def eps_stacked(N, dt, M, b, c):
    d = M.shape[0]
    Mb = np.kron(np.eye(N), dt * M)
    bb = np.tile(dt * b, N)
    return Mb, bb, N * dt * c


def neg_lnZ(m0, S0, Mb, bb, cb):
    S0i = inv(S0)
    Lam = S0i + Mb
    eta = S0i @ m0 + bb
    return (0.5 * slogdet(np.eye(len(m0)) + S0 @ Mb)[1] - 0.5 * eta @ solve(Lam, eta)
            + 0.5 * m0 @ S0i @ m0 + cb)


def tilted(m0, S0, Mb, bb):
    St = inv(inv(S0) + Mb)
    return St @ (inv(S0) @ m0 + bb), St


def cost_terms(B, Sw, Ls, ls, means, covs, dt, M, b, c):
    """E_Q eps (moment sum) and Girsanov sum of 1/2 E (Bu)^T Sw^-1 (Bu)."""
    Ru = B.T @ inv(Sw) @ B
    Eeps = sum(dt * (0.5 * np.trace(M @ (covs[n] + np.outer(means[n], means[n]))) - b @ means[n] + c)
               for n in range(1, len(means)))
    gir = 0.0
    for n, (L, l) in enumerate(zip(Ls, ls)):
        m, P = means[n], covs[n]
        Eu = L @ m + l
        Cu = L @ P @ L.T
        gir += 0.5 * (np.trace(Ru @ Cu) + Eu @ Ru @ Eu)
    return Eeps, gir


def riccati(A, B, Sw, x0, N, dt, M, b, c):
    """Optimal Markov force for E eps + KL[Q||P0]; returns policy and optimal cost J*."""
    Ru = B.T @ inv(Sw) @ B
    P, p, r = dt * M, dt * b, dt * c
    Ls, ls = [None] * N, [None] * N
    for n in range(N - 1, -1, -1):
        Hxx = A.T @ P @ A; Hxu = A.T @ P @ B; Huu = B.T @ P @ B + Ru
        hx = A.T @ p; hu = B.T @ p
        L = -solve(Huu, Hxu.T); l = solve(Huu, hu)
        Ls[n], ls[n] = L, l
        Pn = Hxx - Hxu @ solve(Huu, Hxu.T)
        pn = hx - Hxu @ solve(Huu, hu)
        rn = r + 0.5 * np.trace(P @ Sw) - 0.5 * hu @ solve(Huu, hu)
        if n >= 1:
            Pn, pn, rn = Pn + dt * M, pn + dt * b, rn + dt * c
        P, p, r = Pn, pn, rn
    J = 0.5 * x0 @ P @ x0 - p @ x0 + r
    return Ls, ls, J


def quad_cost(C, ostar, Sp, R0, r1=0.0, xs=0.0):
    """E_{N(o; Cx, R(x))}[-ln N(o; o*, Sp)] for scalar o, R(x) = R0 + r1 (x - xs)^2 (r1 only for scalar x)."""
    Spi = 1.0 / Sp
    M = Spi * (C.T @ C) + Spi * r1 * np.eye(C.shape[1])
    b = Spi * (C.T @ ostar) + Spi * r1 * xs * np.ones(C.shape[1])
    c = 0.5 * Spi * (ostar @ ostar + R0 + r1 * xs ** 2) + 0.5 * np.log(2 * np.pi * Sp)
    return M, b, c


def scalar_model(dt, theta=1.0, Gam=0.5, kT=1.0):
    A = np.array([[1 - theta * dt]]); B = np.eye(1); Sw = np.array([[2 * Gam * kT * dt]])
    return A, B, Sw


T = 2.0
x0s = np.array([0.0])
C1 = np.eye(1); ostar = np.array([1.5]); Sp, R0 = 0.3, 0.2

# ---------------------------------------------------------------- E1
dt = 0.05; N = int(round(T / dt))
A, B, Sw = scalar_model(dt)
M, b, c = quad_cost(C1, ostar, Sp, R0)
m0, S0, _, _ = stack(A, B, Sw, x0s, [np.zeros((1, 1))] * N, [np.zeros(1)] * N)
Mb, bb, cb = eps_stacked(N, dt, M, b, c)
nlZ = neg_lnZ(m0, S0, Mb, bb, cb)
mt, St = tilted(m0, S0, Mb, bb)
amb = N * dt * 0.5 * np.log(2 * np.pi * np.e * R0)
errs = []
for trial in range(6):
    Ls = [rng.normal(scale=0.3, size=(1, 1)) * dt * 5 for _ in range(N)]
    ls = [rng.normal(scale=0.5, size=1) * dt * 5 for _ in range(N)]
    mq, Sq, means, covs = stack(A, B, Sw, x0s, Ls, ls)
    KLt = kl_gauss(mq, Sq, mt, St)
    KL0 = kl_gauss(mq, Sq, m0, S0)
    Eeps, gir = cost_terms(B, Sw, Ls, ls, means, covs, dt, M, b, c)
    G1 = KLt + amb
    G2 = Eeps + gir - nlZ + amb
    errs.append(max(abs(KL0 - gir), abs(G1 - G2)))
    assert KLt >= -1e-10 and Eeps + gir >= nlZ - 1e-10
assert max(errs) < 1e-8, errs
log("CHECK E1 path-space Gibbs identity, 6 random time-varying force policies: KL[Q||P~] + Amb = "
    "(E eps + KL[Q||P0]) - (-ln Z) + Amb and stacked KL[Q||P0] = Girsanov sum (max err %.1e); "
    "Kappen functional >= -ln Z = %.4f in every case: OK" % (max(errs), nlZ))

# ---------------------------------------------------------------- E2 / E3
def gap_curve(dts, model_fn, B_fn, C, x0):
    gaps = []
    for dt in dts:
        N = int(round(T / dt))
        A, Sw = model_fn(dt)
        Bm = B_fn()
        M, b, c = quad_cost(C, ostar, Sp, R0)
        d = A.shape[0]
        m0, S0, _, _ = stack(A, Bm, Sw, x0, [np.zeros((Bm.shape[1], d))] * N, [np.zeros(Bm.shape[1])] * N)
        Mb, bb, cb = eps_stacked(N, dt, M, b, c)
        nlZ = neg_lnZ(m0, S0, Mb, bb, cb)
        Ls, ls, J = riccati(A, Bm, Sw, x0, N, dt, M, b, c)
        mq, Sq, means, covs = stack(A, Bm, Sw, x0, Ls, ls)
        Eeps, gir = cost_terms(Bm, Sw, Ls, ls, means, covs, dt, M, b, c)
        mt, St = tilted(m0, S0, Mb, bb)
        KLt = kl_gauss(mq, Sq, mt, St)
        assert abs(J - (Eeps + gir)) < 1e-9 * max(1, abs(J)), (J, Eeps + gir)
        assert abs((J - nlZ) - KLt) < 1e-8 * max(1, abs(J))
        gaps.append(J - nlZ)
    return np.array(gaps)


dts = [0.1, 0.05, 0.025, 0.0125]
g_full = gap_curve(dts, lambda dt: scalar_model(dt)[::2], lambda: np.eye(1), C1, x0s)
rat_full = g_full[:-1] / g_full[1:]
assert np.all(g_full > 0) and np.all(np.abs(rat_full - 2) < 0.2)
log("CHECK E2 full actuation (force through the noisy direction): optimal-policy gap J* + ln Z = KL[Q*||P~] "
    "(checked both ways) = " + ", ".join("%.2e" % g for g in g_full)
    + " for dt = " + ", ".join(str(x) for x in dts) + "; halving ratios " + ", ".join("%.2f" % r for r in rat_full)
    + " -> 0 at first order (Kappen limit): OK")


def model2(dt, theta=1.0, om=2.0, Gam=0.5, kT=1.0):
    A = np.eye(2) - dt * np.array([[theta, -om], [om, theta]])
    return A, 2 * Gam * kT * dt * np.eye(2)


C2 = np.array([[1.0, 0.0]]); x02 = np.zeros(2)
g_f2 = gap_curve(dts, model2, lambda: np.eye(2), C2, x02)
g_u2 = gap_curve(dts, model2, lambda: np.array([[0.0], [1.0]]), C2, x02)
assert np.all(np.abs(g_f2[:-1] / g_f2[1:] - 2) < 0.45) and abs(g_f2[-2] / g_f2[-1] - 2) < 0.15
assert g_u2[-1] > 20 * g_f2[-1] and g_u2[-1] / g_u2[-2] > 0.8
log("CHECK E3 2-D, noise in both directions: force in both -> gap " + ", ".join("%.2e" % g for g in g_f2)
    + " (-> 0); force in one only (channel mismatch) -> gap " + ", ".join("%.3f" % g for g in g_u2)
    + " (stays finite): exact recovery needs the force to act wherever the thermal noise acts: OK")

# ---------------------------------------------------------------- E4
dt = 0.05; N = int(round(T / dt))
A, B, Sw = scalar_model(dt)
M, b, c = quad_cost(C1, ostar, Sp, R0)
m0, S0, _, _ = stack(A, B, Sw, x0s, [np.zeros((1, 1))] * N, [np.zeros(1)] * N)
Mb, bb, cb = eps_stacked(N, dt, M, b, c)
nlZ = neg_lnZ(m0, S0, Mb, bb, cb)
X = rng.multivariate_normal(m0, S0, size=400000)
epsv = 0.5 * np.einsum("ij,jk,ik->i", X, Mb, X) - X @ bb + cb
emin = epsv.min()
nlZ_mc = emin - np.log(np.mean(np.exp(-(epsv - emin))))
assert abs(nlZ_mc - nlZ) < 0.01
log("CHECK E4 -ln Z: Monte Carlo over 400000 passive paths %.4f vs closed form %.4f: OK" % (nlZ_mc, nlZ))

# ---------------------------------------------------------------- E5
# per-step observations, joint Gaussian of (X, O) for the E1 optimal policy
Ls, ls, J = riccati(A, B, Sw, x0s, N, dt, M, b, c)
mq, Sq, _, _ = stack(A, B, Sw, x0s, Ls, ls)
Rb = R0 * np.eye(N)
SO = Sq + Rb
HX = 0.5 * slogdet(2 * np.pi * np.e * Sq)[1]
Spost = Sq - Sq @ solve(SO, Sq)
HXgO = 0.5 * slogdet(2 * np.pi * np.e * Spost)[1]
I_XO = 0.5 * (slogdet(SO)[1] - slogdet(Rb)[1])
HOgX = 0.5 * N * np.log(2 * np.pi * np.e * R0)
CE = kl_gauss(mq, Sq, mt, St) + HX                      # cross-entropy E_Q[-ln P~(x)]
G_unw = -HX + HOgX + CE                                  # E[ln Q(x) - ln p(o|x) - ln P~(x)]
EVFE = -HXgO + HOgX + CE                                 # E[ln Q(x|o) - ln p(o|x) - ln P~(x)]
assert I_XO > 0.1 and abs((EVFE - G_unw) - I_XO) < 1e-8
log("CHECK E5 expected future VFE (beliefs updated on the future outcomes) = G + I(X;O): %.4f = %.4f + %.4f "
    "(I from det formula, H[X] - H[X|O] from Kalman posterior; err %.1e): EFE != expected VFE: OK"
    % (EVFE, G_unw, I_XO, abs((EVFE - G_unw) - I_XO)))

# ---------------------------------------------------------------- E6
from numpy.polynomial.hermite_e import hermegauss
gh_x, gh_w = hermegauss(60); gh_w = gh_w / gh_w.sum()
kap = 3.0
taus = np.linspace(-1.0, 2.5, 141)
xs = -0.5


def G_of_tau(tau, r1):
    M, b, c = quad_cost(C1, ostar, Sp, R0, r1=r1, xs=xs)
    m0, S0, _, _ = stack(A, B, Sw, x0s, [np.zeros((1, 1))] * N, [np.zeros(1)] * N)
    Mb, bb, cb = eps_stacked(N, dt, M, b, c)
    nlZ = neg_lnZ(m0, S0, Mb, bb, cb)
    Ls = [np.array([[-kap * dt]])] * N
    ls = [np.array([kap * tau * dt])] * N
    _, _, means, covs = stack(A, B, Sw, x0s, Ls, ls)
    Eeps, gir = cost_terms(B, Sw, Ls, ls, means, covs, dt, M, b, c)
    amb = 0.0
    for n in range(1, N + 1):
        xg = means[n][0] + np.sqrt(covs[n][0, 0]) * gh_x
        amb += dt * np.sum(gh_w * 0.5 * np.log(2 * np.pi * np.e * (R0 + r1 * (xg - xs) ** 2)))
    return Eeps + gir - nlZ, amb


res0 = np.array([G_of_tau(t, 0.0) for t in taus])
res1 = np.array([G_of_tau(t, 1.0) for t in taus])
amb_spread0 = res0[:, 1].max() - res0[:, 1].min()
t_amb = taus[np.argmin(res1[:, 1])]
t_noamb = taus[np.argmin(res1[:, 0])]
t_G = taus[np.argmin(res1[:, 0] + res1[:, 1])]
assert amb_spread0 < 1e-12
assert abs(t_amb - xs) < 0.3 and (t_noamb - t_G) * (t_noamb - xs) > 0 and abs(t_noamb - t_G) > 0.02
log("CHECK E6 ambiguity: constant R -> identical across set points (spread %.1e; EFE = KL control); "
    "R(x) = R0 + (x %+.1f)^2 -> ambiguity minimised at set point %.2f; G-optimal set point %.2f vs %.2f "
    "without the ambiguity term (pulled towards precise sensing): OK" % (amb_spread0, -xs, t_amb, t_G, t_noamb))

log("ALL CHECKS PASSED")
res = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "efe_from_path_action.out.txt")
with open(res, "w") as fh:
    fh.write("\n".join(OUT) + "\n")
