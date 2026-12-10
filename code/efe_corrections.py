"""efe_corrections.py -- the two EFE conditions as controlled limits with explicit corrections (doc 87).

Manuscript Limits item 6 / SM sec:efe (code tag I6): the expected free energy equals the path free
energy only (a) when the force acts wherever the noise acts and (b) when the outcomes are sufficient
for the states.  Here both become limits with stated corrections.

Continuous time, kT units:  dx = (A x + B v) dt + sqrt(2 D) dW,  cost rate eps(x) = x'Mx/2 - b'x + c.
Girsanov: KL rate of a drift change u = B v is u' D^-1 u / 4.  Kappen functional E eps + KL.
HJB, V = x'Px/2 - p'x + r, G = B (B'D^-1 B)^-1 B':
    -dP/dt = M + A'P + PA - 2 P G P,   -dp/dt = b + A'p - 2 P G p,   -dr/dt = c - p'Gp + tr(D P).
Full actuation G = D: linearly solvable, V(x0, 0) = -ln Z (the path free energy).  Partial: G != D.

C1  FDT.  Under DT's fluctuation-dissipation (drift Gamma F, noise D = Gamma kT through the same
    mobility), a free force F gives G = D exactly (random non-diagonal Gamma), and the KL rate is
    F'Gamma F / (4 kT) = dissipation / 4kT.  Kramers (q, p): noise only on p and force on p gives
    G = D (pseudo-inverse).  So (a) reduces to: the actuators can push every coordinate that has
    mobility.  Negative control: force restricted to 2 of 3 components -> G != D.
C2  E3 reproduced and closed.  The discrete gaps of E3 (efe_from_path_action.out.txt) are reproduced.
    The continuous Riccati ODEs give the dt -> 0 gap, which matches the Richardson extrapolation of
    the discrete gaps; the full-actuation value matches the extrapolated discrete -ln Z.
C3  Leading-order law for partial actuation: the stationary gap rate is
        gamma = (1/4) E_Q |(I - Pi) u*|^2_{D^-1} (1 + O(D_u)),  u* = -2 D grad V_full,
    Pi the D^-1-orthogonal projection onto the actuated drifts: one quarter of the dissipation (in kT)
    of the optimal force that the actuators cannot apply.  For diagonal D:
    gamma = D_u E[(d_u V)^2] = (Gamma_u / kT) E[(d_u V_phys)^2].  Checks: ratio -> 1 (E3 model and a
    random 3-D model), gamma proportional to D_u (slope 1 over D_u = 1e-5..1e-3).  [Premise fix: over
    1e-4..1e-2 the 3-D slope was 1.024 -- the O(D_u) correction, not a failure of the law.]  Control: when the optimal force has no
    component on the unactuated coordinate (decoupled coordinate), the gap is 0 with partial actuation:
    the exact condition is "the actuators can apply the optimal force", weaker than (a).
C4  Sufficiency (model of outcomes_form_pragmatic.py, O4).  Excess physical cost of the outcomes-form
    optimum reproduces O4; excess / P^2 -> c2 (P = posterior variance of the state given the outcome
    path, the measure of non-sufficiency) while the price of not knowing is sigma^2 S^2 P / 2, so the
    outcomes form is exact to second order in P.  c2 = J''(L*) k^2 / 2 with the analytic full-information
    curvature J'' = 1 / (2 sqrt(a^2 + w sigma^2)) and k = lim (L_y - L*) / P.  Negative control: at
    rho = 1 (P = 0.74) excess / P^2 is off c2 by > 30 % (outside the limit).
"""
import time
import numpy as np
from numpy.linalg import inv, slogdet, solve
from scipy.integrate import solve_ivp
from scipy.linalg import solve_continuous_are as care, solve_continuous_lyapunov as lyap
from scipy.optimize import minimize_scalar

t0 = time.time()
rng = np.random.default_rng(87)
out = []
OUT = "../results/efe_corrections.out.txt"


def log(s):
    print(s, flush=True); out.append(s)


def check(name, ok, msg):
    log("CHECK %s : %s   %s" % (name, "OK" if ok else "FAIL", msg))
    if not ok:
        open(OUT, "w").write("\n".join(out) + "\nFAILED %s\n" % name)
        raise SystemExit("FAILED " + name)


def Gmat(D, B):
    return B @ inv(B.T @ np.linalg.pinv(D) @ B) @ B.T


# ------------------------------------------------------------------ C1 FDT
kT = 1.3; errs = []
for _ in range(20):
    X = rng.normal(size=(3, 3)); Gam = X @ X.T + 0.3 * np.eye(3); D = Gam * kT
    F = rng.normal(size=3)
    errs.append(max(np.abs(Gmat(D, Gam) - D).max(),
                    abs(0.25 * (Gam @ F) @ inv(D) @ (Gam @ F) - F @ Gam @ F / (4 * kT))))
Dk = np.diag([0.0, 0.7]); Bk = np.array([[0.0], [1.0]])
ek = np.abs(Gmat(Dk, Bk) - Dk).max()
X = rng.normal(size=(3, 3)); Gam = X @ X.T + 0.3 * np.eye(3); D = Gam * kT
neg = np.abs(Gmat(D, Gam[:, :2]) - D).max()
check("C1", max(errs) < 1e-12 and ek < 1e-15 and neg > 1e-2,
      "force through the mobility: G = D and KL rate = F'Gamma F/4kT (max err %.1e, 20 random non-diagonal "
      "mobilities); Kramers, noise and force on p only: G = D (err %.0e); control, force on 2 of 3 "
      "components: |G - D| = %.2f" % (max(errs), ek, neg))


# ------------------------------------------------------------------ discrete machinery (from efe_from_path_action.py)
def stack(A, B, Sw, x0, Ls, ls):
    d, N = A.shape[0], len(Ls)
    F = [A + B @ L for L in Ls]; g = [B @ l for l in ls]
    means, covs = [x0.copy()], [np.zeros((d, d))]
    for n in range(N):
        means.append(F[n] @ means[-1] + g[n]); covs.append(F[n] @ covs[-1] @ F[n].T + Sw)
    S = np.zeros((N * d, N * d))
    for i in range(1, N + 1):
        P = covs[i]; S[(i - 1) * d:i * d, (i - 1) * d:i * d] = P
        for j in range(i + 1, N + 1):
            P = F[j - 1] @ P
            S[(j - 1) * d:j * d, (i - 1) * d:i * d] = P; S[(i - 1) * d:i * d, (j - 1) * d:j * d] = P.T
    return np.concatenate(means[1:]), S


def neg_lnZ(m0, S0, Mb, bb, cb):
    S0i = inv(S0); Lam = S0i + Mb; eta = S0i @ m0 + bb
    return 0.5 * slogdet(np.eye(len(m0)) + S0 @ Mb)[1] - 0.5 * eta @ solve(Lam, eta) + 0.5 * m0 @ S0i @ m0 + cb


def riccati_d(A, B, Sw, x0, N, dt, M, b, c):
    Ru = B.T @ inv(Sw) @ B; P, p, r = dt * M, dt * b, dt * c
    for n in range(N - 1, -1, -1):
        Hxx = A.T @ P @ A; Hxu = A.T @ P @ B; Huu = B.T @ P @ B + Ru; hx = A.T @ p; hu = B.T @ p
        Pn = Hxx - Hxu @ solve(Huu, Hxu.T); pn = hx - Hxu @ solve(Huu, hu)
        rn = r + 0.5 * np.trace(P @ Sw) - 0.5 * hu @ solve(Huu, hu)
        if n >= 1:
            Pn, pn, rn = Pn + dt * M, pn + dt * b, rn + dt * c
        P, p, r = Pn, pn, rn
    return 0.5 * x0 @ P @ x0 - p @ x0 + r


th, om, Gm, T = 1.0, 2.0, 0.5, 2.0
Ac = -np.array([[th, -om], [om, th]]); D2 = Gm * np.eye(2)
Sp, R0, ost = 0.3, 0.2, 1.5
C = np.array([[1.0, 0.0]]); M = C.T @ C / Sp; b = C.T[:, 0] * ost / Sp
c = 0.5 / Sp * (ost ** 2 + R0) + 0.5 * np.log(2 * np.pi * Sp)
x0 = np.zeros(2); Bu = np.array([[0.0], [1.0]])


def disc(dt, B):
    N = int(round(T / dt)); A = np.eye(2) + Ac * dt; Sw = 2 * D2 * dt
    m0, S0 = stack(A, np.eye(2), Sw, x0, [np.zeros((2, 2))] * N, [np.zeros(2)] * N)
    nlZ = neg_lnZ(m0, S0, np.kron(np.eye(N), dt * M), np.tile(dt * b, N), N * dt * c)
    return riccati_d(A, B, Sw, x0, N, dt, M, b, c), nlZ


def ric_ode(A, D, G, M, b, c, T):
    n = A.shape[0]
    def f(t, y):
        P = y[:n * n].reshape(n, n); p = y[n * n:n * n + n]
        return np.concatenate([-(M + A.T @ P + P @ A - 2 * P @ G @ P).ravel(),
                               -(b + A.T @ p - 2 * P @ G @ p), [-(c - p @ G @ p + np.trace(D @ P))]])
    s = solve_ivp(f, [T, 0], np.zeros(n * n + n + 1), rtol=1e-11, atol=1e-13)
    return s.y[-1, -1]


# ------------------------------------------------------------------ C2
dts = [0.1, 0.05, 0.025, 0.0125]; gu = []; nl = []
for dt in dts:
    Jp, z = disc(dt, Bu); gu.append(Jp - z); nl.append(z)
e3 = [1.093, 1.023, 0.994, 0.981]
rep = max(abs(g - e) for g, e in zip(gu, e3))
rich = 2 * gu[-1] - gu[-2]; rich_z = 2 * nl[-1] - nl[-2]
rf = ric_ode(Ac, D2, D2, M, b, c, T); rp = ric_ode(Ac, D2, Gmat(D2, Bu), M, b, c, T)
check("C2", rep < 6e-4 and abs((rp - rf) / rich - 1) < 5e-3 and abs(rf / rich_z - 1) < 1e-3,
      "E3 discrete gaps reproduced (%s; max dev %.0e); continuum gap from the Riccati ODEs %.4f vs "
      "Richardson %.4f; full-actuation value %.4f vs extrapolated discrete -ln Z %.4f"
      % (", ".join("%.4f" % g for g in gu), rep, rp - rf, rich, rf, rich_z))


# ------------------------------------------------------------------ C3
def stat(A, D, B, M, b, c):
    """stationary cost rate, value (P, p) and closed-loop stationary law (m, Sx)."""
    R = B.T @ inv(D) @ B; G = B @ inv(R) @ B.T
    P = care(A, B, M, R / 2)
    assert np.abs(M + A.T @ P + P @ A - 2 * P @ G @ P).max() < 1e-8
    p = solve(A.T - 2 * P @ G, -b)
    F = A - 2 * G @ P; m = solve(F, -2 * G @ p); Sx = lyap(F, -2 * D)
    return c + np.trace(D @ P) - p @ G @ p, P, p, m, Sx, G


def lead(A, D, B, M, b, c):
    lf, Pf, pf, _, _, _ = stat(A, D, np.eye(len(D)), M, b, c)
    lb, _, _, m, Sx, _ = stat(A, D, B, M, b, c)
    Di = inv(D); Pi = B @ inv(B.T @ Di @ B) @ B.T @ Di; Q = (np.eye(len(D)) - Pi).T @ Di @ (np.eye(len(D)) - Pi)
    # u* = -2 D (Pf x - pf), x ~ N(m, Sx)
    K = -2 * D @ Pf; k0 = 2 * D @ pf; mu = K @ m + k0
    pred = 0.25 * (mu @ Q @ mu + np.trace(Q @ K @ Sx @ K.T))
    return lb - lf, pred


ds = [1e-5, 1e-4, 1e-3]; g2 = []; r2 = []
for d in ds:
    g, pr = lead(Ac, np.diag([d, Gm]), Bu, M, b, c); g2.append(g); r2.append(g / pr)
sl2 = np.polyfit(np.log(ds), np.log(g2), 1)[0]
while True:                                            # random 3-D driven model, coordinate 1 unactuated
    A3 = rng.uniform(-1, 1, (3, 3)) - 1.5 * np.eye(3)
    if np.max(np.linalg.eigvals(A3).real) < -0.3 and np.abs(A3 - A3.T).max() > 0.5:
        break
Y = rng.normal(size=(3, 3)); M3 = Y @ Y.T; b3 = rng.normal(size=3); d3 = rng.uniform(0.3, 1, 3)
B3 = np.eye(3)[:, 1:]; g3 = []; r3 = []
for d in ds:
    g, pr = lead(A3, np.diag([d, d3[1], d3[2]]), B3, M3, b3, 0.0); g3.append(g); r3.append(g / pr)
sl3 = np.polyfit(np.log(ds), np.log(g3), 1)[0]
Adec = -np.diag([th, th]); Cdec = np.array([[0.0, 1.0]])
Md = Cdec.T @ Cdec / Sp; bd = Cdec.T[:, 0] * ost / Sp
gdec = lead(Adec, D2, Bu, Md, bd, c)[0]
gcpl = lead(Ac, D2, Bu, M, b, c)[0]
check("C3", max(abs(r - 1) for r in r2[:1] + r3[:1]) < 1e-3 and abs(sl2 - 1) < 0.01 and abs(sl3 - 1) < 0.01
      and abs(gdec) < 1e-10 and gcpl > 0.1,
      "gap rate / (1/4) E|(I-Pi)u*|^2_{D^-1} = %s (E3 model) and %s (random 3-D) at D_u = %s; "
      "slope in D_u %.4f, %.4f; decoupled unactuated coordinate: gap rate %.1e (partial actuation, exact); "
      "coupled (E3, D_u = 0.5): %.3f per unit time"
      % (", ".join("%.5f" % r for r in r2), ", ".join("%.5f" % r for r in r3),
         ", ".join("%g" % d for d in ds), sl2, sl3, gdec, gcpl))

# ------------------------------------------------------------------ C4 (model of outcomes_form_pragmatic.py)
a, sig2, cc, w = -0.3, 1.0, 1.0, 2.0
S = (a + np.sqrt(a ** 2 + w * sig2)) / sig2; lam = 0.5 * sig2 * S; Lstar = sig2 * S; at = a - sig2 * S


def Pfil(A, r):
    return r * (A + np.sqrt(A ** 2 + cc ** 2 * sig2 / r)) / cc ** 2


def parts(L, r):
    P, Pt = Pfil(a, r), Pfil(at, r); K, Kt = cc * P / r, cc * Pt / r
    F = np.array([[a, -L, 0], [K * cc, a - L - K * cc, 0], [Kt * cc, 0, at - Kt * cc]])
    G = np.array([[np.sqrt(sig2), 0], [0, K * np.sqrt(r)], [0, Kt * np.sqrt(r)]])
    Sg = lyap(F, -G @ G.T)
    J = 0.5 * w * Sg[0, 0] + L ** 2 * Sg[1, 1] / (2 * sig2)
    KLy = 0.5 * cc ** 2 / r * (Sg[1, 1] - 2 * Sg[1, 2] + Sg[2, 2])
    return J, KLy, P


Jpp = 1 / (2 * np.sqrt(a ** 2 + w * sig2))
log("   rho      P        excess J (%)   excess/P^2   (L_y-L*)/P   excess/price")
rows = []
for r in (1e-5, 1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0):
    Ly = minimize_scalar(lambda L: parts(L, r)[1], bounds=(1e-3, 30), method="bounded",
                         options={"xatol": 1e-12}).x
    Jy, _, P = parts(Ly, r); Js = parts(Lstar, r)[0]; ex = Jy - Js
    rows.append((r, P, 100 * ex / Js, ex / P ** 2, (Ly - Lstar) / P, ex / (0.5 * sig2 * S ** 2 * P)))
    log("   %6.0e  %.5f  %10.4f     %.5f      %.4f      %.2e" % rows[-1])
o4 = [0.0008, 0.0082, 0.08, 0.78, 6.5, 35.9, 86.6]
rep = max(abs(q[2] / e - 1) for q, e in zip(rows, o4))
c2 = rows[0][3]; kk = rows[0][4]; conv = abs(rows[1][3] / c2 - 1)
anal = 0.5 * Jpp * kk ** 2
cop = rows[1][5] / rows[1][1] / (rows[0][5] / rows[0][1])
check("C4", rep < 0.1 and conv < 0.01 and abs(anal / c2 - 1) < 0.01 and abs(cop - 1) < 0.02
      and abs(rows[5][3] / c2 - 1) > 0.3,
      "O4 excess reproduced (max rel dev %.2f, rounding of O4); excess/P^2 -> c2 = %.4f (rho 1e-5; %.2f %% "
      "change to 1e-4); c2 = J''k^2/2 with J'' = 1/(2 sqrt(a^2+w sigma^2)) = %.4f, k = %.3f gives %.4f; "
      "excess/price ~ P (ratio constant to %.3f); control rho = 1: excess/P^2 = %.3f (off c2 by %.0f %%)"
      % (rep, c2, 100 * conv, Jpp, kk, anal, abs(cop - 1), rows[5][3], 100 * abs(rows[5][3] / c2 - 1)))

line = "ALL CHECKS PASSED (%.0f s)" % (time.time() - t0); log(line)
open(OUT, "w").write("\n".join(out) + "\n")
