"""Deriving the inference restriction, Eq. 16, instead of adopting it (doc 79; Codex critique repair (ii)).

Eq. 16:  f_mu = (Q_mu - Gamma_mu) grad_mu F_v,  F_v = E_q[ln q(eta) - ln p(eta,b)].

Premises (none mentions F_v, a belief or descent):
  P1  linear Langevin dynamics dx = -B x dt + sqrt(2D) dW at a common temperature (Langevin layer);
  P2  path blanket: f_mu depends on (mu, b) only, internal noise independent (B_mu,eta = 0, D block);
  P3  frozen-blanket Helmholtz: with b held fixed, mu relaxes to a stationary density p_c(mu|b),
      and f_mu = (Q_c - Gamma_mu) grad_mu Ic, Ic = -ln p_c (exact for any diffusion);
  P4  synchronisation: a linear map S sends the fixed-b equilibrium mean m(b) = G b of mu onto the
      steady-state conditional mean E*[eta|b] = H b of the WHOLE system's NESS:  S G = H;
  P5  calibration: S^T Pi_post S = Pi_c  (scalar case: kappa = 1).
Then q_mu := N(S mu, Sigma_post) and F_v are DEFINED from S and the NESS, and Eq. 16 follows.
The NESS density blanket (Pi_mu,eta = 0) is NOT used and fails in every case below.

C1  scalar mu, action loop, posterior on the sensory state (200 random stable systems):
    P1-P4 alone give f_mu = -kappa Gamma_mu dF_v/dmu exactly (descent at rate kappa);
    density blanket fails (Pi_mu,eta != 0) and global Q != 0 in every system.
C2  scalar mu, kappa = 1 reached by tuning the stiffness k (T common): Eq. 16 exactly, Q_mu = 0.
C3  scalar mu on the FULL blanket b = (s, a): sync needs H parallel to G; tuned g_a (root-finding)
    + tuned k gives Eq. 16 exactly; untuned g_a: no sync map (negative control).
C4  vector eta, s, mu (dim 2), internal circulation Q_c != 0, calibrated (P5): Eq. 16 exactly
    with Q_mu = Q_c != 0 (100 random systems).
Negative controls
N1  uncalibrated vector mu: no antisymmetric Q' gives f_mu = (Q' - Gamma_mu) grad F_v.
N2  density route: grad_mu(-ln p*(x)) of the full NESS != grad_mu F_v.
N3  direct eta -> mu coupling (P2 broken): f_mu varies with eta at fixed (mu, b); Eq. 16 impossible.
N4  dim mu = 2 > dim of q's parameters (scalar eta): f_mu != 0 where grad F_v = 0.
"""
import time
import numpy as np
from scipy.linalg import solve_continuous_lyapunov
from scipy.optimize import brentq

t0 = time.time()
rng = np.random.default_rng(79)
OUT = []


def log(s):
    print(s); OUT.append(s)


def check(name, ok, msg):
    log("CHECK %s : %s   %s" % (name, "OK" if ok else "FAIL", msg))
    if not ok:
        raise SystemExit("FAILED " + name)


def ness(B, D):
    return solve_continuous_lyapunov(B, 2 * D)


def stable(B):
    return np.all(np.linalg.eigvals(B).real > 1e-6)


def antisym(n):
    X = rng.normal(size=(n, n)); return X - X.T


def spd(n, lo=0.5):
    X = rng.normal(size=(n, n)); return X @ X.T + lo * np.eye(n)


def cond(S, I, Y):
    """Regression H and conditional covariance of x_I given x_Y under N(0, S)."""
    C = S[np.ix_(I, Y)]; Syy = S[np.ix_(Y, Y)]
    H = C @ np.linalg.inv(Syy)
    return H, S[np.ix_(I, I)] - H @ C.T


def kl_gauss(m1, S1, m2, S2):
    k = len(m1); S2i = np.linalg.inv(S2); d = m2 - m1
    return 0.5 * (np.trace(S2i @ S1) + d @ S2i @ d - k + np.log(np.linalg.det(S2) / np.linalg.det(S1)))


def Fv(mu, b, Smap, H, Spost, Sigma_b):
    """F_v(mu, b) = -ln p*(b) + KL[N(S mu, Spost) || N(H b, Spost)], general Gaussian formulas."""
    lpb = -0.5 * (b @ np.linalg.solve(Sigma_b, b) + np.log(np.linalg.det(2 * np.pi * Sigma_b)))
    return -lpb + kl_gauss(Smap @ mu, Spost, H @ b, Spost)


def grad_fd(f, mu, h=1e-5):
    g = np.zeros_like(mu)
    for i in range(len(mu)):
        e = np.zeros_like(mu); e[i] = h
        g[i] = (f(mu + e) - f(mu - e)) / (2 * h)
    return g


# ---------------------------------------------------------------- scalar model with action loop
# state (eta, s, a, mu):  d eta = -theta eta + u a,  d s = -lam s + c eta + a,  d a = -rho(a + h mu),
#                         d mu = -gamma k (mu - g_s s - g_a a),   internal noise gamma kT
def scalar_model(p, k, g_a=0.0):
    th, u, lam, c, rho, h, gam, g_s, kT = p
    B = np.zeros((4, 4))
    B[0, 0], B[0, 2] = th, -u
    B[1, 0], B[1, 1], B[1, 2] = -c, lam, -1.0
    B[2, 2], B[2, 3] = rho, rho * h
    B[3, 1], B[3, 2], B[3, 3] = -gam * k * g_s, -gam * k * g_a, gam * k
    D = np.diag([th * 1.0, 0.2, 0.1, gam * kT])
    return B, D


def rand_scalar():
    while True:
        p = (rng.uniform(0.5, 2), rng.uniform(0.3, 1.5), rng.uniform(0.5, 2), rng.uniform(0.5, 2),
             rng.uniform(0.5, 3), rng.uniform(-1.5, 1.5), rng.uniform(0.5, 3), rng.uniform(0.5, 2),
             rng.uniform(0.5, 2))
        k = rng.uniform(0.5, 4)
        if stable(scalar_model(p, k)[0]):
            return p, k


def global_Q(B, D):
    S = ness(B, D); Q = D - B @ S          # B = (D - Q) Pi  ->  Q = D - B Sigma
    return S, Q


def scalar_quantities(p, k, Y, g_a=0.0):
    B, D = scalar_model(p, k, g_a)
    S, Q = global_Q(B, D)
    H, Spost = cond(S, [0], Y)
    G = np.array([[p[7], g_a]])[:, :len(Y)] if len(Y) == 2 else np.array([[p[7]]])
    return B, D, S, Q, H, Spost, G


# C1 -------------------------------------------------------------------------------------------
errs, blanket_fail, Qnz, kappas = [], 0, 0, []
for _ in range(200):
    p, k = rand_scalar()
    B, D, S, Q, H, Spost, G = scalar_quantities(p, k, [1])
    gam, g_s, kT = p[6], p[7], p[8]
    Smap = H / g_s                                      # P4: S G = H
    Pi_c = k / kT; Gamma = gam * kT
    kappa = Pi_c / (Smap[0, 0] ** 2 / Spost[0, 0])      # = k s_post g^2 / (beta^2 kT)
    kappas.append(kappa)
    Pi = np.linalg.inv(S)
    blanket_fail += abs(Pi[3, 0]) > 1e-6
    Qnz += np.max(np.abs(Q)) > 1e-6
    for _ in range(3):
        mu, s = rng.normal(size=1), rng.normal(size=1)
        f_mu = -(B[3, 3] * mu[0] + B[3, 1] * s[0])
        dF = grad_fd(lambda m: Fv(m, s, Smap, H, Spost, S[np.ix_([1], [1])]), mu)[0]
        errs.append(abs(f_mu - (-kappa * Gamma * dF)) / (abs(f_mu) + 1e-12))
check("C1", max(errs) < 1e-6 and blanket_fail == 200 and Qnz == 200,
      "f_mu = -kappa Gamma dF_v exactly: max rel err %.1e over 600 points; density blanket fails "
      "%d/200, global Q != 0 %d/200; kappa in [%.2f, %.2f] (descent for any kappa > 0)"
      % (max(errs), blanket_fail, Qnz, min(kappas), max(kappas)))


# C2 -------------------------------------------------------------------------------------------
def kappa_of(p, k, Y=[1], g_a=0.0):
    B, D, S, Q, H, Spost, G = scalar_quantities(p, k, Y, g_a)
    if len(Y) == 1:
        Smap = H / p[7]
    else:
        Smap = np.array([[H[0, 0] / p[7]]])
    return (k / p[8]) / (Smap[0, 0] ** 2 / Spost[0, 0])


c2_err, n_c2 = [], 0
for _ in range(100):
    p, k0 = rand_scalar()
    ks = np.geomspace(0.05, 50, 60)
    vals = [kappa_of(p, kk) - 1 if stable(scalar_model(p, kk)[0]) else np.nan for kk in ks]
    root = None
    for i in range(len(ks) - 1):
        if np.isfinite(vals[i]) and np.isfinite(vals[i + 1]) and vals[i] * vals[i + 1] < 0:
            root = brentq(lambda kk: kappa_of(p, kk) - 1, ks[i], ks[i + 1], xtol=1e-14); break
    if root is None:
        continue
    n_c2 += 1
    k = root
    B, D, S, Q, H, Spost, G = scalar_quantities(p, k, [1])
    Smap = H / p[7]; Gamma = p[6] * p[8]
    mu, s = rng.normal(size=1), rng.normal(size=1)
    f_mu = -(B[3, 3] * mu[0] + B[3, 1] * s[0])
    dF = grad_fd(lambda m: Fv(m, s, Smap, H, Spost, S[np.ix_([1], [1])]), mu)[0]
    c2_err.append(abs(f_mu + Gamma * dF) / abs(f_mu))
check("C2", n_c2 >= 50 and max(c2_err) < 1e-6,
      "kappa = 1 by tuning the stiffness k at common T in %d/100 systems: f_mu = -Gamma_mu dF_v "
      "(Eq. 16, Q_mu = 0), max rel err %.1e" % (n_c2, max(c2_err)))


# C3 -------------------------------------------------------------------------------------------
def sync_residual(p, k, g_a):
    B, D, S, Q, H, Spost, G = scalar_quantities(p, k, [1, 2], g_a)
    return H[0, 1] / H[0, 0] - g_a / p[7]                  # H parallel to G = (g_s, g_a)


def tune_ga(p, k):
    gs = np.linspace(-6, 6, 241); r = []
    for ga in gs:
        r.append(sync_residual(p, k, ga) if stable(scalar_model(p, k, ga)[0]) else np.nan)
    for i in range(len(gs) - 1):
        if np.isfinite(r[i]) and np.isfinite(r[i + 1]) and r[i] * r[i + 1] < 0:
            return brentq(lambda ga: sync_residual(p, k, ga), gs[i], gs[i + 1], xtol=1e-14)
    return None


c3_err, untuned_fail, n_c3, tries = [], 0, 0, 0
while n_c3 < 20 and tries < 200:
    tries += 1
    p, k = rand_scalar()
    # untuned: g_a = 0 (mu reads s only) but posterior on the full blanket -> no sync map
    B, D, S, Q, H, Spost, G = scalar_quantities(p, k, [1, 2], 0.0)
    untuned_fail += abs(H[0, 1]) > 1e-6
    ga = tune_ga(p, k)
    if ga is None:
        continue
    B, D, S, Q, H, Spost, G = scalar_quantities(p, k, [1, 2], ga)
    Smap = np.array([[H[0, 0] / p[7]]])
    check_sync = np.max(np.abs(Smap @ G - H))
    kappa = (k / p[8]) / (Smap[0, 0] ** 2 / Spost[0, 0])
    Gamma = p[6] * p[8]
    for _ in range(3):
        mu, b = rng.normal(size=1), rng.normal(size=2)
        f_mu = -(B[3, 3] * mu[0] + B[3, 1] * b[0] + B[3, 2] * b[1])
        dF = grad_fd(lambda m: Fv(m, b, Smap, H, Spost, S[np.ix_([1, 2], [1, 2])]), mu)[0]
        c3_err.append(max(abs(f_mu + kappa * Gamma * dF) / abs(f_mu), check_sync))
    n_c3 += 1
check("C3", n_c3 == 20 and max(c3_err) < 1e-6 and untuned_fail == tries,
      "full blanket (s,a), scalar mu: untuned (g_a = 0) has no sync map %d/%d; tuned g_a gives "
      "f_mu = -kappa Gamma dF_v exactly in %d systems, max err %.1e (Eq. 16 itself once k gives kappa = 1)"
      % (untuned_fail, tries, n_c3, max(c3_err)))


# ---------------------------------------------------------------- vector model, no action
# state (eta1, eta2, s1, s2, mu1, mu2)
def vector_system(calibrated=True, eta_to_mu=0.0):
    while True:
        Pi_es = spd(4); D_es = np.diag(rng.uniform(0.3, 1.5, 4)); Q_es = 0.8 * antisym(4)
        B_es = (D_es - Q_es) @ Pi_es
        S_es = ness(B_es, D_es)
        H, Spost = cond(S_es, [0, 1], [2, 3])
        Gm = rng.normal(size=(2, 2))
        if abs(np.linalg.det(Gm)) < 0.3:
            continue
        Smap = H @ np.linalg.inv(Gm)                          # P4
        W = Smap.T @ np.linalg.inv(Spost) @ Smap
        Gamma = 0.7 * np.eye(2)                               # gamma kT, common T
        if calibrated:
            Q_c = 0.6 * antisym(2)
            B_mm = (Gamma - Q_c) @ W                          # P5: Pi_c = W
        else:
            B_mm = 0.7 * spd(2)
        B = np.zeros((6, 6)); B[:4, :4] = B_es
        B[4:, 4:] = B_mm; B[4:, 2:4] = -B_mm @ Gm
        B[4:, 0:2] = eta_to_mu * rng.normal(size=(2, 2))
        D = np.zeros((6, 6)); D[:4, :4] = D_es; D[4:, 4:] = Gamma
        if stable(B):
            return B, D, Gm, Gamma


c4_err, qc_norm, c4_blanket = [], [], 0
n1_sym, n2_err = [], []
for _ in range(100):
    B, D, Gm, Gamma = vector_system(True)
    S, Q = global_Q(B, D)
    H, Spost = cond(S, [0, 1], [2, 3])                        # posterior from the FULL NESS
    Smap = H @ np.linalg.inv(Gm)
    B_mm = B[4:, 4:]
    S_c = ness(B_mm, Gamma)                                   # frozen-b stationary covariance
    Q_c = Gamma - B_mm @ S_c                                  # P3
    qc_norm.append(np.max(np.abs(Q_c)))
    Pi = np.linalg.inv(S); c4_blanket += np.max(np.abs(Pi[4:, 0:2])) > 1e-6
    Sb = S[np.ix_([2, 3], [2, 3])]
    for _ in range(2):
        mu, b = rng.normal(size=2), rng.normal(size=2)
        f_mu = -(B_mm @ mu + B[4:, 2:4] @ b)
        gF = grad_fd(lambda m: Fv(m, b, Smap, H, Spost, Sb), mu)
        c4_err.append(np.max(np.abs(f_mu - (Q_c - Gamma) @ gF)) / np.max(np.abs(f_mu)))
        # N2: density route, grad_mu of -ln p*(x) with eta drawn at random
        x = np.concatenate([rng.normal(size=2), b, mu])
        g_ness = (Pi @ x)[4:]
        n2_err.append(np.max(np.abs(g_ness - gF)) / np.max(np.abs(gF)))
n_qc = sum(q > 0.05 for q in qc_norm)
check("C4", max(c4_err) < 1e-6 and n_qc >= 90 and c4_blanket == 100,
      "vector mu, calibrated: f_mu = (Q_c - Gamma) grad F_v exactly, max rel err %.1e; "
      "internal circulation |Q_c| > 0.05 in %d/100 (max %.2f); density blanket fails %d/100"
      % (max(c4_err), n_qc, max(qc_norm), c4_blanket))
check("N2", min(n2_err) > 1e-3,
      "density route: grad_mu(-ln p*(x)) differs from grad_mu F_v at every point (min rel diff %.2f)"
      % min(n2_err))

for _ in range(100):
    B, D, Gm, Gamma = vector_system(False)
    S, Q = global_Q(B, D)
    H, Spost = cond(S, [0, 1], [2, 3])
    Smap = H @ np.linalg.inv(Gm)
    W = Smap.T @ np.linalg.inv(Spost) @ Smap
    Qp = Gamma - B[4:, 4:] @ np.linalg.inv(W)                 # the only Q' with f = (Q'-Gamma) grad F
    n1_sym.append(np.max(np.abs(Qp + Qp.T)) / 2)
check("N1", min(n1_sym) > 1e-3,
      "uncalibrated vector mu: the Q' that would fit Eq. 16 has a symmetric part in 100/100 "
      "(min %.2f); Eq. 16 fails with the physical Gamma" % min(n1_sym))

# N3 -------------------------------------------------------------------------------------------
B, D, Gm, Gamma = vector_system(True, eta_to_mu=0.5)
mu, b = rng.normal(size=2), rng.normal(size=2)
f1 = -(B[4:, 4:] @ mu + B[4:, 2:4] @ b + B[4:, 0:2] @ rng.normal(size=2))
f2 = -(B[4:, 4:] @ mu + B[4:, 2:4] @ b + B[4:, 0:2] @ rng.normal(size=2))
check("N3", np.max(np.abs(f1 - f2)) > 1e-3,
      "direct eta -> mu coupling: f_mu changes by %.2f at fixed (mu, b) while grad F_v(mu, b) "
      "cannot; Eq. 16 impossible without the path blanket" % np.max(np.abs(f1 - f2)))

# N4 -------------------------------------------------------------------------------------------
# scalar eta, sensory s, vector mu (dim 2) reading s: S is 1 x 2, grad F_v has rank 1
th, lam, c = 1.0, 1.2, 0.9
Bv = np.zeros((4, 4)); Bv[0, 0] = th; Bv[1, 0], Bv[1, 1] = -c, lam
K = spd(2); gvec = rng.normal(size=2); gam = 1.0; kT = 0.8
Bv[2:, 2:] = gam * K; Bv[2:, 1] = -gam * K @ gvec
Dv = np.diag([th, 0.2, gam * kT, gam * kT])
Sv = ness(Bv, Dv)
H1, Sp1 = cond(Sv, [0], [1])
Smap1 = np.array([[H1[0, 0] / gvec[0], 0.0]])                 # one solution of S g = H
null = np.array([0.0, 1.0])                                   # S null = 0
s = np.array([0.7]); mu = gvec * s[0] + 0.5 * null            # mu - G s in null(S)
gF = grad_fd(lambda m: Fv(m, s, Smap1, H1, Sp1, Sv[np.ix_([1], [1])]), mu)
f_mu = -gam * K @ (mu - gvec * s[0])
check("N4", np.max(np.abs(gF)) < 1e-8 and np.max(np.abs(f_mu)) > 1e-2,
      "dim mu > dim of q's parameters: grad F_v = %.1e but |f_mu| = %.2f; Eq. 16 needs "
      "dim mu = number of q's parameters" % (np.max(np.abs(gF)), np.max(np.abs(f_mu))))

log("ALL CHECKS PASSED (%.0f s)" % (time.time() - t0))
open("../results/derive_inference_restriction.out.txt", "w", encoding="utf-8").write("\n".join(OUT) + "\n")
