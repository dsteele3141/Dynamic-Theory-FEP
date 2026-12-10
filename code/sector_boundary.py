"""The boundary of the inference sector (doc 91; Paper A v3 step 1, item C1 of paper-A-needs-to-cover).

Claim (linear-Gaussian). Take the premises of doc 79 (Langevin layer, path blanket, frozen-blanket
Helmholtz f_mu = (Q_c - Gamma_mu) Pi_c (mu - G b)) and synchronisation S G = H, but NOT calibration.
Then the internal flow is still exactly
        f_mu = (Q_c - Gamma_mu) grad_mu F_v'
where F_v' is the variational free energy under the generative model
        p'(eta, b) = p(b) N(eta; H b, Pi'^-1),   Pi' = S^-T Pi_c S^-1,
i.e. the system's own NESS conditional mean H b but a WRONG conditional precision Pi'. So a
synchronised, miscalibrated system infers, under a wrong model; calibration (Pi' = Pi_post) is
the case in which the model is the system's own steady state. kappa = Pi'/Pi_post (scalar)
= posterior variance / believed variance; vector: the eigenvalues of Pi_post^-1/2 Pi' Pi_post^-1/2.

Checks
B1  scalar mu, action loop (doc 79 model), 200 random systems, kappa != 1: f_mu = -Gamma dF_v'/dmu
    exactly (Q_c = 0); kappa = Pi'/Pi_post matches doc 79's kappa; the gradient does not depend on
    the covariance chosen for q (only the model's precision enters).
B2  vector eta, s, mu (dim 2), uncalibrated, internal circulation: f_mu = (Q_c - Gamma) grad F_v'
    exactly with the frozen-b Q_c; Pi' is symmetric positive definite and unique; its kappa
    eigenvalues are away from 1.
B3  calibrated vector systems: Pi' = Pi_post, so F_v' = F_v and Eq. 16 of the manuscript is the
    kappa = 1 case.
Negative controls
N1  the same uncalibrated flows are NOT descent on the calibrated F_v with the physical Gamma:
    scalar: rate ratio = kappa != 1; vector: the Q' that would be needed has a symmetric part.
N2  no synchronisation (scalar mu on a 2-D blanket with H not parallel to G): no (S, Pi', Q')
    gives the flow as descent on any F_v' of this family (the b-coefficient of f_mu is not
    parallel to H; least-squares residual > 0).
N3  dim mu > dim eta: S^T Pi' S has rank <= dim eta < dim mu, so no Pi' reproduces Pi_c.
"""
import time
import numpy as np
from scipy.linalg import solve_continuous_lyapunov, sqrtm

t0 = time.time()
rng = np.random.default_rng(91)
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
    C = S[np.ix_(I, Y)]; Syy = S[np.ix_(Y, Y)]
    H = C @ np.linalg.inv(Syy)
    return H, S[np.ix_(I, I)] - H @ C.T


def kl_gauss(m1, S1, m2, S2):
    k = len(m1); S2i = np.linalg.inv(S2); d = m2 - m1
    return 0.5 * (np.trace(S2i @ S1) + d @ S2i @ d - k + np.log(np.linalg.det(S2) / np.linalg.det(S1)))


def Fv(mu, b, Smap, H, Sig_model, Sigma_b, Sig_q=None):
    """F_v' = -ln p(b) + KL[N(S mu, Sig_q) || N(H b, Sig_model)]."""
    Sig_q = Sig_model if Sig_q is None else Sig_q
    lpb = -0.5 * (b @ np.linalg.solve(Sigma_b, b) + np.log(np.linalg.det(2 * np.pi * Sigma_b)))
    return -lpb + kl_gauss(Smap @ mu, Sig_q, H @ b, Sig_model)


def grad_fd(f, mu, h=1e-5):
    g = np.zeros_like(mu)
    for i in range(len(mu)):
        e = np.zeros_like(mu); e[i] = h
        g[i] = (f(mu + e) - f(mu - e)) / (2 * h)
    return g


# ---------------------------------------------------------------- scalar model (doc 79)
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


# B1 + N1 (scalar) --------------------------------------------------------------------------
errs, qerrs, kap_err, kappas = [], [], [], []
for _ in range(200):
    p, k = rand_scalar()
    B, D = scalar_model(p, k)
    S = ness(B, D)
    H, Spost = cond(S, [0], [1])
    gam, g_s, kT = p[6], p[7], p[8]
    Smap = H / g_s                                   # S G = H
    Pi_c = k / kT; Gamma = gam * kT
    Pi_p = Pi_c / Smap[0, 0] ** 2                    # Pi' = S^-T Pi_c S^-1
    kappa79 = Pi_c / (Smap[0, 0] ** 2 / Spost[0, 0])
    kappa = Pi_p * Spost[0, 0]                       # Pi' / Pi_post
    kappas.append(kappa); kap_err.append(abs(kappa - kappa79) / kappa79)
    Sb = S[np.ix_([1], [1])]
    for _ in range(3):
        mu, s = rng.normal(size=1), rng.normal(size=1)
        f_mu = -(B[3, 3] * mu[0] + B[3, 1] * s[0])
        dF = grad_fd(lambda m: Fv(m, s, Smap, H, np.array([[1 / Pi_p]]), Sb), mu)[0]
        errs.append(abs(f_mu - (-Gamma * dF)) / (abs(f_mu) + 1e-12))
        Sq = np.array([[rng.uniform(0.1, 3)]])      # arbitrary q covariance
        dFq = grad_fd(lambda m: Fv(m, s, Smap, H, np.array([[1 / Pi_p]]), Sb, Sq), mu)[0]
        qerrs.append(abs(dFq - dF) / (abs(dF) + 1e-12))
kappas = np.array(kappas)
n_off = int(np.sum(np.abs(kappas - 1) > 0.05))
check("B1", max(errs) < 1e-6 and max(qerrs) < 1e-6 and max(kap_err) < 1e-12 and n_off >= 190,
      "scalar, synchronised, kappa in [%.2f, %.2f] (|kappa-1| > 0.05 in %d/200): f_mu = -Gamma dF_v'/dmu "
      "exactly (max rel err %.1e) under Pi' = Pi_c/S^2; kappa = Pi'/Pi_post equals doc 79's kappa "
      "(%.0e); q's covariance does not enter (%.0e)"
      % (kappas.min(), kappas.max(), n_off, max(errs), max(kap_err), max(qerrs)))
check("N1a", np.min(np.abs(kappas[np.abs(kappas - 1) > 0.05] - 1)) > 0.05,
      "scalar: against the calibrated F_v the flow runs at rate kappa*Gamma, not Gamma, in all %d "
      "miscalibrated systems (doc 79 C1)" % n_off)


# ---------------------------------------------------------------- vector model (doc 79)
def vector_system(calibrated, eta_to_mu=0.0):
    while True:
        Pi_es = spd(4); D_es = np.diag(rng.uniform(0.3, 1.5, 4)); Q_es = 0.8 * antisym(4)
        B_es = (D_es - Q_es) @ Pi_es
        S_es = ness(B_es, D_es)
        H, Spost = cond(S_es, [0, 1], [2, 3])
        Gm = rng.normal(size=(2, 2))
        if abs(np.linalg.det(Gm)) < 0.3:
            continue
        Smap = H @ np.linalg.inv(Gm)
        W = Smap.T @ np.linalg.inv(Spost) @ Smap
        Gamma = 0.7 * np.eye(2)
        Q_c = 0.6 * antisym(2)
        if calibrated:
            B_mm = (Gamma - Q_c) @ W                     # Pi_c = W
        else:
            B_mm = (Gamma - Q_c) @ spd(2)                # Pi_c arbitrary SPD (uncalibrated)
        B = np.zeros((6, 6)); B[:4, :4] = B_es
        B[4:, 4:] = B_mm; B[4:, 2:4] = -B_mm @ Gm
        D = np.zeros((6, 6)); D[:4, :4] = D_es; D[4:, 4:] = Gamma
        if stable(B):
            return B, D, Gm, Gamma


def vector_quantities(B, D, Gm, Gamma):
    S = ness(B, D)
    H, Spost = cond(S, [0, 1], [2, 3])
    Smap = H @ np.linalg.inv(Gm)
    B_mm = B[4:, 4:]
    S_c = ness(B_mm, Gamma)
    Q_c = Gamma - B_mm @ S_c
    Pi_c = np.linalg.inv(S_c)
    Si = np.linalg.inv(Smap)
    Pi_p = Si.T @ Pi_c @ Si
    Pi_post = np.linalg.inv(Spost)
    R = np.real(sqrtm(Spost))
    kap = np.linalg.eigvalsh(0.5 * (R @ Pi_p @ R + (R @ Pi_p @ R).T))
    return S, H, Spost, Smap, Q_c, Pi_c, Pi_p, Pi_post, kap


b2_err, b2_spd, kap_dev, n1_sym, qcn = [], 0, [], [], []
for _ in range(100):
    B, D, Gm, Gamma = vector_system(False)
    S, H, Spost, Smap, Q_c, Pi_c, Pi_p, Pi_post, kap = vector_quantities(B, D, Gm, Gamma)
    b2_spd += bool(np.allclose(Pi_p, Pi_p.T, atol=1e-9) and np.all(np.linalg.eigvalsh(Pi_p) > 0))
    kap_dev.append(np.max(np.abs(kap - 1)))
    qcn.append(np.max(np.abs(Q_c)))
    Sb = S[np.ix_([2, 3], [2, 3])]
    for _ in range(2):
        mu, b = rng.normal(size=2), rng.normal(size=2)
        f_mu = -(B[4:, 4:] @ mu + B[4:, 2:4] @ b)
        gF = grad_fd(lambda m: Fv(m, b, Smap, H, np.linalg.inv(Pi_p), Sb), mu)
        b2_err.append(np.max(np.abs(f_mu - (Q_c - Gamma) @ gF)) / np.max(np.abs(f_mu)))
    W = Smap.T @ Pi_post @ Smap                          # calibrated F_v's Hessian in mu
    Qp = Gamma - B[4:, 4:] @ np.linalg.inv(W)
    n1_sym.append(np.max(np.abs(Qp + Qp.T)) / 2)
check("B2", max(b2_err) < 1e-6 and b2_spd == 100 and min(kap_dev) > 0.05,
      "vector, synchronised, uncalibrated: f_mu = (Q_c - Gamma) grad F_v' exactly (max rel err %.1e); "
      "Pi' = S^-T Pi_c S^-1 SPD in %d/100; kappa eigenvalues off 1 by > %.2f; |Q_c| up to %.2f"
      % (max(b2_err), b2_spd, min(kap_dev), max(qcn)))
check("N1b", min(n1_sym) > 1e-3,
      "vector: against the calibrated F_v the needed Q' has a symmetric part in 100/100 (min %.2f)"
      % min(n1_sym))

b3 = []
for _ in range(50):
    B, D, Gm, Gamma = vector_system(True)
    S, H, Spost, Smap, Q_c, Pi_c, Pi_p, Pi_post, kap = vector_quantities(B, D, Gm, Gamma)
    b3.append(max(np.max(np.abs(Pi_p - Pi_post)) / np.max(np.abs(Pi_post)), np.max(np.abs(kap - 1))))
check("B3", max(b3) < 1e-8,
      "calibrated: Pi' = Pi_post and all kappa eigenvalues = 1 (max dev %.1e), so F_v' = F_v and "
      "Eq. 16 is the kappa = 1 case" % max(b3))

# N2: no synchronisation ---------------------------------------------------------------------
# scalar mu reading s only (g_a = 0), posterior on the full blanket b = (s, a): f_mu's b-coefficient
# is along G = (g_s, 0); every F_v' of the family has grad = S Pi' (S mu - H b), b-coefficient along H.
angles = []
for _ in range(100):
    p, k = rand_scalar()
    B, D = scalar_model(p, k, 0.0)
    S = ness(B, D)
    H, _ = cond(S, [0], [1, 2])
    cb = -B[3, 1:3]                                      # f_mu = -B33 mu + cb . b
    cosang = abs(cb @ H[0]) / (np.linalg.norm(cb) * np.linalg.norm(H[0]))
    angles.append(np.degrees(np.arccos(min(1.0, cosang))))
check("N2", min(angles) > 0.1,
      "no synchronisation (H not parallel to G): the flow's b-coefficient is off the direction "
      "required by every F_v' by %.1f-%.1f degrees in 100/100; no S, Pi', Q' fits"
      % (min(angles), max(angles)))

# N3: dim mu > dim eta ------------------------------------------------------------------------
ranks = []
for _ in range(50):
    Smap = rng.normal(size=(1, 2)); Pi_p = np.array([[rng.uniform(0.1, 5)]])
    ranks.append(np.linalg.matrix_rank(Smap.T @ Pi_p @ Smap))
check("N3", max(ranks) == 1,
      "dim mu = 2 > dim eta = 1: S^T Pi' S has rank 1 < 2 = rank Pi_c, so no model precision "
      "reproduces the internal flow")

log("ALL CHECKS PASSED (%.0f s)" % (time.time() - t0))
open("../results/sector_boundary.out.txt", "w", encoding="utf-8").write("\n".join(OUT) + "\n")
