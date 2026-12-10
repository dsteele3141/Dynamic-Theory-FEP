"""alpha_vs_g_recheck.py -- recheck docs 58 s3 and 66 with the fixed-blanket map (doc 82).

The kappa section (docs 58, 66) builds the synchronisation map from the STEADY-STATE regression
E[mu|b] = alpha b (Friston/Da Costa convention). The derivation of Eq. 16 (doc 79) needs the
FIXED-BLANKET mean g b. Under a drive with internal lag, alpha != g. Checks:

 G1  Scalar driven blanket (doc 58 R2 setting), 200 random sets.  With the g-map,
     q_dot = (2 kappa_g T / tau)(<KL_g> - 1/(2 kappa_g)) EXACTLY (no lag term).
     With the alpha-map, the same expression leaves the lag gamma k^2 (alpha-g)^2 Var s > 0
     (negative control: the lag is > 0 in every set).
 G2  Ordering of the bounds: FEP_g = q_dot >= FEP_alpha >= T * l_s (doc 59 theorem), every set.
 G3  Eq. 16 with Friston's alpha-map fails under lag: grad F_alpha vanishes at mu = alpha s,
     the flow at mu = g s; the flow is not proportional to grad F_alpha (relative misfit > 1e-3
     in every set). With the g-map the flow equals -gamma kappa_g ... grad F_g exactly.
 G4  alpha -> g as the internal relaxation becomes fast: |alpha - g| ~ 1/(gamma k), slope -1.
 G5  Doc 66 model (vector mu, 2 components, blanket (s, a)):
     (a) full-rank G: the fixed-blanket map c = G^{-T} w exists in every set (residual 0);
     (b) rank-1 G with distinct stiffness eigenvalues and no action (doc 66 V2c): the
         steady-state map exists (w in range(M^T)) but the fixed-blanket map does not
         (w not in range(G^T)) in every set -- V2c is a lag effect.
     (c) negative control: rank-1 G with K = k*1 -- neither map exists (as doc 66 V2c-).
"""
import time
import numpy as np
from scipy.linalg import solve_continuous_lyapunov as lyap

t0 = time.time()
rng = np.random.default_rng(82)
out = []


def check(name, ok, msg):
    line = "CHECK %s : %s   %s" % (name, "OK" if ok else "FAIL", msg)
    print(line); out.append(line)
    if not ok:
        open("../results/alpha_vs_g_recheck.out.txt", "w").write("\n".join(out) + "\nFAILED %s\n" % name)
        raise SystemExit("FAILED " + name)


def ness(B, D):                         # dx = -B x dt + sqrt(2D) dW  ->  B S + S B^T = 2 D
    return lyap(B, 2 * D)


def scalar_set(gk_scale=None):
    th, lam, c = rng.uniform(0.3, 2), rng.uniform(0.3, 2), rng.uniform(0.5, 2)
    De, Ds, T = rng.uniform(0.2, 1), rng.uniform(0.05, 0.5), rng.uniform(0.5, 2)
    k, g, gam = rng.uniform(0.5, 3), rng.uniform(0.5, 2), rng.uniform(0.2, 2)
    if gk_scale is not None:
        gam = gk_scale / k
    B = np.array([[th, 0, 0], [-c, lam, 0], [0, -gam * k * g, gam * k]])
    D = np.diag([De, Ds, gam * T])
    return B, D, dict(k=k, g=g, gam=gam, T=T)


# ---------------- G1-G3 ----------------
e1, lagmin, ordok, misfit_min, e3 = 0.0, np.inf, 0, np.inf, 0.0
for _ in range(200):
    B, D, p = scalar_set(); k, g, gam, T = p["k"], p["g"], p["gam"], p["T"]
    X = ness(B, D)
    Vs = X[1, 1]; alpha = X[2, 1] / Vs; V = X[2, 2] - X[2, 1]**2 / Vs
    beta = X[0, 1] / Vs; spost = X[0, 0] - X[0, 1]**2 / Vs
    e2 = X[2, 2] - 2 * g * X[2, 1] + g**2 * Vs                     # <(mu - g s)^2>
    qdot = gam * k**2 * e2 - gam * k * T                            # Sekimoto heat rate
    tau = 1 / (gam * k)
    kg = k * spost * g**2 / (beta**2 * T); KLg = beta**2 * e2 / (2 * g**2 * spost)
    ka = k * spost * alpha**2 / (beta**2 * T); KLa = beta**2 * V / (2 * alpha**2 * spost)
    FEPg = (2 * kg * T / tau) * (KLg - 1 / (2 * kg))
    FEPa = (2 * ka * T / tau) * (KLa - 1 / (2 * ka))
    lag = gam * k**2 * (alpha - g)**2 * Vs
    e1 = max(e1, abs(qdot - FEPg) / abs(qdot), abs(qdot - FEPa - lag) / abs(qdot))
    lagmin = min(lagmin, lag / abs(qdot))
    l_s = gam * k - gam * T / V                                     # learning rate, Y = s (doc 59)
    ordok += (FEPg >= FEPa - 1e-12) and (FEPa >= T * l_s - 1e-12)
    # G3: flow vs gradients on a grid of (mu, s)
    mu, s = rng.normal(size=50), rng.normal(size=50)
    f = -gam * k * (mu - g * s)
    gFa = beta**2 / (alpha**2 * spost) * (mu - alpha * s)
    gFg = beta**2 / (g**2 * spost) * (mu - g * s)
    ca = np.dot(f, gFa) / np.dot(gFa, gFa)                          # best scalar rate for alpha-map
    misfit_min = min(misfit_min, np.linalg.norm(f - ca * gFa) / np.linalg.norm(f))
    e3 = max(e3, np.abs(f + gam * T * kg * gFg).max() / np.abs(f).max())   # f = -Gamma kappa_g dF_g, Gamma = gam T
check("G1", e1 < 1e-10 and lagmin > 1e-6,
      "g-map: q_dot = FEP_g exactly; alpha-map: q_dot = FEP_alpha + lag (max rel. err %.1e); lag/q_dot >= %.1e in 200/200" % (e1, lagmin))
check("G2", ordok == 200, "q_dot = FEP_g >= FEP_alpha >= T l_s in %d/200 sets" % ordok)
check("G3", misfit_min > 1e-3 and e3 < 1e-10,
      "alpha-map: flow not proportional to grad F (min rel. misfit %.3f); g-map: f = -Gamma kappa_g grad F_g to %.1e" % (misfit_min, e3))

# ---------------- G4 ----------------
R = np.array([10., 100., 1000., 10000.]); sl = []
for _ in range(30):
    st = rng.bit_generator.state; dev = []
    for r in R:
        rng.bit_generator.state = st
        B, D, p = scalar_set(gk_scale=r); X = ness(B, D)
        dev.append(abs(X[2, 1] / X[1, 1] - p["g"]))
    sl.append(np.polyfit(np.log(R), np.log(dev), 1)[0])
check("G4", np.all(np.abs(np.array(sl) + 1) < 0.1), "|alpha - g| ~ (gamma k)^slope, slopes %.3f..%.3f" % (min(sl), max(sl)))


# ---------------- G5: doc 66 model ----------------
def vec_set(G, K, h=None):
    th, lam, c, rho = rng.uniform(0.3, 2), rng.uniform(0.3, 2), rng.uniform(0.5, 2), rng.uniform(0.5, 2)
    gam, T = 1.0, 1.0
    hv = np.zeros(2) if h is None else h
    # x = (eta, s, a, mu1, mu2); dx = -B x
    B = np.zeros((5, 5))
    B[0, 0] = th
    B[1, 0], B[1, 1], B[1, 2] = -c, lam, -1.0
    B[2, 2] = rho; B[2, 3:] = rho * hv
    B[3:, 3:] = gam * K; B[3:, 1:3] = -gam * K @ G
    D = np.diag([0.5, 0.2, 0.2, gam * T, gam * T])
    X = ness(B, D)
    Cb = X[1:3, 1:3]
    w = np.linalg.solve(Cb, X[1:3, 0])                       # E[eta|b] = w^T b
    M = X[3:, 1:3] @ np.linalg.inv(Cb)                       # E[mu|b] = M b (steady state)
    return w, M


def in_range(A, w):                                          # residual of best c with A^T c = w
    c, *_ = np.linalg.lstsq(A.T, w, rcond=None)
    return np.linalg.norm(A.T @ c - w) / np.linalg.norm(w)


ra, rb_ss, rb_fix, rc_ss, rc_fix = 0.0, 0.0, np.inf, np.inf, np.inf
for _ in range(200):
    Q, _ = np.linalg.qr(rng.normal(size=(2, 2))); K = Q @ np.diag(rng.uniform(0.5, 3, 2)) @ Q.T
    G = rng.normal(size=(2, 2)); w, M = vec_set(G, K, h=rng.normal(size=2))
    ra = max(ra, in_range(G, w))
    u, v = rng.normal(size=2), rng.normal(size=2); G1 = np.outer(u, v)
    Kd = Q @ np.diag([0.5, 3.0]) @ Q.T
    w, M = vec_set(G1, Kd)
    rb_ss = max(rb_ss, in_range(M, w)); rb_fix = min(rb_fix, in_range(G1, w))
    w, M = vec_set(G1, 1.5 * np.eye(2))
    rc_ss = min(rc_ss, in_range(M, w)); rc_fix = min(rc_fix, in_range(G1, w))
check("G5", ra < 1e-10 and rb_ss < 1e-8 and rb_fix > 1e-3 and rc_ss > 1e-3 and rc_fix > 1e-3,
      "full-rank G: fixed-b map residual %.1e; rank-1 G, distinct K: steady-state map %.1e, fixed-b map >= %.3f; "
      "control K = k*1: steady-state >= %.3f, fixed-b >= %.3f" % (ra, rb_ss, rb_fix, rc_ss, rc_fix))

line = "ALL CHECKS PASSED (%.0f s)" % (time.time() - t0); print(line); out.append(line)
open("../results/alpha_vs_g_recheck.out.txt", "w").write("\n".join(out) + "\n")
