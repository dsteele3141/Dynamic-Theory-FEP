"""Short additions to Paper A v3, step 3 (doc 93): innovations (B5), circulation in one well (D2),
nested blankets (F2). Linear-Gaussian only.

Checks
W1  calibrated estimator => white innovations of unit normalised variance. Scalar random-walk state
    x' = x + w (var q), sensed y = x + v (var r); steady Kalman filter with believed (q', r').
    Analytic innovation autocovariance at lag k >= 1:
        c_k = (1-K')^(k-1) [ (1-K') V_eps - K' r ],  V_eps = (q + K'^2 r)/(1 - (1-K')^2),
    normalised variance (V_eps + r)/S'. With (q', r') = (q, r): c_1..c_5 = 0 and normalised
    variance = 1 (200 random q, r).
W2  wrong gain => serial correlation: believed q'/r' < q/r (gain too small) gives rho_1 > 0,
    q'/r' > q/r (gain too large) gives rho_1 < 0 (200 each). Negative control for W1.
W3  right gain, wrong confidence: (q', r') = c (q, r) leaves the gain, so the innovations are white,
    but the normalised variance is 1/c = kappa (the believed posterior precision over the true one).
    So whiteness tests the gain and the normalised variance reads kappa (200).
W4  simulation (n = 2e5 steps) agrees with W1-W3 within sampling error (rho_1 and normalised variance).
C1  constant Q leaves p_ss unchanged: for M = -(Gamma - Q) Pi, the Lyapunov covariance is Pi^-1 for any
    antisymmetric Q (200 random 2-4 dim systems).
C2  but changes the dynamics: the lag derivative of the stationary cross-correlation at zero lag is
    dC/dtau(0) = M Pi^-1 = Q - Gamma, so Q is exactly its antisymmetric part (the time asymmetry of the
    cross-correlations); control Q = 0: symmetric (200).
C3  rotation within the one well: M has complex eigenvalues in most random systems (reported), and in
    every 2-D system with Gamma = g I, Pi = p I (lambda = -g p +- i q p); control Q = 0: real spectrum
    always (Gamma Pi is similar to a symmetric matrix). Complex eigenvalues are NOT guaranteed by Q != 0
    in general (first version of this check assumed so and failed).
N1  nested path blankets. Two units, each (s_i, a_i, mu_i); unit 1 senses eta and a_2 and acts on eta;
    unit 2 senses a_1 only. Each unit has a path blanket (sensory not driven by internal, active not
    driven by external, internal and external not coupled), and the collective has one, with blanket
    {s1, a1, a2} and internal {mu1, s2, mu2}: the precision of the discretised path (given x_0) has zero
    blocks between internal and external paths at both levels (exact zero, random coefficients, 100).
N2  negative control: if s2 also senses eta, each unit still has its blanket but the collective grouping
    {mu1, s2, mu2} does not (nonzero block). Grouping s2 into the collective blanket restores it.
"""
import time
import numpy as np
from scipy.linalg import solve_continuous_lyapunov

t0 = time.time()
rng = np.random.default_rng(93)
OUT = []


def log(s):
    print(s); OUT.append(s)


def check(name, ok, msg):
    log("CHECK %s : %s   %s" % (name, "OK" if ok else "FAIL", msg))
    if not ok:
        raise SystemExit("FAILED " + name)


# W: innovations --------------------------------------------------------------------------
def kf(qb, rb):
    """Believed steady prior variance P', gain K', innovation variance S'."""
    P = (qb + np.sqrt(qb * qb + 4 * qb * rb)) / 2
    return P, P / (P + rb), P + rb


def innov(q, r, qb, rb, kmax=5):
    P, K, S = kf(qb, rb)
    Ve = (q + K * K * r) / (1 - (1 - K) ** 2)
    c = np.array([(1 - K) ** (k - 1) * ((1 - K) * Ve - K * r) for k in range(1, kmax + 1)])
    v = Ve + r
    return c / v, v / S, K


w1, w1v = [], []
w2lo, w2hi = [], []
w3, w3v = [], []
for _ in range(200):
    q, r = rng.uniform(0.01, 2), rng.uniform(0.01, 2)
    rho, nv, _ = innov(q, r, q, r)
    w1.append(np.max(np.abs(rho))); w1v.append(abs(nv - 1))
    f = rng.uniform(0.1, 0.8)
    w2lo.append(innov(q, r, f * q, r)[0][0])           # gain too small
    w2hi.append(innov(q, r, q / f, r)[0][0])           # gain too large
    c = rng.uniform(0.2, 5)
    rho, nv, _ = innov(q, r, c * q, c * r)
    w3.append(np.max(np.abs(rho))); w3v.append(abs(nv - 1 / c) * c)
check("W1", max(w1) < 1e-12 and max(w1v) < 1e-12,
      "calibrated: rho_1..5 = 0 (%.0e), normalised innovation variance 1 (%.0e), 200 filters"
      % (max(w1), max(w1v)))
check("W2", min(w2lo) > 1e-4 and max(w2hi) < -1e-4,
      "wrong gain: believed volatility too low -> rho_1 in [%.3f, %.3f] > 0; too high -> rho_1 in "
      "[%.3f, %.3f] < 0 (control for W1)" % (min(w2lo), max(w2lo), min(w2hi), max(w2hi)))
check("W3", max(w3) < 1e-12 and max(w3v) < 1e-12,
      "right gain, wrong confidence (q', r') = c (q, r): white (%.0e) but normalised variance = 1/c "
      "= kappa (%.0e): whiteness tests the gain, the normalised variance reads kappa" % (max(w3), max(w3v)))


def simulate(q, r, qb, rb, n=200000):
    P, K, S = kf(qb, rb)
    w = rng.normal(0, np.sqrt(q), n); v = rng.normal(0, np.sqrt(r), n)
    x = np.cumsum(w); xh = 0.0; e = np.empty(n)
    for t in range(n):                       # plain loop, n = 2e5 is under 1 s
        e[t] = x[t] + v[t] - xh
        xh += K * e[t]
    e = e[1000:]
    return np.corrcoef(e[:-1], e[1:])[0, 1], e.var() / S


sim = []
for (qb, rb) in [(0.5, 1.0), (0.1, 1.0), (2.5, 1.0), (1.5, 3.0)]:
    rs, vs = simulate(0.5, 1.0, qb, rb)
    rho, nv, _ = innov(0.5, 1.0, qb, rb)
    sim.append((abs(rs - rho[0]), abs(vs - nv) / nv))
check("W4", max(s[0] for s in sim) < 0.01 and max(s[1] for s in sim) < 0.02,
      "simulation (2e5 steps; calibrated, too low, too high, scaled x3) matches analytic rho_1 "
      "(max dev %.3f) and normalised variance (max rel dev %.3f)"
      % (max(s[0] for s in sim), max(s[1] for s in sim)))


# C: circulation in one well ---------------------------------------------------------------
c1, c2, c2ctl, ncx, c3ctl, c3iso = [], [], [], 0, [], []
for _ in range(200):
    n = rng.integers(2, 5)
    X = rng.normal(size=(n, n)); Pi = X @ X.T + 0.3 * np.eye(n)
    G = np.diag(rng.uniform(0.2, 2, n))
    Y = rng.normal(size=(n, n)); Q = Y - Y.T
    M = -(G - Q) @ Pi
    M0 = -G @ Pi
    S = solve_continuous_lyapunov(M, -2 * G)
    c1.append(np.max(np.abs(S @ Pi - np.eye(n))))
    D = M @ S                                            # dC/dtau at 0, C(tau) = expm(M tau) S
    c2.append(np.max(np.abs((D - D.T) / 2 - Q)) + np.max(np.abs((D + D.T) / 2 + G)))
    D0 = M0 @ np.linalg.inv(Pi)
    c2ctl.append(np.max(np.abs(D0 - D0.T)))
    ncx += np.max(np.abs(np.linalg.eigvals(M).imag)) > 1e-9
    c3ctl.append(np.max(np.abs(np.linalg.eigvals(M0).imag)))
    g, pp, q = rng.uniform(0.2, 2), rng.uniform(0.2, 2), rng.uniform(0.05, 2)
    lam = np.linalg.eigvals(-(g * np.eye(2) - np.array([[0, q], [-q, 0]])) * pp)
    c3iso.append(abs(np.max(np.abs(lam.imag)) - q * pp))
check("C1", max(c1) < 1e-8,
      "constant Q leaves p_ss = N(0, Pi^-1) unchanged (%.0e), 200 systems of dim 2-4" % max(c1))
check("C2", max(c2) < 1e-10 and max(c2ctl) < 1e-12,
      "dC/dtau(0) = Q - Gamma exactly (%.0e): Q is the time asymmetry of the cross-correlations; "
      "control Q = 0 symmetric (%.0e)" % (max(c2), max(c2ctl)))
check("C3", max(c3iso) < 1e-12 and max(c3ctl) < 1e-10 and ncx > 0,
      "rotation in one well: complex spectrum in %d/200 random systems and in every isotropic 2-D one "
      "(Im lambda = q p, %.0e); control Q = 0 real (%.0e)" % (ncx, max(c3iso), max(c3ctl)))


# N: nested blankets -----------------------------------------------------------------------
NAMES = ["eta", "s1", "a1", "mu1", "s2", "a2", "mu2"]
I = {k: i for i, k in enumerate(NAMES)}
EDGES = [  # (target, source): target's drift depends on source (self-terms added separately)
    ("eta", "a1"),
    ("s1", "eta"), ("s1", "a1"), ("s1", "a2"),
    ("a1", "s1"), ("a1", "mu1"),
    ("mu1", "s1"), ("mu1", "a1"),
    ("s2", "a1"),
    ("a2", "s2"), ("a2", "mu2"),
    ("mu2", "s2"), ("mu2", "a2"),
]


def drift(edges):
    n = len(NAMES)
    A = np.diag(-rng.uniform(1, 3, n))
    for tgt, src in edges:
        A[I[tgt], I[src]] = rng.normal(0, 0.5)
    return A


def path_block(A, internal, external, dt=0.05, T=6):
    """Max |precision| between internal and external paths x_1..x_T given x_0 (Euler, diag noise)."""
    n = A.shape[0]
    F = np.eye(n) + dt * A
    Dinv = np.diag(1 / (dt * rng.uniform(0.2, 2, n)))
    N = n * T
    J = np.zeros((N, N))
    for t in range(T):                       # term (x_{t+1} - F x_t)^T Dinv (x_{t+1} - F x_t)
        i1 = slice(t * n, (t + 1) * n)
        J[i1, i1] += Dinv
        if t > 0:
            i0 = slice((t - 1) * n, t * n)
            J[i0, i0] += F.T @ Dinv @ F
            J[i0, i1] -= F.T @ Dinv
            J[i1, i0] -= Dinv @ F
    ii = [t * n + I[k] for t in range(T) for k in internal]
    ee = [t * n + I[k] for t in range(T) for k in external]
    return np.max(np.abs(J[np.ix_(ii, ee)]))


levels = {
    "unit 1": (["mu1"], ["eta", "s2", "a2", "mu2"]),
    "unit 2": (["mu2"], ["eta", "s1", "a1", "mu1"]),
    "collective": (["mu1", "s2", "mu2"], ["eta"]),
}
n1 = {k: [] for k in levels}
n2_coll, n2_units, n2_fix = [], [], []
for _ in range(100):
    A = drift(EDGES)
    for k, (inn, ext) in levels.items():
        n1[k].append(path_block(A, inn, ext))
    B = drift(EDGES + [("s2", "eta")])
    n2_coll.append(path_block(B, *levels["collective"]))
    n2_units.append(max(path_block(B, *levels["unit 1"]), path_block(B, *levels["unit 2"])))
    n2_fix.append(path_block(B, ["mu1", "mu2"], ["eta"]))
check("N1", max(max(v) for v in n1.values()) == 0.0,
      "each unit has a path blanket and so does the collective (blanket {s1, a1, a2}, internal "
      "{mu1, s2, mu2}): internal-external path precision exactly 0 at both levels, 100 systems")
check("N2", min(n2_coll) > 1e-6 and max(n2_units) == 0.0 and max(n2_fix) == 0.0,
      "control: s2 also senses eta -> units keep their blankets (0) but the grouping {mu1, s2, mu2} "
      "fails (block >= %.1e); with s2 in the collective blanket it holds again (0)" % min(n2_coll))

log("ALL CHECKS PASSED (%.1f s)" % (time.time() - t0))
open("../results/step3_checks.out.txt", "w", encoding="utf-8").write("\n".join(OUT) + "\n")
