"""Regulation: action in the inference sector (doc 92; Paper A v3 step 2, items B1-B3 of
paper-A-needs-to-cover). Linear-Gaussian only. Builds on doc 90 (homeostasis_lqg.py) and
Paper B's B08 (homeostasis_inference.py); Paper A owns these results, Paper B cites them.

Model. Regulated variable eta: d eta = (-a eta + u + d) dt + sqrt(2 D) dW, sensed as y = eta + noise
(variance r). Set point eta*.

Checks
R1  gain = relative precision. (a) Laplace form: the internal state's fixed point is
    mu = (pi_s s + pi_p eta*)/(pi_s + pi_p): the weight on the senses is the relative precision.
    (b) Steady Kalman-Bucy gain K = P H^T R^-1 (scalar: k1 = P/r = posterior variance x sensory
    precision), from the Riccati equation, 100 random multivariate systems.
R2  integral gain = believed volatility of the load: a random-walk load (volatility q_d) in the
    model gives the steady Kalman gain on the load k2 = sqrt(q_d/r) exactly, for any leak a and
    process noise q_x (200 random loops); analytic from the (2,2) Riccati entry.
R3  the Kalman controller (certainty equivalence u = -l x_hat - d_hat) is an integral controller:
    the controller has a pole at s = 0 and rejects a constant load exactly (200 loops); negative
    control: a model without the load (q_d = 0) leaves an offset.
R4  set point = prior preference, action = descent on F. Laplace F = pi_s (s - mu)^2/2 + pi_p (mu - eta*)^2/2;
    perception d mu = -k_mu dF/dmu, action du = -k_a dF/du (ds/du = +1). For any constant load d,
    leak a and gains (stable), the steady state is s = mu = eta*: action integrates the sensory
    prediction error (internal model principle), and the mean of the closed-loop NESS of eta is eta*,
    the prior preference (200 random loops, with noise: NESS mean from the linear mean equation).
    Negative controls: (i) pi_p = 0 (no prior preference): no unique steady state (singular);
    (ii) proportional action u = -l (mu - eta*) instead of descent: offset that grows with d.
R5  the active-inference loop of R4 is driven: sigma > 0 in every loop (non-reciprocal coupling);
    negative control: a reciprocal (Le Chatelier) coupling of the same variables has sigma = 0.
"""
import time
import numpy as np
from scipy.linalg import solve_continuous_are, solve_continuous_lyapunov

t0 = time.time()
rng = np.random.default_rng(92)
OUT = []


def log(s):
    print(s); OUT.append(s)


def check(name, ok, msg):
    log("CHECK %s : %s   %s" % (name, "OK" if ok else "FAIL", msg))
    if not ok:
        raise SystemExit("FAILED " + name)


def stable(B):
    return np.all(np.linalg.eigvals(B).real < -1e-6)


def kalman(A, H, Qn, R):
    """Steady Kalman-Bucy: P from the filter Riccati, K = P H^T R^-1."""
    P = solve_continuous_are(A.T, H.T, Qn, R)
    return P, P @ H.T @ np.linalg.inv(R)


# R1 ----------------------------------------------------------------------------------------
r1a = []
for _ in range(100):
    ps, pp, s, es = rng.uniform(0.1, 10), rng.uniform(0.1, 10), rng.normal(), rng.normal()
    dF = lambda m: -ps * (s - m) + pp * (m - es)
    m = (ps * s + pp * es) / (ps + pp)
    r1a.append(abs(dF(m)))
r1b = []
for _ in range(100):
    n, k = 3, 2
    A = rng.normal(size=(n, n)) - 2 * np.eye(n)
    H = rng.normal(size=(k, n))
    X = rng.normal(size=(n, n)); Qn = X @ X.T + 0.1 * np.eye(n)
    Y = rng.normal(size=(k, k)); R = Y @ Y.T + 0.1 * np.eye(k)
    P, K = kalman(A, H, Qn, R)
    res = A @ P + P @ A.T + Qn - P @ H.T @ np.linalg.solve(R, H @ P)
    r1b.append(max(np.max(np.abs(res)), np.max(np.abs(K - P @ H.T @ np.linalg.inv(R)))))
check("R1", max(r1a) < 1e-12 and max(r1b) < 1e-8,
      "relative precision: Laplace fixed point weights the senses by pi_s/(pi_s+pi_p) (%.0e); steady "
      "Kalman-Bucy gain K = P H^T R^-1 with P the Riccati solution, 100 random 3x2 systems (%.0e)"
      % (max(r1a), max(r1b)))


# R2 ----------------------------------------------------------------------------------------
def aug(a, qx, qd, r):
    A = np.array([[-a, 1.0], [0.0, 0.0]]); H = np.array([[1.0, 0.0]])
    return kalman(A, H, np.diag([qx, qd]), np.array([[r]]))


r2 = []
for _ in range(200):
    a, qx, qd, r = rng.uniform(-0.5, 3), rng.uniform(1e-3, 1), rng.uniform(1e-3, 1), rng.uniform(1e-3, 1)
    P, K = aug(a, qx, qd, r)
    r2.append(abs(K[1, 0] - np.sqrt(qd / r)) / np.sqrt(qd / r))
check("R2", max(r2) < 1e-8,
      "random-walk load in the model: k2 = sqrt(q_d/r) exactly for any leak a (incl. unstable) and q_x, "
      "200 loops, max rel dev %.1e" % max(r2))


# R3 ----------------------------------------------------------------------------------------
def kalman_loop(a, l, k1, k2):
    """States (x, x_hat, d_hat); input d. Returns closed-loop matrix M and load input vector."""
    # x' = -a x + u + d ; u = -l xh - dh
    # xh' = -a xh + u + dh + k1 (x - xh) ; dh' = k2 (x - xh)
    M = np.array([[-a, -l, -1.0],
                  [k1, -a - l - k1, 0.0],
                  [k2, -k2, 0.0]])
    return M, np.array([1.0, 0.0, 0.0])


r3_pole, r3_x, r3_off, n3 = [], [], [], 0
while n3 < 200:
    a, qx, qd, r, l = rng.uniform(0.05, 2), rng.uniform(1e-3, 1), rng.uniform(1e-3, 1), rng.uniform(1e-3, 1), rng.uniform(0.2, 3)
    P, K = aug(a, qx, qd, r); k1, k2 = K[0, 0], K[1, 0]
    Ac = np.array([[-a - l - k1, 0.0], [-k2, 0.0]])          # controller from y to (x_hat, d_hat)
    M, e = kalman_loop(a, l, k1, k2)
    if not stable(M):
        continue
    n3 += 1
    r3_pole.append(np.min(np.abs(np.linalg.eigvals(Ac))))
    d = rng.uniform(-2, 2)
    xs = np.linalg.solve(M, -e * d)
    r3_x.append(abs(xs[0]))
    # negative control: model without the load (q_d = 0): no d_hat, u = -l x_hat
    P0, K0 = kalman(np.array([[-a]]), np.array([[1.0]]), np.array([[qx]]), np.array([[r]]))
    M0 = np.array([[-a, -l], [K0[0, 0], -a - l - K0[0, 0]]])
    xs0 = np.linalg.solve(M0, -np.array([1.0, 0.0]) * d)
    r3_off.append(abs(xs0[0]) / abs(d))
check("R3", max(r3_pole) < 1e-12 and max(r3_x) < 1e-10 and min(r3_off) > 1e-3,
      "Kalman controller has a pole at s = 0 (%.0e) and rejects a constant load exactly (|x_ss| <= %.0e), "
      "200 loops; model without the load leaves offset/d >= %.3f (control)"
      % (max(r3_pole), max(r3_x), min(r3_off)))


# R4 + R5 -----------------------------------------------------------------------------------
def ai_loop(a, ps, pp, km, ka):
    """States (eta, mu, u); s = eta (noise in the sensor enters as noise on mu's input).
    eta' = -a eta + u + d ; mu' = km[ps (eta - mu) - pp (mu - es)] ; u' = -ka ps (eta - mu)."""
    M = np.array([[-a, 0.0, 1.0],
                  [km * ps, -km * (ps + pp), 0.0],
                  [-ka * ps, ka * ps, 0.0]])
    c_es = np.array([0.0, km * pp, 0.0])     # coefficient of eta*
    c_d = np.array([1.0, 0.0, 0.0])          # coefficient of d
    return M, c_es, c_d


r4, r4_ness, r4_sig, n4, nc_sing, nc_off, recip_sig = [], [], [], 0, [], [], []
while n4 < 200:
    a, ps, pp = rng.uniform(-0.3, 2), rng.uniform(0.2, 5), rng.uniform(0.2, 5)
    km, ka = rng.uniform(0.5, 5), rng.uniform(0.1, 3)
    M, ce, cd = ai_loop(a, ps, pp, km, ka)
    if not stable(M):
        continue
    n4 += 1
    es, d = rng.normal(), rng.uniform(-2, 2)
    xs = np.linalg.solve(M, -(ce * es + cd * d))           # steady state (= NESS mean under noise)
    r4.append(max(abs(xs[0] - es), abs(xs[1] - es)))
    # NESS with noise on eta, mu, u: mean m solves M m + c = 0 (linear), covariance from Lyapunov
    D = np.diag([rng.uniform(0.1, 1), rng.uniform(0.1, 1), rng.uniform(0.01, 0.2)])
    S = solve_continuous_lyapunov(M, -2 * D)
    Q = -D - M @ S                                           # M = -(D - Q) Pi  ->  Q = -D - M S
    # entropy production rate for linear OU: sigma = tr(M^T D^-1 M S) + tr(M)  (k_B = 1)
    sig = np.trace(M.T @ np.linalg.inv(D) @ M @ S) + np.trace(M)
    r4_sig.append(sig)
    # (i) no prior preference: steady-state matrix singular
    M0, _, _ = ai_loop(a, ps, 0.0, km, ka)
    nc_sing.append(abs(np.linalg.det(M0)))
    # (ii) proportional action u = -l (mu - es): states (eta, mu)
    l = rng.uniform(0.5, 3)
    Mp = np.array([[-a, -l], [km * ps, -km * (ps + pp)]])
    if stable(Mp):
        xp = np.linalg.solve(Mp, -np.array([1.0, 0.0]) * d)      # set point eta* = 0
        expect = 1.0 / (a + l * ps / (ps + pp))                    # analytic offset/d
        nc_off.append(min(abs(xp[0]) / abs(d), 1.0 if abs(abs(xp[0] / d) - abs(expect)) < 1e-9 else 0.0))
    # R5 control: reciprocal coupling of eta and a buffer b: M = -D_r Pi_r, Pi_r SPD -> sigma = 0
    X = rng.normal(size=(3, 3)); Pi_r = X @ X.T + 0.3 * np.eye(3)
    Mr = -D @ Pi_r
    Sr = solve_continuous_lyapunov(Mr, -2 * D)
    recip_sig.append(abs(np.trace(Mr.T @ np.linalg.inv(D) @ Mr @ Sr) + np.trace(Mr)))
check("R4", max(r4) < 1e-10 and max(nc_sing) < 1e-12 and min(nc_off) > 1e-3,
      "action = descent on Laplace F: steady state s = mu = eta* for any load, leak and gains, 200 loops "
      "(%.0e), so the NESS mean of eta is the prior preference; controls: no prior preference -> "
      "singular (det %.0e); proportional action -> offset/d >= %.3f"
      % (max(r4), max(nc_sing), min(nc_off)))
check("R5", min(r4_sig) > 1e-6 and max(recip_sig) < 1e-10,
      "the active-inference loop is driven: sigma in [%.3f, %.1f] k_B per unit time, 200/200 > 0; "
      "reciprocal (Le Chatelier) coupling sigma = 0 (%.0e)" % (min(r4_sig), max(r4_sig), max(recip_sig)))

log("ALL CHECKS PASSED (%.0f s)" % (time.time() - t0))
open("../results/regulation.out.txt", "w", encoding="utf-8").write("\n".join(OUT) + "\n")
