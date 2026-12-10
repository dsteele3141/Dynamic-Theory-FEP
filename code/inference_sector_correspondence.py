"""Assertion-driven correspondence checks for 04_docs/17_inference_sector_correspondence.md.

Run:  /usr/bin/python3 inference_sector_correspondence.py > ../results/inference_sector_correspondence.out.txt

C1  Linear-Gaussian limit = least action. For x_{t+1} = a x_t + w (var q), y_t = x_t + v (var r),
    x_0 ~ N(m0, p0), the Kalman (Rauch-Tung-Striebel) smoother means equal the unique
    minimiser of the discrete minimum-energy (Onsager-Machlup) action
        A[x] = (x_0-m0)^2/p0 + sum (x_{t+1} - a x_t)^2/q + sum (y_t - x_t)^2/r,
    and the Kalman FILTER estimate at the final time equals the last component of that
    minimiser. Checked in 1-D and in 3-D (matrix) form.
C2  Rescorla-Wagner limit. For a random-walk arm (a = 1) with fixed noise, the Kalman gain
    converges to K_inf = P/(P + r) with steady-state prior variance P = (q + sqrt(q^2 + 4qr))/2,
    after which the update mu <- mu + K delta is exactly Rescorla-Wagner with learning rate
    alpha = K_inf; trial-by-trial Kalman and RW estimates converge.
C3  Onsager reciprocity limit. For dx = -(Gam - Q) Pi x dt + noise, thermodynamic force
    X = -Pi x and mean flux J = (Gam - Q) X, so the Onsager matrix is L = Gam - Q:
    symmetric (reciprocity) iff Q = 0. Reciprocity is recovered in the no-circulation
    (equilibrium) limit and broken far from equilibrium. NOTE: given doc 09's decomposition
    this is close to definitional (the flux-force line holds by construction); its content
    is that the reciprocity limit is exactly the Q -> 0 limit already used elsewhere.
N1  Negative control for C1: a wrong process-noise variance in the action gives a
    minimiser that differs from the Kalman smoother.
"""
import numpy as np

rng = np.random.default_rng(20261003)


# ---------------------------------------------------------------- C1 (matrix form)
def simulate(Am, Qm, Rm, m0, P0, T):
    d = len(m0)
    x = rng.multivariate_normal(m0, P0)
    xs, ys = [], []
    for _ in range(T):
        xs.append(x)
        ys.append(x + rng.multivariate_normal(np.zeros(d), Rm))
        x = Am @ x + rng.multivariate_normal(np.zeros(d), Qm)
    return np.array(xs), np.array(ys)


def kalman_rts(Am, Qm, Rm, m0, P0, ys):
    T, d = ys.shape
    mf, Pf, mp, Pp = [], [], [], []
    m, P = m0.copy(), P0.copy()
    for t in range(T):
        if t > 0:
            m, P = Am @ m, Am @ P @ Am.T + Qm
        mp.append(m); Pp.append(P)
        K = P @ np.linalg.inv(P + Rm)
        m = m + K @ (ys[t] - m)
        P = (np.eye(d) - K) @ P
        mf.append(m); Pf.append(P)
    ms = [None] * T
    ms[-1] = mf[-1]
    for t in range(T - 2, -1, -1):
        G = Pf[t] @ Am.T @ np.linalg.inv(Pp[t + 1])
        ms[t] = mf[t] + G @ (ms[t + 1] - mp[t + 1])
    return np.array(mf), np.array(ms)


def least_action(Am, Qm, Rm, m0, P0, ys):
    """Minimise the quadratic action exactly: solve H x = g."""
    T, d = ys.shape
    n = T * d
    H, g = np.zeros((n, n)), np.zeros(n)
    blk = lambda t: slice(t * d, (t + 1) * d)
    P0i, Qi, Ri = map(np.linalg.inv, (P0, Qm, Rm))
    H[blk(0), blk(0)] += P0i; g[blk(0)] += P0i @ m0
    for t in range(T):
        H[blk(t), blk(t)] += Ri; g[blk(t)] += Ri @ ys[t]
    for t in range(T - 1):
        # (x_{t+1} - A x_t)^T Q^-1 (x_{t+1} - A x_t)
        H[blk(t + 1), blk(t + 1)] += Qi
        H[blk(t), blk(t)] += Am.T @ Qi @ Am
        H[blk(t + 1), blk(t)] -= Qi @ Am
        H[blk(t), blk(t + 1)] -= Am.T @ Qi
    return np.linalg.solve(H, g).reshape(T, d)


for d in (1, 3):
    for trial in range(10):
        R_ = rng.normal(size=(d, d))
        Am = np.eye(d) * 0.9 + 0.1 * R_ / np.linalg.norm(R_)
        Qm = (lambda M: M @ M.T + 0.2 * np.eye(d))(rng.normal(size=(d, d)) * 0.5)
        Rm = (lambda M: M @ M.T + 0.3 * np.eye(d))(rng.normal(size=(d, d)) * 0.5)
        m0, P0 = rng.normal(size=d), np.eye(d) * 1.5
        _, ys = simulate(Am, Qm, Rm, m0, P0, T=25)
        mf, ms = kalman_rts(Am, Qm, Rm, m0, P0, ys)
        xa = least_action(Am, Qm, Rm, m0, P0, ys)
        assert np.allclose(ms, xa, atol=1e-9), f"C1 failed: smoother != least action (d={d})"
        assert np.allclose(mf[-1], xa[-1], atol=1e-9), f"C1 failed: final filter != least action (d={d})"
        # N1: wrong process noise in the action
        xbad = least_action(Am, Qm * 4.0, Rm, m0, P0, ys)
        assert not np.allclose(ms, xbad, atol=1e-3), "N1 failed: wrong action matched smoother"
print("CHECK C1 Kalman smoother = minimiser of the least-action (minimum-energy) objective; "
      "final filter estimate = its last point (1-D and 3-D, 20 cases): OK")
print("CHECK N1 negative control: action with wrong process noise does not match: OK")

# ---------------------------------------------------------------- C2
for trial in range(10):
    q, r = rng.uniform(0.05, 2.0), rng.uniform(0.1, 3.0)
    # steady-state prior variance P- solves P- = (P- r)/(P- + r) + q  ->  P-^2 - q P- - q r = 0
    Pm = (q + np.sqrt(q**2 + 4 * q * r)) / 2
    K_inf = Pm / (Pm + r)
    # run Kalman from a diffuse start and Rescorla-Wagner with alpha = K_inf on the same data
    T = 400
    x, mu_k, P, mu_rw = 0.0, 0.0, 10.0, 0.0
    gains, diff = [], []
    for t in range(T):
        y = x + rng.normal(0, np.sqrt(r))
        K = P / (P + r)
        mu_k += K * (y - mu_k); P = (1 - K) * P + q
        mu_rw += K_inf * (y - mu_rw)
        gains.append(K); diff.append(abs(mu_k - mu_rw))
        x += rng.normal(0, np.sqrt(q))
    assert abs(gains[-1] - K_inf) < 1e-10, "C2 failed: gain did not converge to K_inf"
    assert max(diff[-100:]) < 1e-8 and diff[0] > 1e-3, "C2 failed: Kalman did not converge to RW"
print("CHECK C2 fixed-noise Kalman gain -> K_inf; estimates converge to Rescorla-Wagner "
      "with alpha = K_inf (10 cases): OK")

# ---------------------------------------------------------------- C3
for trial in range(20):
    d = 4
    Gm = rng.normal(size=(d, d)); Gam = Gm @ Gm.T + np.eye(d)
    W = rng.normal(size=(d, d)); Q = W - W.T
    L_eq, L_neq = Gam, Gam - Q
    assert np.allclose(L_eq, L_eq.T), "C3 failed: equilibrium L not symmetric"
    assert not np.allclose(L_neq, L_neq.T), "C3 failed: circulation did not break reciprocity"
    # flux-force relation holds by construction: J = -(Gam - Q) Pi x = L X with X = -Pi x
    Pm_ = (lambda M: M @ M.T + d * np.eye(d))(rng.normal(size=(d, d)))
    x = rng.normal(size=d)
    assert np.allclose(-(Gam - Q) @ Pm_ @ x, L_neq @ (-Pm_ @ x)), "C3 flux-force failed"
print("CHECK C3 Onsager matrix L = Gam - Q: symmetric (reciprocity) iff Q = 0 (20 cases): OK")

print("ALL CHECKS PASSED")
