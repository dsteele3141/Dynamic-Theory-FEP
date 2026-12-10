"""Assertion-driven checks for 04_docs/13_least_action_and_FEP.md.

Run:  /usr/bin/python3 time_asymmetric_action.py > ../results/time_asymmetric_action.out.txt

Linear steady state (doc 09):  dx = -B x dt + sqrt(2 Gam) dW,  B = (Gam - Q) Pi.
Exact transition over a step dt:  x1 | x0 ~ N(A x0, S),  A = expm(-B dt),  S = Sigma - A Sigma A^T,
with Sigma the stationary covariance (= Pi^-1).

The path action is minus the log path probability, so the time-antisymmetric part of the
action per step is  E[ ln p(x1|x0) - ln p(x0|x1) ]  over the stationary joint (x0, x1)
(boundary terms ln p(x0)/p(x1) average to zero at stationarity).

T1  With Q != 0, (time-antisymmetric action per step)/dt -> the entropy production rate
    (first-order convergence: error falls ~10x per decade of dt)
    tr(Gam^-1 B Sigma B^T) - tr(B)  of doc 09 as dt -> 0.
T2  With Q = 0 (detailed balance), the time-antisymmetric action vanishes for EVERY dt,
    not only in the limit: no arrow of time at equilibrium.
T3  The forward-path term alone is time-symmetric in expectation (E[forward quadratic form]
    equals the dimension d for every dt), so all of the asymmetry comes from the reversed path.
"""
import numpy as np
from scipy.linalg import expm, solve_continuous_lyapunov

rng = np.random.default_rng(20261003)
d = 2


def spd(shift):
    a = rng.normal(size=(d, d))
    return a @ a.T + shift * np.eye(d)


def asym_action_per_step(B, Gam, dt):
    Sigma = solve_continuous_lyapunov(B, 2 * Gam)
    A = expm(-B * dt)
    S = Sigma - A @ Sigma @ A.T
    Si = np.linalg.inv(S)
    # E[(x1 - A x0)^T S^-1 (x1 - A x0)] = tr(S^-1 Cov(x1 - A x0)), computed from covariances
    Cf = Sigma - (A @ Sigma) @ A.T - A @ (Sigma @ A.T) + A @ Sigma @ A.T
    fwd = np.trace(Si @ Cf)
    # Cov(x0 - A x1) with Cov(x0,x1) = Sigma A^T, Cov(x1,x0) = A Sigma
    C = Sigma - Sigma @ A.T @ A.T - A @ A @ Sigma + A @ Sigma @ A.T
    rev = np.trace(Si @ C)
    return 0.5 * (rev - fwd), fwd, Sigma


def entropy_production(B, Gam, Sigma):
    return np.trace(np.linalg.solve(Gam, B @ Sigma @ B.T)) - np.trace(B)


for trial in range(5):
    Pi, Gam = spd(2.0), spd(1.0)
    w = rng.normal(size=(d, d))
    Q = w - w.T
    B = (Gam - Q) @ Pi
    # T1
    errs = []
    for dt in (1e-2, 1e-3, 1e-4, 1e-5):
        a, fwd, Sigma = asym_action_per_step(B, Gam, dt)
        ep = entropy_production(B, Gam, Sigma)
        errs.append(abs(a / dt - ep) / ep)
        assert abs(fwd - d) < 1e-6, f"T3 failed: forward term {fwd} != d"
    ratios = [errs[i] / errs[i + 1] for i in range(len(errs) - 1)]
    assert errs[-1] < 1e-3, f"T1 failed: relative errors {errs}"
    assert all(8 < r < 12 for r in ratios), f"T1 failed: not first-order convergence {ratios}"
    # T2
    B0 = Gam @ Pi
    for dt in (1e-2, 1e-1, 1.0):
        a0, _, _ = asym_action_per_step(B0, Gam, dt)
        assert abs(a0) < 1e-8, f"T2 failed: asymmetry {a0} at dt={dt} with Q=0"
print("CHECK T1 time-antisymmetric action / dt -> entropy production rate as dt -> 0 (5 random systems): OK")
print("CHECK T2 Q = 0 (detailed balance): time-antisymmetric action = 0 for every dt: OK")
print("CHECK T3 forward-path term is time-symmetric in expectation (= d): OK")
print(f"      (example relative errors at dt = 1e-2, 1e-3, 1e-4, 1e-5: {', '.join(f'{e:.1e}' for e in errs)})")
print("ALL CHECKS PASSED")
