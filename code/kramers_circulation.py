"""Kramers escape with circulation (doc 24; roadmap P3).

Run:  /usr/bin/python3 kramers_circulation.py > ../results/kramers_circulation.out.txt

Double well with circulation (doc 19):  I(x, y) = x^4/4 - a x^2/2 + c y^2/2,
    dX = -(Gam - Q) grad I dt + sqrt(2 eps Gam) dW,   Gam = diag(g1, g2),  Q = q [[0, 1], [-1, 0]].
The steady state is exactly exp(-I/eps) for constant Q, so the quasi-potential is I and the
barrier is Delta V = I(saddle) - I(minimum) = a^2/4, whatever q.

Eyring-Kramers formula for irreversible diffusions (Bouchet & Reygner 2016):
    k = lambda_+ / (2 pi) * sqrt(det H_min / |det H_saddle|) * exp(-Delta V / eps),
lambda_+ = the positive eigenvalue of the linearised drift J = -(Gam - Q) H_saddle at the saddle.
Here det H_min / |det H_saddle| = 2, and lambda_+ increases with q.

K1  Arrhenius: ln(mean escape time) is linear in 1/eps with slope = Delta V, for q = 0 and q != 0
    alike: circulation does NOT change the barrier.
K2  Circulation speeds escape through the prefactor: tau(q)/tau(0) = lambda_+(0)/lambda_+(q).
K3  Absolute rate agrees with the Eyring-Kramers formula (finite-noise tolerance).
"""
import numpy as np

rng = np.random.default_rng(20261003)
a, c, g1, g2 = 1.0, 2.0, 1.0, 0.7
dV = a**2 / 4
xmin = np.sqrt(a)


def lam_plus(q):
    J = -np.array([[g1, -q], [q, g2]]) @ np.diag([-a, c])   # -(Gam - Q) H_saddle; (Gam - Q) = [[g1, -q],[q, g2]]
    return max(np.linalg.eigvals(J).real)


def k_theory(q, eps):
    return lam_plus(q) / (2 * np.pi) * np.sqrt(2.0) * np.exp(-dV / eps)


def mean_escape_time(q, eps, M=2000, dt=0.004, max_t=40000.0):
    """Mean first-passage time from the left minimum to x >= +xmin/2 (deep in the right basin)."""
    A = np.array([[g1, -q], [q, g2]])                     # Gam - Q  (Q = q [[0,1],[-1,0]])
    sx, sy = np.sqrt(2 * eps * g1 * dt), np.sqrt(2 * eps * g2 * dt)
    x = np.full(M, -xmin); y = np.zeros(M)
    t_hit = np.full(M, np.nan)
    active = np.ones(M, bool)
    t = 0.0
    while active.any() and t < max_t:
        gx = x**3 - a * x; gy = c * y
        x_new = x - dt * (A[0, 0] * gx + A[0, 1] * gy) + sx * rng.normal(size=M)
        y_new = y - dt * (A[1, 0] * gx + A[1, 1] * gy) + sy * rng.normal(size=M)
        x = np.where(active, x_new, x); y = np.where(active, y_new, y)
        t += dt
        hit = active & (x >= xmin / 2)
        t_hit[hit] = t
        active &= ~hit
    assert not active.any(), f"some trajectories did not escape by t = {max_t}"
    return t_hit.mean(), t_hit.std() / np.sqrt(M)


barriers = [3.0, 4.0, 5.0]                                  # Delta V / eps
qs = [0.0, 2.0]
results = {}
for q in qs:
    for b in barriers:
        eps = dV / b
        tau, se = mean_escape_time(q, eps)
        results[(q, b)] = (tau, se)
        print(f"      q = {q}, Delta V/eps = {b}: mean escape time {tau:8.2f} +- {se:5.2f}   "
              f"Eyring-Kramers 1/k = {1/k_theory(q, eps):8.2f}")

# K1: Arrhenius slope = Delta V for each q
slopes = {}
for q in qs:
    inv_eps = np.array([b / dV for b in barriers])
    ln_tau = np.log([results[(q, b)][0] for b in barriers])
    slopes[q] = np.polyfit(inv_eps, ln_tau, 1)[0]
    assert abs(slopes[q] - dV) / dV < 0.12, f"K1 failed: slope {slopes[q]} vs Delta V {dV} (q={q})"
assert abs(slopes[2.0] - slopes[0.0]) / dV < 0.12, "K1 failed: circulation changed the barrier"
print(f"CHECK K1 Arrhenius slopes {slopes[0.0]:.3f} (q=0), {slopes[2.0]:.3f} (q=2) vs Delta V = {dV}: "
      "barrier unchanged by circulation: OK")

# K2: prefactor ratio
pred = lam_plus(0.0) / lam_plus(2.0)
for b in barriers:
    obs = results[(2.0, b)][0] / results[(0.0, b)][0]
    assert abs(obs - pred) / pred < 0.12, f"K2 failed at barrier {b}: {obs} vs {pred}"
print(f"CHECK K2 circulation speeds escape via the prefactor: tau(q=2)/tau(q=0) = "
      f"{', '.join(f'{results[(2.0,b)][0]/results[(0.0,b)][0]:.3f}' for b in barriers)} "
      f"vs lambda_+(0)/lambda_+(2) = {pred:.3f}: OK")

# K3: absolute rate at the highest barrier
for q in qs:
    b = barriers[-1]
    ratio = results[(q, b)][0] * k_theory(q, dV / b)
    assert abs(ratio - 1) < 0.25, f"K3 failed: tau*k = {ratio} (q={q})"
print(f"CHECK K3 absolute escape time vs Eyring-Kramers at Delta V/eps = {barriers[-1]}: "
      f"tau*k = {results[(0.0,barriers[-1])][0]*k_theory(0.0, dV/barriers[-1]):.3f} (q=0), "
      f"{results[(2.0,barriers[-1])][0]*k_theory(2.0, dV/barriers[-1]):.3f} (q=2): OK")
print("ALL CHECKS PASSED")
