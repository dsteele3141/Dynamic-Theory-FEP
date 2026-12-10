"""Assertion-driven checks for 04_docs/19_coarse_graining_and_nonlinear_stability.md §2.3.

Run:  /usr/bin/python3 gyrator_circulation.py > ../results/gyrator_circulation.out.txt

Two-environment ('Brownian gyrator') model: 2-D harmonic subsystem with coupled
coordinates, B = k [[1, u], [u, 1]], each coordinate in contact with its own environment at
temperature T1, T2 (noise strength = temperature; unit friction), dx = -B x dt + sqrt(2 Gam) dW,
Gam = diag(T1, T2).  Circulation Q from B = (Gam - Q) Pi.

G1  Q is antisymmetric, and Q = 0 iff T1 = T2 (equal intensives -> no circulation).
G2  Q12 is exactly proportional to (T1 - T2) at fixed (k, u): circulation is linear in the
    difference of the environments' intensive variable.
G3  Entropy production = c(k, u) (T1 - T2)^2 / (T1 T2): quadratic in the difference, zero iff
    equal.
G4  Closed forms found: Q12 = (u/2)(T1 - T2) and c = k u^2 / 2 (checked over random k, u).
"""
import numpy as np
from scipy.linalg import solve_continuous_lyapunov

rng = np.random.default_rng(20261003)


def gyrator(k, u, T1, T2):
    B = k * np.array([[1.0, u], [u, 1.0]])
    Gam = np.diag([T1, T2])
    Sig = solve_continuous_lyapunov(B, 2 * Gam)
    Q = Gam - B @ Sig                        # (Gam - Q) = B Sigma, since Pi = Sigma^-1
    ep = np.trace(np.linalg.solve(Gam, B @ Sig @ B.T)) - np.trace(B)
    return Q, ep


for trial in range(30):
    k, u = rng.uniform(0.3, 3.0), rng.uniform(-0.9, 0.9)
    Teq = rng.uniform(0.5, 3.0)
    Q0, ep0 = gyrator(k, u, Teq, Teq)
    assert np.allclose(Q0, 0, atol=1e-12) and abs(ep0) < 1e-12, "G1 failed: circulation at equal T"
    ratios, cs = [], []
    for _ in range(5):
        T1, T2 = rng.uniform(0.5, 3.0, 2)
        if abs(T1 - T2) < 0.05:
            continue
        Q, ep = gyrator(k, u, T1, T2)
        assert np.allclose(Q, -Q.T, atol=1e-12), "G1 failed: Q not antisymmetric"
        ratios.append(Q[0, 1] / (T1 - T2))
        cs.append(ep * T1 * T2 / (T1 - T2) ** 2)
    assert np.ptp(ratios) < 1e-9, "G2 failed: Q12 not linear in (T1 - T2)"
    assert np.ptp(cs) < 1e-9, "G3 failed: entropy production not c (dT)^2/(T1 T2)"
    assert abs(ratios[0] - u / 2) < 1e-9, f"G4 failed: Q12/(dT) = {ratios[0]} vs u/2 = {u/2}"
    assert abs(cs[0] - k * u**2 / 2) < 1e-9, f"G4 failed: c = {cs[0]} vs k u^2/2 = {k*u**2/2}"
print("CHECK G1 Q antisymmetric; Q = 0 and entropy production = 0 iff T1 = T2: OK")
print("CHECK G2 circulation exactly linear in the temperature difference: OK")
print("CHECK G3 entropy production = c (T1-T2)^2/(T1 T2): OK")
print("CHECK G4 closed forms Q12 = (u/2)(T1-T2), c = k u^2/2 (30 random (k, u)): OK")
print("ALL CHECKS PASSED")
