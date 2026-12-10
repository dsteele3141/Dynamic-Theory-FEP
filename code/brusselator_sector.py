"""A spontaneous dissipative structure in the Q != 0 sector: the reversible Brusselator (doc 44).

Run:  /usr/bin/python3 brusselator_sector.py > ../results/brusselator_sector.out.txt

Reactions (chemostats A, B, D, E fixed; mass action; all reversible):
  (1) A <-> X      (2) 2X + Y <-> 3X      (3) B + X <-> Y + D      (4) X <-> E
Driving: both emergent cycles (A -> E and B -> D) carry chemical affinity alpha (alpha = 0 is
thermodynamic equilibrium). Macroscopic entropy production (de Donder):
  sigma = sum_r (w_r+ - w_r-) ln(w_r+ / w_r-) >= 0.
Fluctuations: linear-noise approximation, drift J, diffusion D = (1/2) sum_r nu_r nu_r^T (w_r+ + w_r-),
stationary covariance Sigma (J Sigma + Sigma J^T + 2D = 0), decomposition -J = (D - Q) Sigma^-1,
so the circulation is Q = D + J Sigma (antisymmetric).

R1  Equilibrium (alpha = 0), several b: sigma = 0, Q = 0, eigenvalues of J REAL (no oscillation
    possible): the Classical Thermodynamics branch.
R2  Linear response: sigma / alpha^2 -> constant as alpha -> 0 (Onsager regime).
R3  Oscillation needs circulation: complex eigenvalues (damped oscillation) appear only with
    Q != 0; at moderate driving the fixed point is a stable NESS that already circulates.
R4  Hopf bifurcation at a critical affinity alpha_c: below it trajectories settle to the fixed
    point; above it a sustained limit cycle (a spontaneous clock) with positive mean entropy
    production. Nothing is designed and nothing infers.
R5  Correspondence: as alpha -> 0, |Q| and sigma -> 0 continuously (Q -> 0 recovers branch 1).
"""
import numpy as np
from scipy.optimize import fsolve, brentq
from scipy.linalg import solve_continuous_lyapunov
from scipy.integrate import solve_ivp

a, k1m, k2m = 1.0, 0.1, 0.1
nu = np.array([[1, 0], [1, -1], [-1, 1], [-1, 0]], float)     # (dx, dy) per forward reaction


def reverse_rates(b, al):
    return a / k1m * np.exp(-al), b / k2m * np.exp(-al)        # k4m, k3m: both cycle affinities = al


def fluxes(z, b, al):
    x, y = z
    k4m, k3m = reverse_rates(b, al)
    return np.array([a, x * x * y, b * x, x]), np.array([k1m * x, k2m * x**3, k3m * y, k4m])


def field(z, b, al):
    wp, wm = fluxes(z, b, al)
    return nu.T @ (wp - wm)


def sigma(z, b, al):
    wp, wm = fluxes(z, b, al)
    return float(np.sum((wp - wm) * np.log(wp / wm)))


def fixed_point(b, al, steps=60):
    z = np.array([a / k1m, 1.0])
    z = fsolve(field, z, args=(b, 0.0), xtol=1e-12)
    for s in np.linspace(0, al, steps)[1:]:                  # continuation in the affinity
        z = fsolve(field, z, args=(b, s), xtol=1e-12)
    assert np.max(np.abs(field(z, b, al))) < 1e-9 and np.all(z > 0)
    return z


def jacobian(z, b, al, h=1e-7):
    J = np.zeros((2, 2))
    for k in range(2):
        e = np.zeros(2); e[k] = h
        J[:, k] = (field(z + e, b, al) - field(z - e, b, al)) / (2 * h)
    return J


def circulation(z, b, al):
    J = jacobian(z, b, al)
    wp, wm = fluxes(z, b, al)
    D = 0.5 * sum(np.outer(nu[r], nu[r]) * (wp[r] + wm[r]) for r in range(4))
    Sig = solve_continuous_lyapunov(J, -2 * D)
    Q = D + J @ Sig
    assert np.allclose(Q, -Q.T, atol=1e-8 * np.abs(D).max()), "Q not antisymmetric"
    return Q, D, J


b = 3.0

# R1
for bb in (1.5, 3.0, 6.0):
    z = fixed_point(bb, 0.0)
    Q, D, J = circulation(z, bb, 0.0)
    ev = np.linalg.eigvals(J)
    assert abs(sigma(z, bb, 0.0)) < 1e-12 and np.abs(Q).max() < 1e-8 * np.abs(D).max(), "R1 failed"
    assert np.all(np.abs(ev.imag) < 1e-9) and np.all(ev.real < 0), "R1 failed: eigenvalues"
print("CHECK R1 equilibrium (alpha = 0; b = 1.5, 3, 6): sigma = 0, Q = 0, eigenvalues real and negative "
      "(no oscillation possible): OK")

# R2
ratios = []
for al in (0.04, 0.02, 0.01):
    ratios.append(sigma(fixed_point(b, al), b, al) / al**2)
assert abs(ratios[-1] / ratios[-2] - 1) < 0.02 and abs(ratios[-2] / ratios[-3] - 1) < 0.05, f"R2 failed {ratios}"
print("CHECK R2 linear response: sigma/alpha^2 = " + ", ".join(f"{r:.3f}" for r in ratios) +
      " at alpha = 0.04, 0.02, 0.01 (-> constant: Onsager regime): OK")

# R3
qn, osc = [], []
for al in (0.0, 1.0, 2.0, 3.0, 4.0):
    z = fixed_point(b, al)
    Q, D, J = circulation(z, b, al)
    ev = np.linalg.eigvals(J)
    qn.append(abs(Q[0, 1])); osc.append(np.abs(ev.imag).max() > 1e-9)
    if osc[-1]:
        assert qn[-1] > 1e-3, "R3 failed: complex eigenvalues without circulation"
assert not osc[0] and osc[-1] and max(ev.real) < 0, "R3 failed"
z4 = fixed_point(b, 4.0); ev4 = np.linalg.eigvals(jacobian(z4, b, 4.0))
print(f"CHECK R3 oscillation needs circulation: |Q_xy| = " + ", ".join(f"{q:.3f}" for q in qn) +
      f" at alpha = 0..4; complex eigenvalues only with Q != 0; alpha = 4: stable NESS with damped "
      f"oscillation (eig {ev4[0].real:.3f} +- {abs(ev4[0].imag):.3f}i): OK")

# R4
maxre = lambda al: max(np.linalg.eigvals(jacobian(fixed_point(b, al), b, al)).real)
al_c = brentq(maxre, 4.0, 6.0, xtol=1e-6)


def late_amplitude(al, T=400.0):
    z0 = fixed_point(b, al) * np.array([1.05, 0.95])
    sol = solve_ivp(lambda t, z: field(z, b, al), (0, T), z0, method="LSODA", rtol=1e-9, atol=1e-11,
                    dense_output=True)
    ts = np.linspace(0.75 * T, T, 4000)
    zs = sol.sol(ts)
    sig_mean = np.mean([sigma(zs[:, k], b, al) for k in range(len(ts))])
    xs = zs[0]
    up = np.where((xs[:-1] < xs.mean()) & (xs[1:] >= xs.mean()))[0]
    period = np.mean(np.diff(ts[up])) if len(up) > 2 else np.nan
    return xs.max() - xs.min(), sig_mean, period


amp_lo, sig_lo, _ = late_amplitude(0.8 * al_c)
amp_hi, sig_hi, per_hi = late_amplitude(1.5 * al_c)
assert amp_lo < 1e-3 and amp_hi > 0.1 and sig_hi > 0 and np.isfinite(per_hi), f"R4 failed {amp_lo}, {amp_hi}"
print(f"CHECK R4 Hopf at critical affinity alpha_c = {al_c:.3f}: at 0.8 alpha_c perturbations die "
      f"(late amplitude {amp_lo:.0e}); at 1.5 alpha_c a sustained limit cycle (amplitude {amp_hi:.2f}, "
      f"period {per_hi:.2f}, mean entropy production {sig_hi:.2f} > 0): a spontaneous clock: OK")

# R5
als = (1e-3, 1e-2, 1e-1)
qs = [abs(circulation(fixed_point(b, al), b, al)[0][0, 1]) for al in als]
ss = [sigma(fixed_point(b, al), b, al) for al in als]
assert qs[0] < qs[1] < qs[2] and ss[0] < ss[1] < ss[2] and qs[0] < 1e-2 * qs[2], "R5 failed"
print("CHECK R5 correspondence: as alpha -> 0, |Q_xy| = " + ", ".join(f"{q:.1e}" for q in qs) +
      " and sigma = " + ", ".join(f"{s:.1e}" for s in ss) + " -> 0 (Q -> 0 recovers branch 1): OK")
print("ALL CHECKS PASSED")
