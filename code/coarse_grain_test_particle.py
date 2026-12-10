"""Coarse-graining a DT test particle coupled to a harmonic environment (doc 20).

Run:  /usr/bin/python3 coarse_grain_test_particle.py > ../results/coarse_grain_test_particle.out.txt

Model (classical Caldeira-Leggett / Zwanzig), units m = c = 1:
    H = H_p(p) + kappa x^2/2 + sum_j [ p_j^2/2 + w_j^2/2 (x_j - c_j x / w_j^2)^2 ]
with an ohmic bath: w_j = (j + 1/2) dw, c_j^2 = (2 gamma / pi) w_j^2 dw  (memory kernel
K(t) = sum c_j^2/w_j^2 cos w_j t -> 2 gamma delta(t)). The bath starts in its canonical state
at temperature kT (given the particle's initial position). The full system is then evolved
DETERMINISTICALLY (velocity Verlet): no noise or friction is put in by hand.

CG1  Fluctuation-dissipation: the bath force on the particle has noise xi(t) with
     <xi(t) xi(0)> = kT K(t): the noise scale is the bath's temperature (Monte Carlo over
     bath initial states vs the exact kernel).
CG2  Non-relativistic particle, H_p = p^2/2: starting far from equilibrium it relaxes to the
     Boltzmann state at the BATH temperature: <p^2> -> kT, kappa <x^2> -> kT.
CG3  DT / special-relativistic particle, H_p = sqrt(1 + p^2) (the u4 = 0 limit of DT's
     5-force): it relaxes to the JUTTNER distribution ~ exp(-sqrt(1+p^2)/kT), not Maxwell,
     at the bath temperature; its speed |dx/dt| = |p|/sqrt(1+p^2) stays below c = 1.
CG4  Correspondence: Juttner -> Maxwell as kT/mc^2 -> 0.
N1   Negative control: a bath prepared at a DIFFERENT temperature drives the particle to
     that temperature (the particle's final state tracks the environment's intensive).
"""
import numpy as np
from scipy.integrate import quad

rng = np.random.default_rng(20261003)
N, wc, gamma, kappa = 200, 6.0, 1.0, 1.0
dw = wc / N
w = (np.arange(N) + 0.5) * dw
cj = np.sqrt(2 * gamma / np.pi * w**2 * dw)


def bath_init(M, x0, kT):
    xj = (cj / w**2)[None, :] * x0[:, None] + rng.normal(size=(M, N)) * np.sqrt(kT) / w[None, :]
    pj = rng.normal(size=(M, N)) * np.sqrt(kT)
    return xj, pj


# ---------------------------------------------------------------- CG1
M1, kT1, x0v = 40000, 0.7, 0.3
xj, pj = bath_init(M1, np.full(M1, x0v), kT1)
dx = xj - (cj / w**2) * x0v
xi0 = dx @ cj
for t in (0.0, 0.2, 0.5, 1.0):
    xit = (dx * np.cos(w * t)) @ cj + (pj / w * np.sin(w * t)) @ cj
    mc = np.mean(xit * xi0)
    exact = kT1 * np.sum(cj**2 / w**2 * np.cos(w * t))
    tol = 4 * np.std(xit * xi0) / np.sqrt(M1) + 1e-3
    assert abs(mc - exact) < tol, f"CG1 failed at t={t}: {mc} vs {exact}"
print("CHECK CG1 bath noise obeys fluctuation-dissipation <xi(t) xi(0)> = kT K(t): OK")


# ---------------------------------------------------------------- dynamics
def evolve(kinetic_grad, M, kT, x0, p0, T=40.0, dt=0.02, window=(30.0, 40.0)):
    x, p = np.full(M, x0), np.full(M, p0)
    xj, pj = bath_init(M, x, kT)

    def forces(x, xj):
        dev = xj - (cj / w**2)[None, :] * x[:, None]
        fx = -kappa * x + dev @ cj
        fj = -(w**2)[None, :] * dev
        return fx, fj

    fx, fj = forces(x, xj)
    acc = {"p2": [], "x2": [], "E": [], "vmax": 0.0}
    for step in range(int(T / dt)):
        p += 0.5 * dt * fx; pj += 0.5 * dt * fj
        v = kinetic_grad(p)
        x += dt * v; xj += dt * pj
        fx, fj = forces(x, xj)
        p += 0.5 * dt * fx; pj += 0.5 * dt * fj
        acc["vmax"] = max(acc["vmax"], np.abs(v).max())
        t = (step + 1) * dt
        if window[0] <= t <= window[1] and step % 10 == 0:
            acc["p2"].append(np.mean(p**2)); acc["x2"].append(np.mean(x**2))
            acc["E"].append(np.mean(np.sqrt(1 + p**2)))
    return {k: (np.mean(v) if isinstance(v, list) else v) for k, v in acc.items()}


def juttner_moments(kT):
    Z = quad(lambda q: np.exp(-np.sqrt(1 + q * q) / kT), -np.inf, np.inf)[0]
    p2 = quad(lambda q: q * q * np.exp(-np.sqrt(1 + q * q) / kT), -np.inf, np.inf)[0] / Z
    E = quad(lambda q: np.sqrt(1 + q * q) * np.exp(-np.sqrt(1 + q * q) / kT), -np.inf, np.inf)[0] / Z
    return p2, E


# ---------------------------------------------------------------- CG2
kT2 = 0.5
r = evolve(lambda p: p, M=3000, kT=kT2, x0=2.0, p0=0.0)
assert abs(r["p2"] - kT2) / kT2 < 0.05, f"CG2 failed: <p^2> = {r['p2']} vs kT = {kT2}"
assert abs(kappa * r["x2"] - kT2) / kT2 < 0.05, f"CG2 failed: kappa<x^2> = {kappa*r['x2']}"
print(f"CHECK CG2 non-relativistic particle -> Boltzmann at bath temperature: "
      f"<p^2> = {r['p2']:.3f}, kappa<x^2> = {kappa*r['x2']:.3f} (kT = {kT2}): OK")

# ---------------------------------------------------------------- CG3
kT3 = 0.5
rr = evolve(lambda p: p / np.sqrt(1 + p**2), M=3000, kT=kT3, x0=2.0, p0=3.0)
p2J, EJ = juttner_moments(kT3)
p2M = kT3                                     # Maxwell with m = 1
assert abs(rr["p2"] - p2J) / p2J < 0.06, f"CG3 failed: <p^2> = {rr['p2']} vs Juttner {p2J}"
assert abs(rr["E"] - EJ) / EJ < 0.02, f"CG3 failed: <E> = {rr['E']} vs Juttner {EJ}"
assert abs(p2J - p2M) / p2M > 0.2, "CG3 setup: Juttner and Maxwell not distinguishable here"
assert abs(rr["p2"] - p2M) / p2M > 0.15, "CG3 failed: relaxed to Maxwell, not Juttner"
assert rr["vmax"] < 1.0, "CG3 failed: speed exceeded c"
print(f"CHECK CG3 relativistic (DT u4=0) particle -> Juttner, not Maxwell: <p^2> = {rr['p2']:.3f} "
      f"(Juttner {p2J:.3f}, Maxwell {p2M:.3f}); <E> = {rr['E']:.4f} (Juttner {EJ:.4f}); "
      f"max speed {rr['vmax']:.4f} < c: OK")
assert abs(kappa * rr["x2"] - kT3) / kT3 < 0.06, "CG3 failed: position not Boltzmann"

# ---------------------------------------------------------------- CG4
for kT4 in (0.01, 0.003):
    p2J4, _ = juttner_moments(kT4)
    assert abs(p2J4 - kT4) / kT4 < 0.03, f"CG4 failed at kT={kT4}"
print("CHECK CG4 correspondence: Juttner <p^2> -> Maxwell kT as kT/mc^2 -> 0: OK")

# ---------------------------------------------------------------- N1
kTb = 1.2
rb = evolve(lambda p: p, M=3000, kT=kTb, x0=0.0, p0=0.0)
assert abs(rb["p2"] - kTb) / kTb < 0.05, "N1 failed"
assert abs(rb["p2"] - kT2) / kT2 > 0.5, "N1 failed: did not track environment"
print(f"CHECK N1 particle tracks the environment's temperature (bath kT = {kTb}: <p^2> = {rb['p2']:.3f}): OK")

print("ALL CHECKS PASSED")
