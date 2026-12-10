"""Linear response at zero drive: Einstein, Green-Kubo, Onsager-Casimir, fluctuation-dissipation (SM tag T5).

Run:  /usr/bin/python3 onsager_fdt.py > ../results/onsager_fdt.out.txt

Builds on Q5 (inference_sector_correspondence C3: Onsager matrix Gam - Q symmetric iff Q = 0;
prigogine_min_ep: minimum entropy production) and B1 (fluctuation-dissipation from a deterministic
bath). Units kT = 1, m = 1 unless stated.
O1  Einstein relation (symbolic): the Smoluchowski equation with mobility mu and diffusion D has the
    Boltzmann density e^{-U/kT} as its zero-current state for EVERY potential U iff D = mu kT.
    CONTROL D = 2 mu kT: the zero-current state is e^{-U/2kT} (reads a wrong temperature).
O2  Green-Kubo: underdamped Langevin m dv = -(G + B) v dt + sqrt(2 kT G) dW (G symmetric positive
    friction, B antisymmetric: a magnetic field).  int_0^oo <v(t) v(0)^T> dt = kT (G + B)^{-1}
    = kT mu, checked by quadrature against the matrix-exponential form, 3-D, 10 random cases.
O3  Onsager-Casimir: mu(B) = mu(-B)^T exactly; mu is NOT symmetric when B != 0; yet the stationary
    velocity covariance is kT/m for any B (Maxwell) and the field does no work, <v.Bv> = 0:
    an antisymmetric part from a field odd under time reversal is not a drive.
O4  Fluctuation-dissipation (overdamped, U = x^T K x / 2, mobility mu = (G + B)^{-1}, noise 2 kT
    sym(mu)): the response to a force pulse equals -(1/kT) d/dt of the equilibrium correlation,
    R(t) = -(1/kT) dC/dt, for all t, 10 random 3-D cases with and without B.
O5  CONTROL (drive): a non-conservative rotational force eps J x (2-D, isotropic) leaves the
    stationary density Boltzmann, yet the FDT fails, by an amount linear in eps, and the force
    does work at rate 2 gamma eps^2 / k > 0 = kT x entropy production. The FDT detects the drive
    where the density does not; the magnetic case (O3, O4) has the same circulating current and
    no violation.
"""
import numpy as np
import sympy as sp
from scipy.linalg import expm, solve_continuous_lyapunov
from scipy.integrate import quad

rng = np.random.default_rng(20261211)

# ------------------------------------------------------------------ O1 Einstein relation
x = sp.symbols('x', real=True)
mu, D, kT = sp.symbols('mu D kT', positive=True)
U = sp.Function('U')(x)
p = sp.exp(-U / kT)
J = -mu * sp.diff(U, x) * p - D * sp.diff(p, x)            # Smoluchowski current
assert sp.simplify(J.subs(D, mu * kT)) == 0, "O1 failed: Boltzmann not zero-current at D = mu kT"
assert sp.simplify(J.subs(D, 2 * mu * kT)) != 0, "O1 control failed"
p2 = sp.exp(-U / (2 * kT))
J2 = -mu * sp.diff(U, x) * p2 - 2 * mu * kT * sp.diff(p2, x)
assert sp.simplify(J2) == 0, "O1 control failed: zero-current state at D = 2 mu kT"
print("CHECK O1 Einstein relation: e^{-U/kT} is the zero-current state for every U iff D = mu kT "
      "(symbolic); CONTROL D = 2 mu kT gives e^{-U/2kT}, a wrong temperature: OK")


def rand_spd(n):
    M = rng.normal(size=(n, n)); return M @ M.T + n * np.eye(n) * 0.5


def rand_anti(n, s=1.0):
    M = rng.normal(size=(n, n)) * s; return M - M.T


# ------------------------------------------------------------------ O2 / O3 Green-Kubo, Casimir
worst_gk = 0.0
for trial in range(10):
    G = rand_spd(3); B = rand_anti(3)
    A = G + B                                                # m = 1
    # stationary velocity covariance: A S + S A^T = 2 G
    S = solve_continuous_lyapunov(A, 2 * G)
    assert np.allclose(S, np.eye(3), atol=1e-10), "O3 failed: velocity covariance != kT/m for B != 0"
    C = lambda t: expm(-A * t) @ S                           # <v(t) v(0)^T>
    integ = np.array([[quad(lambda t: C(t)[i, j], 0, 60, limit=200)[0] for j in range(3)] for i in range(3)])
    mob = np.linalg.inv(A)
    worst_gk = max(worst_gk, np.abs(integ - mob).max())
    assert np.allclose(integ, mob, atol=1e-6), "O2 failed: Green-Kubo integral != kT mu"
    mob_minus = np.linalg.inv(G - B)
    assert np.allclose(mob, mob_minus.T, atol=1e-12), "O3 failed: mu(B) != mu(-B)^T"
    assert np.abs(mob - mob.T).max() > 1e-3, "O3 failed: mu symmetric despite B != 0"
    # power of the magnetic force: <v . B v> = tr(B S) = 0
    assert abs(np.trace(B @ S)) < 1e-12, "O3 failed: magnetic force does work"
print(f"CHECK O2 Green-Kubo: int <v(t)v(0)> dt = kT (G + B)^{{-1}} = kT mu (3-D, 10 cases, max error {worst_gk:.1e}): OK")
print("CHECK O3 Onsager-Casimir: mu(B) = mu(-B)^T exactly, mu not symmetric for B != 0; velocity covariance "
      "kT/m for any B and <v.Bv> = 0: an odd-field antisymmetric part does no work and is not a drive: OK")

# ------------------------------------------------------------------ O4 FDT (equilibrium, with and without B)
ts = np.linspace(0.0, 4.0, 41)
worst_fdt = 0.0
for trial in range(10):
    K = rand_spd(3); G = rand_spd(3); B = rand_anti(3) if trial % 2 else np.zeros((3, 3))
    mob = np.linalg.inv(G + B)
    A = mob @ K                                              # drift -mu K x
    Dn = 0.5 * (mob + mob.T)                                 # noise covariance 2 kT sym(mu)
    Sig = solve_continuous_lyapunov(A, 2 * Dn)
    assert np.allclose(Sig, np.linalg.inv(K), atol=1e-9), "O4 failed: stationary density not Boltzmann"
    for t in ts:
        R = expm(-A * t) @ mob                               # response of <x(t)> to a force pulse at 0
        dC = -A @ expm(-A * t) @ Sig                         # d/dt C(t), C(t) = e^{-At} Sig
        worst_fdt = max(worst_fdt, np.abs(R + dC).max())
assert worst_fdt < 1e-10, f"O4 failed: FDT residual {worst_fdt}"
print(f"CHECK O4 fluctuation-dissipation: R(t) = -(1/kT) dC/dt for all t, 10 random 3-D cases "
      f"(5 with a magnetic field), max residual {worst_fdt:.1e}: OK")

# ------------------------------------------------------------------ O5 control: rotational drive
gam, k = 1.3, 0.8
Jrot = np.array([[0.0, -1.0], [1.0, 0.0]])
viol = []
for eps in (0.0, 0.05, 0.1, 0.2, 0.4):
    A = gam * k * np.eye(2) - gam * eps * Jrot               # drift -gam (k x - eps J x)
    Sig = solve_continuous_lyapunov(A, 2 * gam * np.eye(2))
    assert np.allclose(Sig, np.eye(2) / k, atol=1e-12), "O5 failed: density not Boltzmann"
    v = 0.0
    for t in ts:
        R = expm(-A * t) * gam
        dC = -A @ expm(-A * t) @ Sig
        v = max(v, np.abs(R + dC).max())
    viol.append(v)
    power = gam * eps ** 2 * np.trace(Jrot.T @ Jrot) / k     # <f.(mobility f)> with f = eps J x
    power_direct = np.trace((eps * Jrot).T @ (-A) @ Sig)    # <f . xdot> (Stratonovich; tr(J) = 0)
    assert abs(power - power_direct) < 1e-12, "O5 failed: power"
    if eps == 0.0:
        assert v < 1e-12 and power == 0.0, "O5 failed at eps = 0"
    else:
        assert power > 0, "O5 failed: drive does no work"
viol = np.array(viol)
slope = np.polyfit(np.log([0.05, 0.1, 0.2, 0.4]), np.log(viol[1:]), 1)[0]
assert abs(slope - 1) < 0.05, f"O5 failed: violation not linear in eps (slope {slope})"
print(f"CHECK O5 CONTROL: a rotational force eps J x keeps the density Boltzmann but breaks the FDT, "
      f"violation ~ eps^{slope:.2f} (0 at eps = 0), and does work 2 gamma eps^2/k > 0: the FDT "
      f"detects the drive; the magnetic field (O3-O4) does not violate it: OK")
print("ALL CHECKS PASSED")
