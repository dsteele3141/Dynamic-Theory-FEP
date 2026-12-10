"""Self-maintenance of the active wall as reflexive homeostasis (doc 41 section 6).

Run:  /usr/bin/python3 wall_self_maintenance.py > ../results/wall_self_maintenance.out.txt

Minimal model (dimensionless):
  s  structural wall (lipid bilayer): ds/dt = a(1 - s) - b s           passive, equilibrium self-assembly
  g  gradient across the wall:        dg/dt = P E w s - (l0 + l1 (1 - s)) g   pumps need energy E; leak via holes
  w  functional wall (pumps/channels):dw/dt = r h(g) (1 - w) s - d w,  h(g) = g^2 / (K^2 + g^2)
     (repair needs the maintained gradient AND the scaffold: the wall is an object of its own homeostasis)

T1  Bistability: above a threshold energy flux E_c there are two stable states, dead (w = g = 0)
    and alive (w*, g* > 0); below E_c only death. Persistence = a nontrivial stable fixed point.
T2  Origin: the dead state is absorbing (energy alone never starts it); with no scaffold (s = 0)
    every seed dies; with the passive equilibrium scaffold s* a seed above a threshold reaches
    the alive state. A branch-1 (equilibrium) structure nucleates the branch-2 (active) one.
T3  Death: cutting the energy supply collapses gradient and functional wall (Donnan-type
    equilibrium, zero maintenance power) while the structural wall persists; restoring energy
    afterwards does NOT revive it (hysteresis: the dead state is absorbing).
"""
import numpy as np
from scipy.integrate import solve_ivp
from scipy.optimize import brentq

a, b = 1.0, 0.1
P, l0, l1 = 1.0, 0.2, 2.0
r, K, d = 2.0, 0.5, 0.3
s_eq = a / (a + b)
h = lambda g: g**2 / (K**2 + g**2)
leak = lambda s: l0 + l1 * (1 - s)


def rhs(t, y, E, s_fixed=None):
    s, g, w = y
    ds = 0.0 if s_fixed is not None else a * (1 - s) - b * s
    return [ds, P * E * w * s - leak(s) * g, r * h(g) * (1 - w) * s - d * w]


def run(y0, E, T=300.0, s_fixed=None):
    return solve_ivp(rhs, (0, T), y0, args=(E, s_fixed), rtol=1e-9, atol=1e-12).y[:, -1]


def nontrivial_w(E, s=s_eq):
    """Nontrivial fixed points in w (g slaved: g = P E w s / leak(s))."""
    f = lambda w: r * h(P * E * w * s / leak(s)) * (1 - w) * s - d * w
    ws = np.linspace(1e-6, 1 - 1e-9, 4000)
    v = f(ws)
    return [brentq(f, ws[i], ws[i + 1]) for i in range(len(ws) - 1) if v[i] * v[i + 1] < 0]


def stable(E, w):
    s = s_eq; g = P * E * w * s / leak(s)
    J = np.array([[-leak(s), P * E * s],
                  [r * (2 * g * K**2 / (K**2 + g**2) ** 2) * (1 - w) * s, -r * h(g) * s - d]])
    return np.all(np.linalg.eigvals(J).real < 0)


# T1
Es = np.linspace(0.05, 3.0, 600)
n_roots = [len(nontrivial_w(E)) for E in Es]
i_c = next(i for i, n in enumerate(n_roots) if n >= 2)
E_c = Es[i_c]
E_lo, E_hi = 0.7 * E_c, 1.5 * E_c
roots_lo, roots_hi = nontrivial_w(E_lo), nontrivial_w(E_hi)
assert len(roots_lo) == 0 and len(roots_hi) == 2, f"T1 failed: {roots_lo}, {roots_hi}"
w_sad, w_alive = sorted(roots_hi)
assert stable(E_hi, w_alive) and not stable(E_hi, w_sad), "T1 failed: stability"
y_alive = run([s_eq, 1.0, 0.9], E_hi)
y_below = run([s_eq, 1.0, 0.9], E_lo)
assert y_alive[2] > 0.5 and y_below[2] < 1e-6, f"T1 failed: dynamics {y_alive}, {y_below}"
print(f"CHECK T1 bistability: threshold energy flux E_c = {E_c:.3f}; at 1.5 E_c dead (w = 0) and alive "
      f"(w* = {w_alive:.3f}) both stable, saddle at w = {w_sad:.3f}; at 0.7 E_c only death "
      f"(start w = 0.9 -> {y_below[2]:.0e}): OK")

# T2
y_dead = run([s_eq, 0.0, 0.0], E_hi)
assert y_dead[1] == 0 and y_dead[2] == 0, "T2 failed: dead state not absorbing"
seeds = (0.05, 0.2, 0.5)
no_scaffold = [run([0.0, 0.0, w0], E_hi, s_fixed=0.0)[2] for w0 in seeds]
with_scaffold = [run([s_eq, 0.0, w0], E_hi, s_fixed=s_eq)[2] for w0 in seeds]
assert all(x < 1e-6 for x in no_scaffold), f"T2 failed: no scaffold {no_scaffold}"
assert with_scaffold[0] < 1e-6 and with_scaffold[-1] > 0.5, f"T2 failed: scaffold {with_scaffold}"
print(f"CHECK T2 origin: dead state absorbing (energy alone: w stays {y_dead[2]:.0f}); no scaffold: seeds "
      f"{seeds} all die; passive equilibrium scaffold s* = {s_eq:.3f}: seeds -> " +
      ", ".join(f"{x:.2f}" for x in with_scaffold) + " (a seed beyond the separatrix in (g, w) comes alive; starting from g = 0, w = 0.2 is not enough): OK")

# T3
power = lambda y, E: P * E * y[2] * y[0]                       # pumping power drawn
y_live = run([s_eq, 1.0, 0.9], E_hi)
y_cut = run(list(y_live), 0.0)
y_back = run(list(y_cut), E_hi)
assert power(y_live, E_hi) > 0.1 and y_cut[1] < 1e-6 and y_cut[2] < 1e-6, f"T3 failed: cut {y_cut}"
assert abs(y_cut[0] - s_eq) < 1e-6, "T3 failed: structure should persist"
assert y_back[2] < 1e-6, f"T3 failed: revived {y_back}"
print(f"CHECK T3 death: alive (power drawn {power(y_live, E_hi):.3f}, gradient {y_live[1]:.3f}) -> energy cut: "
      f"gradient {y_cut[1]:.0e}, functional wall {y_cut[2]:.0e} (Donnan-type), structural wall {y_cut[0]:.3f} "
      f"persists; energy restored: w = {y_back[2]:.0e} (no revival; hysteresis): OK")
print("ALL CHECKS PASSED")
