"""Thermodynamic length: constant-speed geodesics minimise dissipation (doc 25; roadmap P4).

Run:  /usr/bin/python3 thermodynamic_length.py > ../results/thermodynamic_length.out.txt

Overdamped particle in a harmonic trap of stiffness k(t), friction gamma, temperature kT:
    dx = -(k/gamma) x dt + sqrt(2 kT/gamma) dW,    H = k x^2 / 2.
The variance v = <x^2> obeys dv/dt = -2 k v/gamma + 2 kT/gamma EXACTLY (Gaussian), so the
mean work W = int (v/2) dk and the excess work W_ex = W - Delta F, Delta F = (kT/2) ln(k1/k0),
are computed without sampling noise. Protocols take k from k0 to k1 in time tau.

Sivak & Crooks (2012): for slow driving, W_ex ~ int zeta(k) kdot^2 dt with friction metric
    zeta(k) = kT * (Fisher information of N(0, kT/k) w.r.t. k) * (relaxation time)
            = kT * 1/(2k^2) * gamma/(2k) = kT gamma / (4 k^3).
Thermodynamic length L = int sqrt(zeta) dk; Cauchy-Schwarz: tau * int zeta kdot^2 dt >= L^2,
with equality for the CONSTANT-SPEED geodesic  k(t) = 1/(a + b t)^2.

TL1  Friction metric = kT x Fisher information x relaxation time (identity).
TL2  Cauchy-Schwarz: tau * int zeta kdot^2 dt >= L^2 for every protocol, equality only for the
     constant-speed geodesic.
TL3  Linear response: exact W_ex -> int zeta kdot^2 dt as tau grows (each protocol).
TL4  The geodesic dissipates least: exact W_ex(geodesic) < W_ex(linear k), W_ex(exponential k),
     at every slow tau tested; tau * W_ex(geodesic) -> L^2.
N1   Negative control: a fast protocol (tau short) violates the linear-response estimate
     substantially: the minimum-dissipation result is a SLOW-DRIVING result.
"""
import numpy as np
from scipy.integrate import solve_ivp, quad

kT, gamma, k0, k1 = 1.0, 1.0, 1.0, 4.0
zeta = lambda k: kT * gamma / (4 * k**3)
L = quad(lambda k: np.sqrt(zeta(k)), k0, k1)[0]
dF = 0.5 * kT * np.log(k1 / k0)

# protocols: k(s), s = t/tau in [0, 1]; return k(s), dk/ds
a = k0**-0.5
b = k1**-0.5 - a
protocols = {
    "geodesic (constant speed)": (lambda s: 1 / (a + b * s)**2, lambda s: -2 * b / (a + b * s)**3),
    "linear k": (lambda s: k0 + (k1 - k0) * s, lambda s: (k1 - k0) + 0 * s),
    "exponential k": (lambda s: k0 * (k1 / k0)**s, lambda s: k0 * (k1 / k0)**s * np.log(k1 / k0)),
}


def exact_Wex(kf, dkf, tau):
    def rhs(t, y):
        s = t / tau
        k = kf(s)
        v, W = y
        return [-2 * k * v / gamma + 2 * kT / gamma, 0.5 * v * dkf(s) / tau]
    sol = solve_ivp(rhs, (0, tau), [kT / k0, 0.0], rtol=1e-11, atol=1e-13, method="DOP853")
    return sol.y[1, -1] - dF


def lr_estimate(dkf, kf, tau):
    # int_0^tau zeta(k) kdot^2 dt = (1/tau) int_0^1 zeta(k(s)) (dk/ds)^2 ds
    return quad(lambda s: zeta(kf(s)) * dkf(s)**2, 0, 1)[0] / tau


# TL1
k_ = 2.3
fisher = 1 / (2 * k_**2)                 # Fisher info of N(0, kT/k) w.r.t. k
relax = gamma / (2 * k_)                  # variance relaxation time
assert abs(zeta(k_) - kT * fisher * relax) < 1e-15, "TL1 failed"
print("CHECK TL1 friction metric = kT x Fisher information x relaxation time: OK")

# TL2
cs = {name: quad(lambda s, f=f, df=df: zeta(f(s)) * df(s)**2, 0, 1)[0] for name, (f, df) in protocols.items()}
assert abs(cs["geodesic (constant speed)"] - L**2) < 1e-10, "TL2 failed: geodesic not equality"
for name, val in cs.items():
    if not name.startswith("geodesic"):
        assert val > L**2 * (1 + 1e-3), f"TL2 failed: {name} not above bound"
print(f"CHECK TL2 tau*int zeta kdot^2 = {', '.join(f'{n}: {v:.5f}' for n, v in cs.items())}; "
      f"L^2 = {L**2:.5f} (equality only for the geodesic): OK")

# TL3, TL4
taus = [5.0, 20.0, 80.0, 320.0]
table = {name: [] for name in protocols}
for tau in taus:
    for name, (f, df) in protocols.items():
        table[name].append((exact_Wex(f, df, tau), lr_estimate(df, f, tau)))
for name in protocols:
    ratios = [ex / lr for ex, lr in table[name]]
    assert abs(ratios[-1] - 1) < 0.01 and abs(ratios[-1] - 1) < abs(ratios[0] - 1), \
        f"TL3 failed for {name}: exact/linear-response ratios {ratios}"
print("CHECK TL3 exact excess work -> linear-response estimate as tau grows (all protocols): OK")
for i, tau in enumerate(taus[1:], start=1):
    g = table["geodesic (constant speed)"][i][0]
    for name in protocols:
        if not name.startswith("geodesic"):
            assert g < table[name][i][0], f"TL4 failed at tau={tau}: geodesic not minimal vs {name}"
tauW = [taus[i] * table["geodesic (constant speed)"][i][0] for i in range(len(taus))]
assert abs(tauW[-1] / L**2 - 1) < 0.01, "TL4 failed: tau*W_ex(geodesic) does not approach L^2"
for name in protocols:
    print(f"      {name:28s} tau*W_ex = " + ", ".join(f"{taus[i]*table[name][i][0]:.5f}" for i in range(len(taus)))
          + f"   (tau = {', '.join(str(int(t)) for t in taus)})")
print(f"CHECK TL4 geodesic dissipates least at every slow tau; tau*W_ex(geodesic) -> L^2 = {L**2:.5f}: OK")

# N1
ex_fast, lr_fast = exact_Wex(*protocols["geodesic (constant speed)"], 0.2), lr_estimate(
    protocols["geodesic (constant speed)"][1], protocols["geodesic (constant speed)"][0], 0.2)
assert abs(ex_fast / lr_fast - 1) > 0.3, "N1 failed"
print(f"CHECK N1 fast driving (tau = 0.2): exact/linear-response = {ex_fast/lr_fast:.3f}: slow-driving result only: OK")
print("ALL CHECKS PASSED")
