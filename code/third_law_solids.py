"""The third law in solids: Einstein and Debye heat capacities, unattainability of T = 0 (SM tag T7).

Run:  /usr/bin/python3 third_law_solids.py > ../results/third_law_solids.out.txt

Builds on T1 (classical_thermodynamics_recovery.sage, part E: S finite at T = 0 forces every heat
capacity to vanish there; Debye C = a T^3 used as a given form; CONTROL a constant heat capacity
violates the third law). Here the vanishing is computed for real solid models.
S1  Einstein solid (symbolic, from the partition function of 3N quantum oscillators): C_V/3Nk =
    x^2 e^x/(e^x - 1)^2, x = Theta_E/T; high T: 1 - x^2/12 + O(x^4) (Dulong-Petit); low T:
    C_V ~ 3Nk x^2 e^{-x} -> 0; entropy S/3Nk = x/(e^x - 1) - ln(1 - e^{-x}), with dS/dT = C_V/T
    (symbolic), S -> 0 as T -> 0. The classical limit (hbar -> 0 at fixed T, x -> 0) gives 3Nk at all
    T, which is the constant-capacity CONTROL of T1: the third law needs the quantum spectrum.
S2  Debye solid: C_V/3Nk = 3 (T/Theta_D)^3 int_0^{Theta_D/T} x^4 e^x/(e^x - 1)^2 dx; int_0^oo = 4 pi^4/15
    (= 4! zeta(4), checked to 1e-30), so C_V -> (12 pi^4/5) Nk (T/Theta_D)^3 (numerically to 1e-9 at T/Theta = 0.005);
    high T: 1 - x_D^2/20 + O(x_D^4) (numerical, Theta/T = 0.05-0.2).
S3  Einstein vs Debye at low T: the Einstein capacity falls exponentially and the Debye capacity as
    T^3 (their ratio -> 0 below T/Theta ~ 0.05): the low-temperature law depends on the phonon
    spectrum, while both obey the third law.
S4  Unattainability (Nernst): with S(T, X) = a(X) T^3 (any a(X) > 0, X a control such as field or
    volume), a cycle of isothermal and adiabatic steps lowers T by the fixed factor
    (a_1/a_2)^{1/3} per cycle, so T = 0 needs infinitely many steps. CONTROL: with
    S = s_0(X) + a(X) T^3 and s_0(X_1) < s_0(X_2) (entropy at T = 0 depending on X, violating
    Nernst, although C_V still -> 0) an adiabatic step reaches T = 0 in finitely many cycles.
"""
import numpy as np
import sympy as sp
from scipy.integrate import quad

# ------------------------------------------------------------------ S1 Einstein
x, T, Th, k, N, hbar, w = sp.symbols('x T Theta k N hbar omega', positive=True)
beta = 1 / (k * T)
Z1 = sp.exp(-beta * hbar * w / 2) / (1 - sp.exp(-beta * hbar * w))      # one quantum oscillator
lnZ = 3 * N * sp.log(Z1)
E = sp.simplify(k * T ** 2 * sp.diff(lnZ, T))                               # <E> = kT^2 d lnZ/dT
C = sp.diff(E, T)
C_formula = 3 * N * k * (hbar * w / (k * T)) ** 2 * sp.exp(hbar * w / (k * T)) / (sp.exp(hbar * w / (k * T)) - 1) ** 2
for vals in ({T: 1.3, k: 1, N: 1, hbar: 1, w: 2.0}, {T: 0.2, k: 2, N: 3, hbar: 1, w: 0.7},
             {T: 40.0, k: 1, N: 2, hbar: 3, w: 1.1}, {T: 0.05, k: 1, N: 1, hbar: 1, w: 0.3}):
    assert abs(sp.N((C - C_formula).subs(vals))) < 1e-12 * abs(sp.N(C_formula.subs(vals))), "S1 failed: Einstein capacity"
cE = x ** 2 * sp.exp(x) / (sp.exp(x) - 1) ** 2                         # C_V / 3Nk
ser = sp.series(cE, x, 0, 4).removeO()
assert sp.simplify(ser - (1 - x ** 2 / 12)) == 0, "S1 failed: high-T series"
lowT = sp.limit(cE / (x ** 2 * sp.exp(-x)), x, sp.oo)
assert lowT == 1, "S1 failed: low-T asymptote"
sE = x / (sp.exp(x) - 1) - sp.log(1 - sp.exp(-x))                       # S / 3Nk
Tvar = sp.symbols('Tv', positive=True)
sET = sE.subs(x, Th / Tvar); cET = cE.subs(x, Th / Tvar)
assert sp.simplify(sp.diff(sET, Tvar) - cET / Tvar) == 0, "S1 failed: dS/dT != C/T"
assert sp.limit(sE, x, sp.oo) == 0, "S1 failed: S does not vanish at T = 0"
classical = sp.limit(C_formula, hbar, 0)
assert sp.simplify(classical - 3 * N * k) == 0, "S1 failed: classical limit"
print("CHECK S1 Einstein solid from the oscillator partition function: C_V/3Nk = x^2 e^x/(e^x-1)^2; "
      "1 - x^2/12 at high T, x^2 e^{-x} at low T; S = x/(e^x-1) - ln(1-e^{-x}) with dS/dT = C/T, S -> 0; "
      "hbar -> 0 gives the constant 3Nk of T1's control (symbolic; capacity also at 4 numeric points): OK")

# ------------------------------------------------------------------ S2 Debye
xx = sp.symbols('xx', positive=True)
# by parts the integral is 4 int x^3/(e^x - 1) = 4 Gamma(4) zeta(4) = 4 pi^4/15
assert sp.simplify(4 * sp.gamma(4) * sp.zeta(4) - 4 * sp.pi ** 4 / 15) == 0, "S2 failed: 4! zeta(4)"
import mpmath as mp
mp.mp.dps = 40
I_num = mp.quad(lambda u: u ** 4 * mp.exp(u) / (mp.exp(u) - 1) ** 2, [0, 1, 10, 50, mp.inf])
assert abs(I_num - 4 * mp.pi ** 4 / 15) < mp.mpf(10) ** -30, "S2 failed: Debye integral"


def debye_c(t):                                                           # C_V / 3Nk at t = T/Theta_D
    xd = 1.0 / t
    f = lambda u: u ** 4 * np.exp(-u) / (1 - np.exp(-u)) ** 2 if u > 1e-8 else u ** 2
    return 3 * t ** 3 * quad(f, 0, xd, limit=400, epsabs=1e-14, epsrel=1e-13)[0]


def einstein_c(t):                                                        # C_V/3Nk at t = T/Theta_E
    xe = 1.0 / t
    return xe ** 2 * np.exp(-xe) / (1 - np.exp(-xe)) ** 2


t_low = 0.005
ratio = debye_c(t_low) / ((12 * np.pi ** 4 / 5) / 3 * t_low ** 3)
assert abs(ratio - 1) < 1e-9, f"S2 failed: T^3 law ratio {ratio}"
for xd in (0.05, 0.1, 0.2):
    approx = 1 - xd ** 2 / 20
    assert abs(debye_c(1 / xd) - approx) < 2 * xd ** 4 / 500 + 1e-12, "S2 failed: high-T series"
print(f"CHECK S2 Debye solid: int_0^oo x^4 e^x/(e^x-1)^2 = 4! zeta(4) = 4 pi^4/15 (to 1e-30); C_V -> (12 pi^4/5) Nk "
      f"(T/Theta)^3 (ratio {ratio:.10f} at T/Theta = 0.005); 1 - x_D^2/20 at high T: OK")

# ------------------------------------------------------------------ S3 Einstein vs Debye
ts = [0.2, 0.1, 0.05, 0.03, 0.02]
r = [einstein_c(t) / debye_c(t) for t in ts]
assert all(r[i + 1] < r[i] for i in range(len(r) - 1)) and r[-1] < 1e-6, "S3 failed"
print("CHECK S3 low T: Einstein/Debye capacity ratio " + ", ".join(f"{v:.1e}" for v in r)
      + " at T/Theta = 0.2-0.02 -> 0 (exponential vs T^3): the law depends on the spectrum, both obey "
      "the third law: OK")

# ------------------------------------------------------------------ S4 unattainability
rng = np.random.default_rng(20261213)
for trial in range(20):
    a1, a2 = sorted(rng.uniform(0.5, 5.0, size=2))                       # a(X1) < a(X2)
    Tn = 1.0
    temps = [Tn]
    for n in range(200):
        # isothermal X2 -> X1 at Tn (entropy falls, heat out), adiabatic X1 -> X2: a1 Tn^3 = a2 T^3
        Tn = Tn * (a1 / a2) ** (1 / 3)
        temps.append(Tn)
    ratios = np.array(temps[1:]) / np.array(temps[:-1])
    assert np.allclose(ratios, (a1 / a2) ** (1 / 3)) and temps[-1] > 0, "S4 failed: reached T = 0"
    # CONTROL: s0(X1) < s0(X2)
    s01, s02 = 0.0, float(rng.uniform(0.05, 0.5))
    Tn, steps = 1.0, 0
    while True:
        steps += 1
        S_after_iso = s01 + a1 * Tn ** 3
        rem = S_after_iso - s02
        if rem <= 0:                                                       # adiabat hits T = 0
            Tn = 0.0; break
        Tn = (rem / a2) ** (1 / 3)
        assert steps < 1000, "S4 control failed: T = 0 not reached"
    assert Tn == 0.0 and steps < 1000
print("CHECK S4 unattainability: with S = a(X) T^3 each isothermal + adiabatic cycle lowers T by the "
      "fixed factor (a1/a2)^{1/3}, so T > 0 after 200 cycles (20 random a(X)); CONTROL: an entropy "
      "s0(X) at T = 0 depending on X reaches T = 0 in finitely many cycles, although C_V -> 0: OK")
print("ALL CHECKS PASSED")
