"""Heat engines on route 1 at zero drive: Clausius, Carnot's theorem, Kelvin = Clausius, finite power (SM tag T4).

Run:  /usr/bin/python3 heat_engines.py > ../results/heat_engines.out.txt

Builds on T1 (classical_thermodynamics_recovery.sage: dQ/T exact, Carnot efficiency 1 - Tc/Th for
the ideal-gas Carnot cycle). This script adds what follows from the same exactness.
E1  Clausius inequality: a cycle of an ideal gas that exchanges heat with reservoirs at
    temperatures T_res differing from the gas temperature has  sum Q_i / T_res,i < 0; it is 0
    exactly when every exchange is at the gas temperature (reversible). Random cycles, fixed seed.
E2  Carnot's theorem: every reversible two-reservoir engine has efficiency 1 - Tc/Th. The Stirling
    cycle with an ideal regenerator (symbolic, ideal gas, any Cv) gives exactly 1 - Tc/Th; without
    the regenerator its efficiency is lower (the regenerator heat crosses a finite temperature gap).
E3  Kelvin = Clausius: an engine with efficiency eta > 1 - Tc/Th, run against a reversible Carnot
    refrigerator, gives net heat Tc -> Th with no work, and the reservoirs' entropy falls (CONTROL:
    a super-Carnot engine violates the second law). At eta = Carnot the entropy change is 0.
E4  Finite power (Curzon-Ahlborn): an endoreversible engine with heat conductances K_h, K_c has
    maximum power at efficiency 1 - sqrt(Tc/Th) exactly (symbolic, any K_h, K_c), with entropy
    production > 0 there; as the efficiency -> Carnot the power -> 0. Power needs dissipation:
    the bridge from route 1 at zero drive to the driven sector.
N1  CONTROL: at the Curzon-Ahlborn optimum the entropy production is strictly positive and at
    the Carnot efficiency it is zero (with zero power), for 20 random (Tc/Th, K_h, K_c).
"""
import numpy as np
import sympy as sp

rng = np.random.default_rng(20261210)
R = 8.314462618

# ------------------------------------------------------------------ E1 Clausius inequality
def random_cycle(n_legs, reversible):
    """Ideal gas (1 mol, Cv = 3R/2) through a closed polygon in (T, V); each leg is split into
    many small steps, each exchanging heat dQ = Cv dT + RT dV/V with a reservoir.  Reversible:
    reservoir at the gas temperature; irreversible: reservoir offset in the direction of heat flow
    (heat flows in only from a hotter reservoir, out only to a colder one)."""
    Cv = 1.5 * R
    T = rng.uniform(250, 600, size=n_legs); V = rng.uniform(0.01, 0.05, size=n_legs)
    T = np.append(T, T[0]); V = np.append(V, V[0])
    tot_res, tot_gas = 0.0, 0.0
    for k in range(n_legs):
        s = np.linspace(0, 1, 4001)
        Ts = T[k] + (T[k + 1] - T[k]) * s; Vs = V[k] + (V[k + 1] - V[k]) * s
        dT = np.diff(Ts); dV = np.diff(Vs); Tm = 0.5 * (Ts[1:] + Ts[:-1]); Vm = 0.5 * (Vs[1:] + Vs[:-1])
        dQ = Cv * dT + R * Tm * dV / Vm
        if reversible:
            Tres = Tm
        else:
            Tres = Tm + np.sign(dQ) * rng.uniform(5, 40)      # hotter source, colder sink
        tot_res += np.sum(dQ / Tres)
        tot_gas += np.sum(dQ / Tm)
    return tot_res, tot_gas

for trial in range(20):
    rev, gas = random_cycle(rng.integers(3, 7), True)
    assert abs(rev) < 1e-6, f"E1 failed: reversible cycle sum dQ/T = {rev}"
    irr, gas = random_cycle(rng.integers(3, 7), False)
    assert abs(gas) < 1e-6, "E1 failed: gas entropy does not return over the cycle"
    assert irr < -1e-6, f"E1 failed: irreversible cycle sum dQ/T_res = {irr} not < 0"
print("CHECK E1 Clausius inequality: sum dQ/T_res = 0 for reversible cycles, < 0 when heat crosses a "
      "finite temperature gap (20 + 20 random ideal-gas cycles); the gas entropy returns in both: OK")

# ------------------------------------------------------------------ E2 Carnot's theorem: Stirling
Th, Tc, V1, V2, Cv, n = sp.symbols('T_h T_c V_1 V_2 C_v n', positive=True)
Q_in_iso = n * R * Th * sp.log(V2 / V1)                  # isothermal expansion at Th (heat in)
Q_out_iso = n * R * Tc * sp.log(V2 / V1)                 # isothermal compression at Tc (heat out)
Q_regen = n * Cv * (Th - Tc)                             # isochoric heating, supplied by regenerator
W = Q_in_iso - Q_out_iso
eta_regen = sp.simplify(W / Q_in_iso)
eta_noregen = sp.simplify(W / (Q_in_iso + Q_regen))
assert sp.simplify(eta_regen - (1 - Tc / Th)) == 0, "E2 failed: Stirling with regenerator != Carnot"
diff = sp.simplify(eta_regen - eta_noregen)
vals = {Th: 600, Tc: 300, V1: 1, V2: 3, Cv: sp.Rational(3, 2) * R, n: 1}
assert float(diff.subs(vals)) > 0, "E2 failed: Stirling without regenerator not below Carnot"
print(f"CHECK E2 Carnot's theorem: Stirling with ideal regenerator eta = 1 - Tc/Th exactly (symbolic); "
      f"without it eta = {float(eta_noregen.subs(vals)):.3f} < {float(eta_regen.subs(vals)):.3f} (600/300 K, V2/V1 = 3): OK")

# ------------------------------------------------------------------ E3 Kelvin = Clausius (control)
eta, qh = sp.symbols('eta Q_h', positive=True)
Wout = eta * qh                                          # super engine: takes Q_h, gives W
Qc_engine = qh - Wout                                    # rejects to cold reservoir
# reversible Carnot refrigerator driven by W: COP_ref = Tc/(Th - Tc), extracts Q_c' from cold
Qc_ref = Wout * Tc / (Th - Tc)
Qh_ref = Wout + Qc_ref                                   # delivered to hot reservoir
net_hot = Qh_ref - qh                                    # net heat into hot reservoir
net_cold = Qc_engine - Qc_ref                            # net heat into cold reservoir (negative)
dS_res = sp.simplify(net_hot / Th + net_cold / Tc)
assert sp.simplify(net_hot + net_cold) == 0, "E3 failed: energy not conserved"
eta_c = 1 - Tc / Th
assert sp.simplify(dS_res.subs(eta, eta_c)) == 0, "E3 failed: Carnot pair should give dS = 0"
for e in (0.55, 0.6, 0.7):
    v = float(dS_res.subs({eta: e, qh: 1, Th: 600, Tc: 300}))
    h = float(net_hot.subs({eta: e, qh: 1, Th: 600, Tc: 300}))
    assert v < 0 and h > 0, "E3 failed: super-Carnot engine did not move heat uphill / lower entropy"
print("CHECK E3 Kelvin = Clausius: a super-Carnot engine (eta = 0.55-0.7 > 0.5) driving a reversible "
      "refrigerator moves heat cold -> hot with no work and lowers the reservoirs' entropy (CONTROL); "
      "at eta = Carnot dS = 0: OK")

# ------------------------------------------------------------------ E4 Curzon-Ahlborn
Kh, Kc, Thw, Tcw = sp.symbols('K_h K_c T_hw T_cw', positive=True)
# endoreversible: Q_h = Kh (Th - Thw), Q_c = Kc (Tcw - Tc), internal Carnot Q_h/Thw = Q_c/Tcw.
x = sp.symbols('x', positive=True)                       # x = Tcw/Thw = 1 - eta
qh_ = Kh * (Th - Thw)
qc_ = Kc * (Tcw - Tc)
sol = sp.solve([sp.Eq(Tcw, x * Thw), sp.Eq(qh_ * x, qc_)], [Thw, Tcw], dict=True)[0]
P = sp.simplify((qh_ * (1 - x)).subs(sol))
xs = sp.solve(sp.diff(P, x), x)
x_opt = [s for s in xs if s.is_positive and sp.simplify(s - sp.sqrt(Tc / Th)) == 0]
assert len(x_opt) == 1, f"E4 failed: max-power x = {xs}, expected sqrt(Tc/Th)"
sigma = sp.simplify(((-qh_ / Th + qc_ / Tc)).subs(sol))  # reservoirs' entropy production rate
P_at_carnot = sp.simplify(P.subs(x, Tc / Th))
assert P_at_carnot == 0, "E4 failed: power at the Carnot efficiency is not zero"
for _ in range(20):
    r = float(rng.uniform(0.1, 0.9)); vals = {Th: 1, Tc: r, Kh: float(rng.uniform(0.2, 5)), Kc: float(rng.uniform(0.2, 5))}
    s_opt = float(sigma.subs(vals).subs(x, np.sqrt(r)))
    s_car = float(sigma.subs(vals).subs(x, r))
    p_opt = float(P.subs(vals).subs(x, np.sqrt(r)))
    assert s_opt > 1e-9 and abs(s_car) < 1e-12 and p_opt > 0, "N1 failed"
print("CHECK E4 Curzon-Ahlborn: maximum power of an endoreversible engine at eta = 1 - sqrt(Tc/Th) "
      "exactly, for any conductances (symbolic); power = 0 at the Carnot efficiency: OK")
print("CHECK N1 CONTROL: entropy production > 0 at maximum power and = 0 (with zero power) at the "
      "Carnot efficiency, 20 random (Tc/Th, K_h, K_c): finite power needs dissipation: OK")
print("ALL CHECKS PASSED")
