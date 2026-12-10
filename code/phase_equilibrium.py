"""Phase equilibrium on route 1 at zero drive: van der Waals, Maxwell, Clapeyron, phase rule (SM tag T6).

Run:  /usr/bin/python3 phase_equilibrium.py > ../results/phase_equilibrium.out.txt

Builds on T1 (classical_thermodynamics_recovery.sage: van der Waals unstable inside the spinodal,
kappa_T < 0, used there as a control). Here stability selects the phases and their coexistence.
P1  van der Waals critical point (symbolic): dP/dV = d2P/dV2 = 0 at V_c = 3b, T_c = 8a/27Rb,
    P_c = a/27b^2, Z_c = 3/8; in reduced variables the equation P_r = 8T_r/(3V_r - 1) - 3/V_r^2
    holds for every a, b (corresponding states).
P2  Maxwell's construction: below T_c the equal-area rule and equal chemical potential give the
    same coexisting pressure and volumes (T_r = 0.85-0.99); both phases are mechanically stable and
    the coexistence pressure lies between the spinodal pressures. CONTROL: a pressure midway
    between the spinodal pressures gives unequal chemical potentials.
P3  Clausius-Clapeyron: along the computed coexistence curve dP/dT = Delta s / Delta v exactly
    (finite difference vs entropy difference of the two phases, relative error < 1e-5).
P4  Critical behaviour (mean field): the density difference rho_l - rho_g -> 4 (1 - T_r)^{1/2}
    (exponent 1/2, amplitude 4, in reduced units) and the latent heat -> 0 as (1 - T_r)^{1/2}.
P5  Gibbs phase rule F = C - P + 2: for ideal-mixture phases with random standard chemical
    potentials, the coexistence equations at a solution have full rank C(P - 1), so the
    coexistence set has dimension C - P + 2: (C, P) = (1,1) 2, (1,2) 1, (1,3) 0, (2,2) 2,
    (2,3) 1, (2,4) 0, (3,3) 2. CONTROL (1,4): four phases of one component do not coexist for
    random parameters (least-squares residual > 0).
"""
import numpy as np
import sympy as sp
from scipy.optimize import fsolve, brentq, least_squares
from scipy.integrate import quad

rng = np.random.default_rng(20261212)

# ------------------------------------------------------------------ P1 critical point
a, b, R, V, T = sp.symbols('a b R V T', positive=True)
P = R * T / (V - b) - a / V ** 2
sol = sp.solve([sp.diff(P, V), sp.diff(P, V, 2)], [V, T], dict=True)
sol = [s for s in sol if s[V].is_positive][0]
Vc, Tc = sp.simplify(sol[V]), sp.simplify(sol[T])
Pc = sp.simplify(P.subs({V: Vc, T: Tc}))
assert sp.simplify(Vc - 3 * b) == 0 and sp.simplify(Tc - 8 * a / (27 * R * b)) == 0
assert sp.simplify(Pc - a / (27 * b ** 2)) == 0
assert sp.simplify(Pc * Vc / (R * Tc) - sp.Rational(3, 8)) == 0
Vr, Tr = sp.symbols('V_r T_r', positive=True)
red = sp.simplify(P.subs({V: Vr * Vc, T: Tr * Tc}) / Pc)
assert sp.simplify(red - (8 * Tr / (3 * Vr - 1) - 3 / Vr ** 2)) == 0
print("CHECK P1 van der Waals critical point: V_c = 3b, T_c = 8a/27Rb, P_c = a/27b^2, Z_c = 3/8; reduced "
      "equation 8T_r/(3V_r - 1) - 3/V_r^2 for every a, b (symbolic): OK")

# ------------------------------------------------------------------ reduced vdW helpers
def Pr(v, t):  return 8 * t / (3 * v - 1) - 3 / v ** 2
def dPr(v, t): return -24 * t / (3 * v - 1) ** 2 + 6 / v ** 3
def mu_r(v, t):  # reduced Gibbs per particle up to a function of t alone: f + P v
    return -(8.0 / 3.0) * t * np.log(3 * v - 1) - 3.0 / v + Pr(v, t) * v
def s_r(v, t):   # entropy up to a function of t alone (cancels in differences): -df/dt
    return (8.0 / 3.0) * np.log(3 * v - 1)


def spinodals(t):
    vs = np.linspace(0.35, 20, 200001); d = dPr(vs, t)
    idx = np.where(np.diff(np.sign(d)))[0]
    return [brentq(dPr, vs[i], vs[i + 1], args=(t,)) for i in idx]


def coexist(t):
    """Bracketed: for each trial pressure between the spinodal pressures take the liquid and gas
    roots of P(v) = p outside the spinodal, then solve mu_l(p) = mu_g(p) for p by bisection."""
    s1, s2 = spinodals(t)
    pmin, pmax = max(Pr(s1, t), 1e-12), Pr(s2, t)

    def vols(p):
        vl = brentq(lambda v: Pr(v, t) - p, 1 / 3 + 1e-12, s1, xtol=1e-15)
        vg = brentq(lambda v: Pr(v, t) - p, s2, max(1e6, 10 * t / p), xtol=1e-15)
        return vl, vg

    def dmu(p):
        vl, vg = vols(p); return mu_r(vl, t) - mu_r(vg, t)

    lo, hi = pmin * (1 + 1e-12) + 1e-14, pmax * (1 - 1e-12)
    ps = brentq(dmu, lo, hi, xtol=1e-15, rtol=1e-15)
    vl, vg = vols(ps)
    return vl, vg, ps, s1, s2


# ------------------------------------------------------------------ P2 Maxwell construction
for t in (0.85, 0.9, 0.95, 0.99):
    vl, vg, ps, s1, s2 = coexist(t)
    assert vl < s1 < s2 < vg, "P2 failed: phases not outside the spinodal"
    assert dPr(vl, t) < 0 and dPr(vg, t) < 0, "P2 failed: a coexisting phase is unstable"
    area = quad(lambda v: Pr(v, t) - ps, vl, vg, epsabs=1e-13)[0]
    assert abs(area) < 1e-9 * ps * (vg - vl), f"P2 failed: equal area residual {area}"
    pmin, pmax = Pr(s1, t), Pr(s2, t)
    assert pmin < ps < pmax, "P2 failed: coexistence pressure outside spinodal pressures"
    # control: midway pressure
    pm = 0.5 * (pmin + pmax)
    if pmin > 0:
        vl_c = brentq(lambda v: Pr(v, t) - pm, 1 / 3 + 1e-9, s1)
        vg_c = brentq(lambda v: Pr(v, t) - pm, s2, 1e4)
        assert abs(mu_r(vl_c, t) - mu_r(vg_c, t)) > 1e-4, "P2 control failed"
print("CHECK P2 Maxwell construction: equal area = equal chemical potential at T_r = 0.85-0.99; both "
      "phases stable, coexistence pressure between the spinodal pressures; CONTROL: a midway pressure "
      "gives unequal chemical potentials: OK")

# ------------------------------------------------------------------ P3 Clausius-Clapeyron
worst = 0.0
for t in (0.8, 0.9, 0.95):
    h = 1e-5
    p_plus, p_minus = coexist(t + h)[2], coexist(t - h)[2]
    slope = (p_plus - p_minus) / (2 * h)
    vl, vg, ps, _, _ = coexist(t)
    cc = (s_r(vg, t) - s_r(vl, t)) / (vg - vl)
    worst = max(worst, abs(slope / cc - 1))
assert worst < 1e-5, f"P3 failed: Clapeyron relative error {worst}"
print(f"CHECK P3 Clausius-Clapeyron: dP/dT along coexistence = Delta s/Delta v (T_r = 0.8, 0.9, 0.95; "
      f"max relative error {worst:.1e}): OK")

# ------------------------------------------------------------------ P4 critical exponent
eps_list = np.array([1e-2, 3e-3, 1e-3, 3e-4, 1e-4])
drho, L = [], []
for e in eps_list:
    vl, vg, ps, _, _ = coexist(1 - e)
    drho.append(1 / vl - 1 / vg)
    L.append((1 - e) * (s_r(vg, 1 - e) - s_r(vl, 1 - e)))
drho, L = np.array(drho), np.array(L)
beta = np.polyfit(np.log(eps_list), np.log(drho), 1)[0]
amp = drho[-1] / np.sqrt(eps_list[-1])
assert abs(beta - 0.5) < 0.01, f"P4 failed: beta = {beta}"
assert abs(amp - 4) < 0.01, f"P4 failed: amplitude {amp}"
lexp = np.polyfit(np.log(eps_list), np.log(L), 1)[0]
assert np.all(np.diff(L) < 0) and abs(lexp - 0.5) < 0.01, f"P4 failed: latent heat exponent {lexp}"
print(f"CHECK P4 mean-field critical behaviour: rho_l - rho_g ~ (1 - T_r)^{beta:.3f}, amplitude {amp:.3f} "
      f"(exact 1/2, 4); latent heat -> 0 as (1 - T_r)^{lexp:.3f}: OK")

# ------------------------------------------------------------------ P5 Gibbs phase rule
def phase_rule_dim(C, Pn, tune=True):
    """Ideal-mixture phases: mu_i^a = g0_i^a + g1_i^a T + g2_i^a P + T ln x_i^a.  Returns the
    rank of the Jacobian of the coexistence equations at a solution and the number of unknowns."""
    g1 = rng.normal(size=(Pn, C)); g2 = rng.normal(size=(Pn, C))
    T0, P0 = 1.0 + rng.uniform(0, 0.5), 1.0 + rng.uniform(0, 0.5)
    X0 = rng.dirichlet(np.ones(C), size=Pn) if C > 1 else np.ones((Pn, 1))
    g0 = rng.normal(size=(Pn, C))
    if tune:   # choose g0 so that (T0, P0, X0) is a coexistence point
        for al in range(1, Pn):
            for i in range(C):
                mu0 = g0[0, i] + g1[0, i] * T0 + g2[0, i] * P0 + T0 * np.log(X0[0, i])
                g0[al, i] = mu0 - g1[al, i] * T0 - g2[al, i] * P0 - T0 * np.log(X0[al, i])

    def unpack(z):
        Tz, Pz = z[0], z[1]
        X = np.ones((Pn, C))
        if C > 1:
            xs = z[2:].reshape(Pn, C - 1); X[:, :C - 1] = xs; X[:, C - 1] = 1 - xs.sum(1)
        return Tz, Pz, X

    def eqs(z):
        Tz, Pz, X = unpack(z)
        mu = g0 + g1 * Tz + g2 * Pz + Tz * np.log(np.abs(X))
        return (mu[1:] - mu[0]).ravel()

    z0 = np.concatenate([[T0, P0], X0[:, :C - 1].ravel()]) if C > 1 else np.array([T0, P0])
    nunk = z0.size
    if Pn == 1:
        return 0, nunk, 0.0
    if not tune:
        res = least_squares(eqs, z0, bounds=([0.1, 0.1] + [1e-6] * (nunk - 2), [10, 10] + [1] * (nunk - 2)))
        return None, nunk, float(np.abs(res.fun).max())
    h = 1e-7
    Jm = np.array([(np.array(eqs(z0 + h * np.eye(nunk)[k])) - np.array(eqs(z0 - h * np.eye(nunk)[k]))) / (2 * h)
                   for k in range(nunk)]).T
    assert np.abs(eqs(z0)).max() < 1e-12
    return np.linalg.matrix_rank(Jm, tol=1e-6), nunk, 0.0


for C, Pn in [(1, 1), (1, 2), (1, 3), (2, 2), (2, 3), (2, 4), (3, 3)]:
    for rep in range(5):
        rank, nunk, _ = phase_rule_dim(C, Pn)
        assert rank == C * (Pn - 1), f"P5 failed: rank {rank} for (C, P) = ({C}, {Pn})"
        assert nunk - rank == C - Pn + 2, "P5 failed: dimension != C - P + 2"
res_min = min(phase_rule_dim(1, 4, tune=False)[2] for _ in range(5))
assert res_min > 1e-3, f"P5 control failed: four phases of one component coexist (residual {res_min})"
print("CHECK P5 Gibbs phase rule: coexistence set has dimension C - P + 2 for (C, P) = (1,1) (1,2) (1,3) "
      f"(2,2) (2,3) (2,4) (3,3), 5 random models each; CONTROL: four phases of one component do not "
      f"coexist (min residual {res_min:.2f}): OK")
print("ALL CHECKS PASSED")
