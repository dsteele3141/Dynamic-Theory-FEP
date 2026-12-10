#!/usr/bin/env sage
# classical_thermodynamics_recovery - the F = 0 case reduces exactly to classical
# equilibrium thermodynamics
#
# Source (primary): P. E. Williams, LA-8370-MS (LASL, 1980), Eq (1) and pp.9-10 ("if
#   there is only one generalized force, which is taken to be the pressure, and one
#   generalized coordinate, the volume, then Eq. (1) becomes dQ = dU + P dV where
#   F = -P ... Here the system energy, U, is the thermodynamical internal energy");
#   p.10 (Caratheodory's second law, "when the variables are thermodynamic variables,
#   the E-conservative processes are known as adiabatic processes"); pp.23-24 (third
#   law: "In the case of a purely thermodynamic system the absolute quantity is the
#   absolute zero temperature"; "any energy capacity of a system must vanish");
#   pp.24ff (enthalpy, Helmholtz and Gibbs analogues); p.76 (p dV "is just another
#   F dq type term"). The Report states this case is "well presented in any number of
#   texts and not really addressed here" (narration, 02_three_layers_and_routes.txt);
#   this script supplies the reduction. The mechanical forms it maps from are those
#   of Layer 1 (T1_1-3_integrating_factor, T1_4_maxwell_relations,
#   T1_5_stability_conditions, T1_10_equilibrium).
#
# Claim checked: with the mechanical forces zero (P != 0, F = 0) and at equilibrium,
# DT's three laws reduce exactly to classical thermodynamics; nothing is added and
# nothing is lost. (This is the equilibrium case; departures from equilibrium are
# not treated here.)
#   A. First law: dE = dU + P dV - F.dx at F = 0 is dQ = dU + P dV (Report p.9); the
#      Layer-1 mechanical forms map over under phi -> T, F -> -P, q -> V.
#   B. Second law: dQ is inexact, dQ/T is exact (ideal gas, explicitly); the
#      integrating factor is the absolute temperature; dS = 0 curves are the adiabats
#      T V^(R/Cv) = const; Carnot efficiency 1 - Tc/Th follows from exactness alone.
#   C. Gibbs relation dU = T dS - P dV; enthalpy, Helmholtz and Gibbs functions as the
#      Legendre transforms of U, with the correct natural variables; all four Maxwell
#      relations for a GENERAL U(S, V) (Jacobian method, no model assumed).
#   D. Stability (Layer 1, Sylvester): the Hessian of U(S, V) is positive definite iff
#      C_V > 0 and kappa_T > 0, identically for a general U; C_P >= C_V.
#   E. Third law (Report pp.23-24): S finite at T = 0 forces every heat capacity to
#      vanish there (Debye solid C ~ T^3 satisfies it).
#   F. CONTROLS: a nonzero mechanical force leaves a residual F dx in T dS - dU - P dV
#      and adds cross Maxwell relations, so F = 0 is what selects this case; van der
#      Waals has kappa_T < 0 inside the spinodal, so stability is a real condition
#      (it selects the phase); a constant heat capacity (classical ideal gas) gives
#      S -> -oo as T -> 0, so the third law is not automatic (that limit needs
#      quantum statistics, as in classical thermodynamics).
#
# Inputs: CONTEXT P != 0, F = 0, equilibrium; IDENTIFICATION the integrating factor of
#   the thermodynamic system is the absolute temperature (Report p.23). No new premise.

from sage.all import *


def ok(label, cond):
    cond = bool(cond)
    print("  [%s] %s" % ("PASS" if cond else "FAIL", label))
    assert cond, "ASSERTION FAILED: " + label


def zero(e):
    return bool(SR(e).simplify_full() == 0)


n, R, Cv = var('n R Cv', domain='positive')
T, V, S, P, x, Fx = var('T V S P x Fx', domain='real')
dT, dV, dS, dU, dx, dP = var('dT dV dS dU dx dP')

print("=" * 70)
print("classical_thermodynamics_recovery.sage")
print("=" * 70)

# ---------------------------------------------------------------------------
print("\n(A) First law at F = 0 (Report Eq 1, p.9)")
dE_full = dU + P * dV - Fx * dx
dQ = dE_full.subs(Fx=0)
ok("dE = dU + P dV - F dx at F = 0 is dQ = dU + P dV", zero(dQ - (dU + P * dV)))
# Layer-1 mechanical forms (T1_4): dU = phi dS + F dq; H = U - F q; K = U - phi S;
# G = U - F q - phi S. Map phi -> T, F -> -P, q -> V.
phi, Fm, q, U0, dq = var('phi Fm q U0 dq')
dUmech = phi * dS + Fm * dq
mp = {phi: T, Fm: -P, q: V, dq: dV}
ok("Layer-1 dU = phi dS + F dq maps to the Gibbs relation dU = T dS - P dV",
   zero(dUmech.subs(mp) - (T * dS - P * dV)))
ok("mechanical enthalpy U - F q maps to H = U + P V", zero((U0 - Fm * q).subs(mp) - (U0 + P * V)))
ok("mechanical Helmholtz U - phi S maps to A = U - T S", zero((U0 - phi * S).subs(mp) - (U0 - T * S)))
ok("mechanical Gibbs U - F q - phi S maps to G = U + P V - T S",
   zero((U0 - Fm * q - phi * S).subs(mp) - (U0 + P * V - T * S)))

# ---------------------------------------------------------------------------
print("\n(B) Second law: the integrating factor is T (ideal gas, explicit)")
Pig = n * R * T / V
M, N = n * Cv, Pig                       # dQ = n Cv dT + P dV
ok("dQ = n Cv dT + (nRT/V) dV is INEXACT: dM/dV - dN/dT = -nR/V != 0",
   zero(diff(M, V) - diff(N, T) + n * R / V) and not zero(diff(M, V) - diff(N, T)))
ok("dQ/T is EXACT: d(nCv/T)/dV = d(nR/V)/dT = 0", zero(diff(M / T, V) - diff(N / T, T)))
Sig = n * Cv * log(T) + n * R * log(V)
ok("S = n Cv ln T + n R ln V has dS = dQ/T", zero(diff(Sig, T) - M / T) and zero(diff(Sig, V) - N / T))
k_ad = var('k_ad')
ok("dS = 0 (Caratheodory's E-conservative = adiabatic) curves are T V^(R/Cv) = const",
   zero(diff((n * Cv * log(T * V ** (R / Cv))), T) - diff(Sig, T))
   and zero(diff((n * Cv * log(T * V ** (R / Cv))), V) - diff(Sig, V)))
Th, Tc, V1, V2 = var('Th Tc V1 V2', domain='positive')
r = R / Cv
V3 = V2 * (Th / Tc) ** (1 / r)          # adiabat from (Th, V2) to Tc
V4 = V1 * (Th / Tc) ** (1 / r)          # adiabat from (Th, V1) to Tc
Qh = n * R * Th * log(V2 / V1)
Qc = n * R * Tc * log(V3 / V4)
ok("Carnot cycle: V3/V4 = V2/V1 on the adiabats, so Qh/Th = Qc/Tc (entropy returns)",
   zero(V3 / V4 - V2 / V1) and zero(Qh / Th - Qc / Tc))
ok("efficiency 1 - Qc/Qh = 1 - Tc/Th", zero(1 - Qc / Qh - (1 - Tc / Th)))

# ---------------------------------------------------------------------------
print("\n(C) Gibbs relation, Legendre potentials, Maxwell relations (general U(S, V))")
s_, v_ = var('s_ v_', domain='real')
Uf = function('Uf')(s_, v_)
Tg = diff(Uf, s_)
Pg = -diff(Uf, v_)
ok("dU = T dS - P dV with T = dU/dS, P = -dU/dV (definition is consistent)",
   zero(diff(Uf, s_) * dS + diff(Uf, v_) * dV - (Tg * dS - Pg * dV)))


def J(a, b):
    # Jacobian d(a, b)/d(S, V)
    return diff(a, s_) * diff(b, v_) - diff(a, v_) * diff(b, s_)


def pd(a, b, c):
    # (da/db)_c
    return J(a, c) / J(b, c)


Sg, Vg = SR(s_), SR(v_)
ok("Maxwell 1: (dT/dV)_S = -(dP/dS)_V", zero(pd(Tg, Vg, Sg) + pd(Pg, Sg, Vg)))
ok("Maxwell 2: (dT/dP)_S = (dV/dS)_P", zero(pd(Tg, Pg, Sg) - pd(Vg, Sg, Pg)))
ok("Maxwell 3: (dS/dV)_T = (dP/dT)_V", zero(pd(Sg, Vg, Tg) - pd(Pg, Tg, Vg)))
ok("Maxwell 4: (dS/dP)_T = -(dV/dT)_P", zero(pd(Sg, Pg, Tg) + pd(Vg, Tg, Pg)))
Hg = Uf + Pg * Vg
Ag = Uf - Tg * Sg
Gg = Uf + Pg * Vg - Tg * Sg
ok("H = U + PV: (dH/dS)_P = T, (dH/dP)_S = V (natural variables S, P)",
   zero(pd(Hg, Sg, Pg) - Tg) and zero(pd(Hg, Pg, Sg) - Vg))
ok("A = U - TS: (dA/dT)_V = -S, (dA/dV)_T = -P (natural variables T, V)",
   zero(pd(Ag, Tg, Vg) + Sg) and zero(pd(Ag, Vg, Tg) + Pg))
ok("G = U + PV - TS: (dG/dT)_P = -S, (dG/dP)_T = V (natural variables T, P)",
   zero(pd(Gg, Tg, Pg) + Sg) and zero(pd(Gg, Pg, Tg) - Vg))

# ---------------------------------------------------------------------------
print("\n(D) Stability (Layer-1 Sylvester form, now in S, V)")
Uss, Uvv, Usv = diff(Uf, s_, 2), diff(Uf, v_, 2), diff(Uf, s_, v_)
det_H = Uss * Uvv - Usv ** 2
CV = Tg * pd(Sg, Tg, Vg)                  # T (dS/dT)_V
kT = -pd(Vg, Pg, Tg) / Vg                 # -(1/V)(dV/dP)_T
CP = Tg * pd(Sg, Tg, Pg)
ok("C_V = T / U_SS", zero(CV - Tg / Uss))
ok("kappa_T = U_SS / (V det Hess U)", zero(kT - Uss / (Vg * det_H)))
ok("so (T, V > 0) Hess U positive definite <=> C_V > 0 and kappa_T > 0 (U_SS > 0, det > 0)",
   zero(CV * kT * Vg * det_H / Tg - 1))
ok("C_P - C_V = T U_SV^2 / (U_SS det Hess U) >= 0 when stable",
   zero(CP - CV - Tg * Usv ** 2 / (Uss * det_H)))

# ---------------------------------------------------------------------------
print("\n(E) Third law (Report pp.23-24): capacities vanish at T = 0")
a3, eps, C0 = var('a3 eps C0', domain='positive')
Cdeb = a3 * T ** 3
Sdeb = integrate(Cdeb / T, T, 0, T)
ok("Debye solid C = a T^3: S(T) = a T^3/3, finite and -> 0 at T = 0", zero(Sdeb - a3 * T ** 3 / 3))
ok("and C -> 0 at T = 0 (energy capacity vanishes, Report p.24)", bool(limit(Cdeb, T=0) == 0))

# ---------------------------------------------------------------------------
print("\n(F) CONTROLS")
# F != 0: the energy equation keeps the mechanical work term
dU_mech = T * dS - P * dV + Fx * dx
ok("F != 0: T dS - dU - P dV = -F dx != 0 (the two-variable Gibbs relation fails)",
   zero((T * dS - dU_mech - P * dV) + Fx * dx) and not zero(T * dS - dU_mech - P * dV))
s3, v3, x3 = var('s3 v3 x3', domain='real')
U3 = function('U3')(s3, v3, x3)
ok("F != 0: a third variable brings cross Maxwell relations, e.g. (dT/dx)_{S,V} = (dF/dS)_{V,x}",
   zero(diff(diff(U3, s3), x3) - diff(diff(U3, x3), s3)))
# van der Waals instability
a_w, b_w = var('a_w b_w', domain='positive')
Pvw = n * R * T / (V - n * b_w) - a_w * n ** 2 / V ** 2
dPdV = diff(Pvw, V).subs(n=1, R=1, a_w=1, b_w=QQ(1) / 10, T=QQ(1) / 4, V=QQ(1) / 2)
ok("van der Waals below T_c: (dP/dV)_T > 0 inside the spinodal (kappa_T < 0, unstable)",
   bool(dPdV > 0))
dPdV_hi = diff(Pvw, V).subs(n=1, R=1, a_w=1, b_w=QQ(1) / 10, T=10, V=QQ(1) / 2)
ok("and stable above T_c ((dP/dV)_T < 0): stability selects the phase, it is not automatic",
   bool(dPdV_hi < 0))
assume(eps < 1)
Scl = integrate(C0 / T, T, eps, 1)
ok("constant heat capacity: S(1) - S(eps) = C0 ln(1/eps) -> oo as eps -> 0 (third law fails"
   " classically; needs quantum statistics, as in classical thermodynamics)",
   zero(Scl - C0 * log(1 / eps)) and bool(limit(Scl, eps=0, dir='+') == oo))

print("\nAll checks passed.")
