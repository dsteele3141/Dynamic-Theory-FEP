# Independent SageMath check of 02_code/lean/CompositeCaratheodory.lean (docs 20-21).
# Run (from 02_code/sage):  ~/miniconda3/envs/sage/bin/sage composite_caratheodory.sage
#
# S1  Any separable log-factor L = Phi(u) + tau(theta) + g(sigma) satisfies kinetic and
#     thermal composite-consistency (symbolic, arbitrary functions).
# S2  Negative control: a coupled log-factor (u*theta term) VIOLATES both conditions, so the
#     hypotheses are not vacuous: they exclude temperature-dependent velocity factors.
# S3  Reconstruction: from consistency, the additive form recovers L exactly (numeric
#     random separable family, as in the Lean proof's construction).
# S4  Planck-Einstein: with phi(u) = sqrt(1-u^2/c^2), T(u)/T(0) = phi(u) for every rest
#     temperature; entropy (g dsigma) velocity-independent; heat scales as phi.
# S5  Selection: DT's T1.2 requires the velocity factor to VANISH at the absolute speed c
#     (no energy exchange). Planck-Einstein (phi) does; Ott (1/phi) diverges; Landsberg
#     (1) does not vanish. Only Planck-Einstein is compatible with DT.
u, uu, th, th2, s, t, a, b, c = var('u uu th th2 s t a b c')
Phi = function('Phi'); tau = function('tau'); g1 = function('g1'); g2 = function('g2')
L1 = lambda U, TH, S: Phi(U) + tau(TH) + g1(S)
L2 = lambda U, TH, S: Phi(U) + tau(TH) + g2(S)
kin = (L1(a, th, s) - L2(a, th2, t)) - (L1(b, th, s) - L2(b, th2, t))
the = (L1(u, a, s) - L2(uu, a, t)) - (L1(u, b, s) - L2(uu, b, t))
assert bool(kin.simplify_full() == 0) and bool(the.simplify_full() == 0), "S1 failed"
print("CHECK S1 separable log-factor satisfies kinetic and thermal consistency: OK")

k = var('k')
Lc = lambda U, TH, S: Phi(U) + tau(TH) + g1(S) + k*U*TH       # coupled: velocity factor depends on temperature
kinc = (Lc(a, th, s) - Lc(a, th2, t)) - (Lc(b, th, s) - Lc(b, th2, t))
thec = (Lc(u, a, s) - Lc(uu, a, t)) - (Lc(u, b, s) - Lc(uu, b, t))
assert bool(kinc.simplify_full() != 0) and bool(thec.simplify_full() != 0), "S2 failed"
print(f"CHECK S2 negative control: coupled factor violates consistency (residuals {kinc.simplify_full()}, {thec.simplify_full()}): OK")

import random
random.seed(int(20261003))
P_ = {x: random.uniform(-1, 1) for x in range(5)}; T_ = {x: random.uniform(-1, 1) for x in range(5)}
G_ = {(i, x): random.uniform(-1, 1) for i in range(3) for x in range(5)}
Lnum = lambda i, U, TH, S: P_[U] + T_[TH] + G_[(i, S)]
i0, s0 = 0, 0
for i in range(3):
    for U in range(5):
        for TH in range(5):
            for S in range(5):
                rec = (Lnum(i0, U, 0, s0) - Lnum(i0, 0, 0, s0)) + (Lnum(i0, 0, TH, s0) - Lnum(i0, 0, 0, s0)) + Lnum(i, 0, 0, S)
                assert abs(rec - Lnum(i, U, TH, S)) < 1e-12, "S3 failed"
print("CHECK S3 additive form reconstructed exactly by the Lean proof's construction (375 cases): OK")

assume(c > 0)
phi = lambda U: sqrt(1 - U^2/c^2)
Tr = var('Tr'); Tr2 = var('Tr2')
assert bool((Tr*phi(u)/(Tr*phi(0)) - Tr2*phi(u)/(Tr2*phi(0))).simplify_full() == 0), "S4 ratio failed"
assert bool((Tr*phi(u)/phi(0) - Tr*sqrt(1 - u^2/c^2)).simplify_full() == 0), "S4 form failed"
gs, ds = var('gs ds')
assert bool(((phi(u)*Tr*gs*ds)/(phi(u)*Tr) - gs*ds).simplify_full() == 0), "S4 entropy failed"
print("CHECK S4 Planck-Einstein: T(u) = T_rest sqrt(1-u^2/c^2), same ratio for all bodies; entropy velocity-free: OK")

pe   = lambda U: sqrt(1 - U^2/c^2)
ott  = lambda U: 1/sqrt(1 - U^2/c^2)
lands = lambda U: 1
assert bool(limit(pe(u), u=c, dir='-') == 0), "S5 PE failed"
assert limit(ott(u), u=c, dir='-') == +Infinity, "S5 Ott failed"
assert lands(c) != 0, "S5 Landsberg failed"
print("CHECK S5 only the Planck-Einstein factor vanishes at c (DT T1.2): Ott diverges, Landsberg constant: OK")
# ---- Revised hypotheses (2026-10-03): realisable composites only ----
# S6  A coupled factor L = Psi(u, theta) + g(sigma) with Psi = k u theta SATISFIES equilibrium
#     consistency (composites at common u AND theta) but VIOLATES single-body temperature-
#     independence: equilibrium consistency alone does NOT force separation, so the
#     single-body hypothesis is doing real work (negative control for the revision).
Lj1 = lambda U, TH, S: k*U*TH + g1(S)
Lj2 = lambda U, TH, S: k*U*TH + g2(S)
eqc = (Lj1(u, th, s) - Lj2(u, th, t)) - (Lj1(uu, th2, s) - Lj2(uu, th2, t))
kti = (Lj1(a, th, s) - Lj1(b, th, s)) - (Lj1(a, th2, s) - Lj1(b, th2, s))
assert bool(eqc.simplify_full() == 0), "S6 failed: coupled factor should satisfy equilibrium consistency"
assert bool(kti.simplify_full() != 0), "S6 failed: coupled factor should violate temperature-independence"
print(f"CHECK S6 coupled factor: equilibrium consistency holds, temperature-independence fails ({kti.simplify_full()}): OK")
# S7  Separable factor satisfies both revised hypotheses.
eqs = (L1(u, th, s) - L2(u, th, t)) - (L1(uu, th2, s) - L2(uu, th2, t))
kts = (L1(a, th, s) - L1(b, th, s)) - (L1(a, th2, s) - L1(b, th2, s))
assert bool(eqs.simplify_full() == 0) and bool(kts.simplify_full() == 0), "S7 failed"
print("CHECK S7 separable factor satisfies both revised hypotheses: OK")
# S8  Covariance: integrating factor 1/beta^0 = T0(theta) sqrt(1-u^2/c^2) gives a single-body
#     temperature-independent kinetic factor (log-separable).
T0f = function('T0f')
Lcov = lambda U, TH, S: log(T0f(TH)*sqrt(1 - U^2/c^2)) + g1(S)
ktc = (Lcov(a, th, s) - Lcov(b, th, s)) - (Lcov(a, th2, s) - Lcov(b, th2, s))
assume(a < c, b < c, a > -c, b > -c)
assert bool(ktc.simplify_log().simplify_full() == 0), "S8 failed"
print("CHECK S8 covariant integrating factor 1/beta^0 = T0 sqrt(1-u^2/c^2) satisfies temperature-independence: OK")
print("ALL CHECKS PASSED")
