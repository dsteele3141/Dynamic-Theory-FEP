"""The living sector (Q != 0, I != 0): a minimal self-maintaining, inferring NESS (doc 45; SI S8.2).

Run:  /usr/bin/python3 living_sector_blanket.py > ../results/living_sector_blanket.out.txt
      (also writes ../results/living_sector_blanket.png)

Model (linear, dimensionless). States x = (eta, s, a, mu): external, sensory (= wall), active, internal.
  d eta = -alpha eta dt + sqrt(2 D_eta) dW_eta             environment fluctuates (untouched by the system)
  d s   = (-lam s + c eta + a) dt + sqrt(2 D_s) dW_s       wall: passive chemical relaxation lam; damaged by
                                                            the environment (c eta); repaired by action a
  d a   = -(a + g m) / tau_a dt                             active states (pumps, repair) driven by the belief
  d mu  = (-(alpha + K c) m + K lam s - K a) dt             internal states: no noise, no access to eta
  where m = mu + K s is the read-out (belief mean) and K = P c / (2 D_s), with P the stationary
  Kalman-Bucy error variance:  0 = -2 alpha P + 2 D_eta - P^2 c^2 / (2 D_s).
  (m obeys the Kalman-Bucy filter dm = -alpha m dt + K (ds + lam s dt - a dt - c m dt); writing
  mu = m - K s removes ds, so the internal flow depends only on (mu, s, a): a Markov blanket.)
  I != 0 : the filter above (free energy minimised by inference); I = 0 : no inference (g = 0, no
  sensing), i.e. free energy only dissipated. Q = 0 control: c = 0, g = 0 (passive bilayer, equilibrium).
Fluctuations: J x drift, diffusion D (noise covariance 2D dt), J Sigma + Sigma J^T + 2D = 0,
circulation Q = D + J Sigma (antisymmetric), as in brusselator_sector.py.

L1  Blanket structure of the flow: d f_mu/d eta = 0, d f_eta/d mu = 0, d f_s/d mu = 0, d f_a/d eta = 0;
    non-trivial: d f_mu/d s != 0 (senses), d f_s/d a != 0 (acts on its own wall).
L2  Q != 0 in the living sector; Q != 0 also in the driven non-inferring sector (I = 0, flame-like);
    Q = 0 for the passive bilayer control (equilibrium).
L3  I != 0 is exact inference: Var(eta - m) = P (Riccati) and the error is orthogonal to every blanket
    and internal state (Cov(eta - m, s) = Cov(eta - m, a) = Cov(eta - m, mu) = 0).
    Negative control: a mis-tuned gain (0.5 K) gives Var > P and non-zero error correlations.
L4  Path-form variational free energy: excess F - (-ln p(blanket path)) = <KL(q || posterior)>.
    I != 0: excess = 0. I = 0 (belief stays at the prior): excess > 0. Mis-tuned gain: excess > 0.
L5  Self-maintenance: inference-guided repair reduces wall fluctuations Var(s) well below the passive
    value (g = 0), approaches the oracle bound (action using eta directly, which violates the blanket),
    and costs a non-zero maintenance effort <a^2> > 0 (free-energy use). Negative control: wrong-sign
    repair increases Var(s).
L6  Density vs path blanket (doc 15): at equal times Cov(mu, eta | s, a) != 0 (density blanket fails
    under circulation), while mu is a deterministic functional of the (s, a) path (path blanket exact).
L7  Correspondence: as the drive c -> 0, |Q|, K and <a^2> -> 0 continuously: the living sector
    collapses onto the equilibrium (Q = 0) branch.
L8  Simulation (Euler-Maruyama, 400 trajectories): empirical Var(eta - m), Var(s) with and without
    inference agree with the Lyapunov predictions within 5%.
"""
import numpy as np
from scipy.linalg import solve_continuous_lyapunov

alpha, D_eta = 1.0, 1.0
lam, D_s = 1.0, 0.05
tau_a = 0.05
c0 = 2.0
IE, IS, IA, IM = 0, 1, 2, 3


def riccati_P(c):
    if c == 0:
        return D_eta / alpha
    R = 2 * D_s
    # (c^2/R) P^2 + 2 alpha P - 2 D_eta = 0, positive root
    A = c**2 / R
    return (-2 * alpha + np.sqrt(4 * alpha**2 + 8 * A * D_eta)) / (2 * A)


def system(c=c0, g=None, Kfac=1.0, oracle=False):
    """Drift J, diffusion D and read-out vector r (m = r . x) for the closed loop."""
    g = c if g is None else g
    P = riccati_P(c)
    K = Kfac * P * c / (2 * D_s)
    r = np.zeros(4)
    r[IM], r[IS] = 1.0, K                              # m = mu + K s
    J = np.zeros((4, 4))
    J[IE, IE] = -alpha
    J[IS, IS], J[IS, IE], J[IS, IA] = -lam, c, 1.0
    J[IA, IA] = -1 / tau_a
    if oracle:
        J[IA, IE] = -g / tau_a                         # cheats: action sees eta directly
    else:
        J[IA] += -g / tau_a * r
    # internal flow: -(alpha + K c) m + K lam s - K a
    J[IM] += -(alpha + K * c) * r
    J[IM, IS] += K * lam
    J[IM, IA] += -K
    D = np.diag([D_eta, D_s, 0.0, 0.0])
    return J, D, r, P, K


def stationary(J, D):
    assert np.all(np.linalg.eigvals(J).real < 0), "closed loop not stable"
    S = solve_continuous_lyapunov(J, -2 * D)
    S = (S + S.T) / 2
    Q = D + J @ S
    assert np.allclose(Q, -Q.T, atol=1e-9), "Q not antisymmetric"
    return S, Q


def err_stats(S, r):
    e = np.zeros(4)
    e[IE] = 1.0
    e -= r                                             # eta - m
    var_e = e @ S @ e
    cov = {k: e @ S[:, i] for k, i in (("s", IS), ("a", IA), ("mu", IM))}
    return var_e, cov


out = []
pr = lambda *a: (print(*a), out.append(" ".join(str(x) for x in a)))

# L1 ---------------------------------------------------------------------------------------------
J, D, r, P, K = system()
z = lambda v: abs(v) < 1e-12
assert z(J[IM, IE]) and z(J[IE, IM]) and z(J[IS, IM]) and z(J[IA, IE]), "L1 sparse coupling failed"
assert abs(J[IM, IS]) > 1e-3 and abs(J[IS, IA]) > 1e-3, "L1 non-trivial blanket failed"
Jo, *_ = system(oracle=True)
assert abs(Jo[IA, IE]) > 1e-3                          # negative control: oracle breaks the blanket
pr(f"CHECK L1 blanket structure of the flow: f_mu indep of eta, f_eta indep of mu, f_s indep of mu, "
   f"f_a indep of eta; senses (df_mu/ds = {J[IM, IS]:.2f}) and repairs its own wall (df_s/da = 1); "
   f"oracle control violates it (df_a/deta = {Jo[IA, IE]:.0f}): OK")

# L2 ---------------------------------------------------------------------------------------------
S, Q = stationary(J, D)
qn = np.linalg.norm(Q)
J0, D0, *_ = system(g=0.0)                             # driven, no inference / action (flame-like)
J0[IM] = 0.0
J0[IM, IM] = -1.0                                      # internal states merely relax
S0, Q0 = stationary(J0, D0)
Jb, Db, *_ = system(c=0.0, g=0.0)                      # passive bilayer: no drive, no action
Sb, Qb = stationary(Jb, Db)
assert qn > 1e-2 and np.linalg.norm(Q0) > 1e-2 and np.linalg.norm(Qb) < 1e-10, "L2 failed"
pr(f"CHECK L2 circulation: living |Q| = {qn:.3f} != 0; driven non-inferring (I = 0) |Q| = "
   f"{np.linalg.norm(Q0):.3f} != 0; passive bilayer |Q| = {np.linalg.norm(Qb):.1e} (equilibrium): OK")

# L3 ---------------------------------------------------------------------------------------------
var_e, cov = err_stats(S, r)
Jm, Dm, rm, *_ = system(Kfac=0.5)
Sm, _ = stationary(Jm, Dm)
var_em, covm = err_stats(Sm, rm)
assert abs(var_e - P) < 1e-9 * max(1, P) and all(abs(v) < 1e-9 for v in cov.values()), "L3 failed"
assert var_em > P * 1.01 and max(abs(v) for v in covm.values()) > 1e-3, "L3 negative control failed"
pr(f"CHECK L3 exact inference (I != 0): Var(eta - m) = {var_e:.6f} = P = {P:.6f}; error orthogonal "
   f"to s, a, mu (max |cov| = {max(abs(v) for v in cov.values()):.1e}); mis-tuned gain 0.5K: Var = "
   f"{var_em:.4f} > P, max |cov| = {max(abs(v) for v in covm.values()):.3f}: OK")

# L4 ---------------------------------------------------------------------------------------------
# excess path free energy = <KL(N(m', P) || N(m, P))> = <(m' - m)^2> / (2P) = (Var(eta - m') - P) / (2P)
exc_inf = (var_e - P) / (2 * P)
exc_mis = (var_em - P) / (2 * P)
v0 = D_eta / alpha                                     # prior (no inference): q = N(0, v0)
exc_prior = 0.5 * (2 * v0 / P - 2 + np.log(P / v0))
assert abs(exc_inf) < 1e-9 and exc_mis > 1e-3 and exc_prior > 0.1, "L4 failed"
pr(f"CHECK L4 path-form variational free energy, excess over -ln p(blanket path): I != 0: "
   f"{exc_inf:.1e} (minimised); mis-tuned: {exc_mis:.4f}; I = 0 (prior only): {exc_prior:.3f}: OK")

# L5 ---------------------------------------------------------------------------------------------
var_s = S[IS, IS]
Jp, Dp, *_ = system(g=0.0)
Sp, _ = stationary(Jp, Dp)
Jo, Do, *_ = system(oracle=True)
So, _ = stationary(Jo, Do)
Jw, Dw, *_ = system(g=-0.05 * c0)                      # small, so the loop stays stable
Sw, _ = stationary(Jw, Dw)
effort = S[IA, IA]
assert So[IS, IS] < var_s < 0.5 * Sp[IS, IS] and effort > 0.1 and Sw[IS, IS] > Sp[IS, IS], "L5 failed"
pr(f"CHECK L5 self-maintenance: Var(s) passive {Sp[IS, IS]:.4f} -> with inference-guided repair "
   f"{var_s:.4f} (oracle bound {So[IS, IS]:.4f}); maintenance effort <a^2> = {effort:.3f} > 0; "
   f"wrong-sign repair {Sw[IS, IS]:.4f} > passive: OK")

# L6 ---------------------------------------------------------------------------------------------
b = [IS, IA]
def pcov(S, i, j):
    Sbb = S[np.ix_(b, b)]
    return S[i, j] - S[i, b] @ np.linalg.solve(Sbb, S[b, j])
pc = pcov(S, IM, IE)
assert abs(pc) > 1e-3, "L6 failed"
pr(f"CHECK L6 density blanket fails under circulation: Cov(mu, eta | s, a) = {pc:.4f} != 0; path "
   f"blanket exact (mu is a noise-free functional of the (s, a) path, by construction; doc 15 P1): OK")

# L7 ---------------------------------------------------------------------------------------------
rows = []
for c in (1e-3, 1e-2, 1e-1, 1.0):
    Jc, Dc, rc, Pc, Kc = system(c=c)
    Sc, Qc = stationary(Jc, Dc)
    rows.append((c, np.linalg.norm(Qc), Kc, Sc[IA, IA]))
qs, ks, es = zip(*[(q, k, e) for _, q, k, e in rows])
assert all(np.diff(qs) > 0) and all(np.diff(ks) > 0) and all(np.diff(es) > 0) and qs[0] < 1e-2 * qs[-1]
pr("CHECK L7 correspondence c -> 0: " + "; ".join(f"c={c:g}: |Q|={q:.1e}, K={k:.1e}, <a^2>={e:.1e}"
   for c, q, k, e in rows) + " -> equilibrium branch: OK")

# L8 ---------------------------------------------------------------------------------------------
rng = np.random.default_rng(1)
def simulate(J, D, r, N=400, dt=1e-3, T=40.0, burn=8.0):
    x = np.zeros((N, 4))
    amp = np.sqrt(2 * np.diag(D) * dt)
    n, nb = int(T / dt), int(burn / dt)
    se = ss = 0.0
    cnt = 0
    trace = []
    for k in range(n):
        x = x + dt * x @ J.T + amp * rng.standard_normal((N, 4))
        if k >= nb and k % 10 == 0:
            e = x[:, IE] - x @ r
            se += np.mean(e**2); ss += np.mean(x[:, IS]**2); cnt += 1
        if k % 20 == 0:
            trace.append((k * dt, x[0, IE], x[0] @ r, x[0, IS]))
    return se / cnt, ss / cnt, np.array(trace)

ve_sim, vs_sim, tr_live = simulate(J, D, r)
_, vs_pas, tr_pas = simulate(Jp, Dp, r)
ok = (abs(ve_sim / var_e - 1) < 0.05 and abs(vs_sim / var_s - 1) < 0.05 and abs(vs_pas / Sp[IS, IS] - 1) < 0.05)
assert ok, f"L8 failed {ve_sim} vs {var_e}, {vs_sim} vs {var_s}, {vs_pas} vs {Sp[IS, IS]}"
pr(f"CHECK L8 simulation (400 trajectories): Var(eta - m) {ve_sim:.4f} vs {var_e:.4f}; Var(s) living "
   f"{vs_sim:.4f} vs {var_s:.4f}; passive {vs_pas:.4f} vs {Sp[IS, IS]:.4f} (all within 5%): OK")

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(2, 1, figsize=(7, 5), sharex=True)
    sel = (tr_live[:, 0] > 10) & (tr_live[:, 0] < 20)
    ax[0].plot(tr_live[sel, 0], tr_live[sel, 1], color="0.6", lw=1, label=r"environment $\eta$")
    ax[0].plot(tr_live[sel, 0], tr_live[sel, 2], color="C0", lw=1.2, label=r"belief $m=\mu+Ks$")
    ax[0].legend(loc="upper right", fontsize=8); ax[0].set_ylabel("inference")
    ax[1].plot(tr_pas[sel, 0], tr_pas[sel, 3], color="0.6", lw=1, label="wall, passive")
    ax[1].plot(tr_live[sel, 0], tr_live[sel, 3], color="C0", lw=1.2, label="wall, self-maintained")
    ax[1].legend(loc="upper right", fontsize=8); ax[1].set_ylabel("wall state $s$"); ax[1].set_xlabel("time")
    fig.tight_layout(); fig.savefig("../results/living_sector_blanket.png", dpi=150)
    pr("figure written: ../results/living_sector_blanket.png")
except ImportError:
    pr("matplotlib not available: figure skipped")

print("ALL CHECKS PASSED")
