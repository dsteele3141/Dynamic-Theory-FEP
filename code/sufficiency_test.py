"""Sufficiency test: the operational signature of I != 0 (doc 49; Sec. VI test L1/N2; SI S8.6).

Run:  /usr/bin/python3 sufficiency_test.py > ../results/sufficiency_test.out.txt   (~1 min)

Criterion (measurable from outside, given recordings of eta, the boundary b = (s, a) and a candidate
internal state mu):
    informative:  I(eta_t ; mu_t) > 0
    sufficient:   I(eta_t ; b-history | mu_t, b_t) = 0       (the past of the boundary adds nothing)
A system with I != 0 has such a mu; a driven non-inferring system (flame-like) does not: its present
state leaves information about the environment in the boundary's past. Gaussian:
    I(eta ; H | A) = 1/2 ln[ Var(eta | A) / Var(eta | A, H) ].

SU1  Exact (linear model, doc 45; lagged covariances C(u) = e^{J u} Sigma): living I_suff = 0 (< 1e-9)
     with I(eta; mu) > 0. Negative controls: flame-like (no internal state; A = boundary now),
     living with mu ignored, and mis-tuned gain (0.25 K): I_suff > 0.
SU2  Limit: Q = 0 bilayer (c = 0) is trivially "sufficient" but uninformative, I(eta; boundary) = 0
     -- so sufficiency alone is not the test; informative AND sufficient is ("a rock" fails the first).
SU3  Estimator (what an experiment would do): linear regression on simulated time series (linear
     model) reproduces SU1: living ~0 (within sampling error), flame-like > 0 matching theory.
SU4  Matched passive filter (finding, 2026-10-04): a flame-like wall with lam = alpha + K c IS the
     optimal linear filter (s proportional to m), so it passes single-condition sufficiency exactly.
     It fails when the environment's correlation time changes at fixed disturbance size (alpha = 0.1,
     10 with Var(eta) = 1; at fixed D_eta the optimal rate barely moves at high SNR): the wall cannot
     retune; the living mu (gain re-optimised: adaptation, assumed) stays sufficient at every alpha.
     => the test is sufficiency ACROSS environmental regimes (prediction N2's "retuning").
SU5  Nonlinear model (doc 47, bistable environment, variational mu = (m, v)), two environment time
     clocks (k, D_eta) x 1 and x 4 (same p(eta), 4x shorter correlation time): living I_suff small but
     > 0 (variational, not exact) at both; the flame-like wall (lam fixed) is nearly sufficient at x1
     (near-match, cf. SU4) but not at x4. (Scaling k alone deepens the wells and degrades the Gaussian
     filter: a change of environment shape, not of time scale; not used.)
"""
import numpy as np
from scipy.linalg import expm, solve_continuous_lyapunov

IE, IS, IA, IM = 0, 1, 2, 3
alpha, D_eta, lam, D_s, tau_a, c0 = 1.0, 1.0, 1.0, 0.05, 0.05, 2.0
LAGS = np.arange(1, 11) * 0.2                          # history: boundary at t - 0.2 ... t - 2.0


def riccati_P(c, al=alpha, De=D_eta):
    if c == 0:
        return De / al
    A = c**2 / (2 * D_s)
    return (-2 * al + np.sqrt(4 * al**2 + 8 * A * De)) / (2 * A)


def system(c=c0, g=None, Kfac=1.0, al=None, lam_w=None, De=None):
    """Doc 45 closed loop (living_sector_blanket.py)."""
    g = c if g is None else g
    al = alpha if al is None else al
    De = D_eta if De is None else De
    lam_w = lam if lam_w is None else lam_w
    P = riccati_P(c, al, De)
    K = Kfac * P * c / (2 * D_s)
    r = np.zeros(4); r[IM], r[IS] = 1.0, K
    J = np.zeros((4, 4))
    J[IE, IE] = -al
    J[IS, IS], J[IS, IE], J[IS, IA] = -lam_w, c, 1.0
    J[IA, IA] = -1 / tau_a
    J[IA] += -g / tau_a * r
    J[IM] += -(al + K * c) * r
    J[IM, IS] += K * lam
    J[IM, IA] += -K
    return J, np.diag([De, D_s, 0.0, 0.0]), r


def cond_var(C, i, A):
    """Var(z_i | z_A) for a Gaussian with covariance C."""
    if not A:
        return C[i, i]
    CA = C[np.ix_(A, A)]; ci = C[i, A]
    return C[i, i] - ci @ np.linalg.lstsq(CA, ci, rcond=1e-12)[0]


def joint_cov(J, D):
    """Covariance of the stack [x_t, x_{t-l1}, ..., x_{t-ln}] (stationary)."""
    S = solve_continuous_lyapunov(J, -2 * D)
    times = np.concatenate([[0.0], -LAGS])
    n = J.shape[0]; T = len(times)
    C = np.zeros((n * T, n * T))
    for p, tp in enumerate(times):
        for q, tq in enumerate(times):
            u = tp - tq
            C[p*n:(p+1)*n, q*n:(q+1)*n] = expm(J * u) @ S if u >= 0 else (expm(J * -u) @ S).T
    return C


def info_terms(J, D, internal=True, boundary=(IS, IA)):
    """(I(eta; A), I_suff) with A = internal now + boundary now, H = boundary history."""
    C = joint_cov(J, D); n = J.shape[0]
    A = ([IM] if internal else []) + list(boundary)
    H = [k * n + b for k in range(1, len(LAGS) + 1) for b in boundary]
    v0, vA, vAH = C[IE, IE], cond_var(C, IE, A), cond_var(C, IE, A + H)
    return 0.5 * np.log(v0 / vA), 0.5 * np.log(vA / vAH)


# SU1 ------------------------------------------------------------------------------------------------
J, D, _ = system()
I_inf, I_suf = info_terms(J, D)
Jf, Df, _ = system(g=0.0)
_, I_flame = info_terms(Jf, Df, internal=False, boundary=(IS,))      # no internal state, no action
_, I_ignore = info_terms(J, D, internal=False)
Jm, Dm, _ = system(Kfac=0.25)
_, I_mis = info_terms(Jm, Dm)
assert abs(I_suf) < 1e-9 and I_inf > 0.5, f"SU1 failed {I_suf} {I_inf}"
assert min(I_flame, I_ignore, I_mis) > 1e-2, f"SU1 negative controls failed {I_flame} {I_ignore} {I_mis}"
print(f"CHECK SU1 exact sufficiency (linear): living I(eta;mu,b) {I_inf:.3f} nats, I_suff {I_suf:.1e}; "
      f"controls I_suff: flame-like {I_flame:.3f}, mu ignored {I_ignore:.3f}, mis-tuned gain {I_mis:.3f}: OK")

# SU2 ------------------------------------------------------------------------------------------------
Jb, Db, _ = system(c=0.0)
Jb[IS, IA] = 0.0                                        # bilayer: no pumps (doc 46 s4)
I_b_inf, I_b_suf = info_terms(Jb, Db, internal=False)
assert abs(I_b_inf) < 1e-9 and abs(I_b_suf) < 1e-9, "SU2 failed"
print(f"CHECK SU2 Q = 0 bilayer: I(eta; boundary) {I_b_inf:.1e}, I_suff {I_b_suf:.1e} -- sufficient but "
      f"uninformative, so 'informative AND sufficient' is the test: OK")


# SU3 ------------------------------------------------------------------------------------------------
def regress_I(eta, A, H):
    """Gaussian/linear estimate of I(eta ; H | A) from samples (rows = samples)."""
    def resid(X):
        X = np.column_stack([np.ones(len(eta)), X])
        beta = np.linalg.lstsq(X, eta, rcond=None)[0]
        return np.var(eta - X @ beta)
    return 0.5 * np.log(resid(A) / resid(np.column_stack([A, H])))


def lagged(rec, idx, sub_dt):
    """Build (now, history) design rows from recordings rec[time, var, traj]."""
    L = np.round(LAGS / sub_dt).astype(int); Lmax = L.max()
    now = rec[Lmax:]
    hist = np.concatenate([rec[Lmax - l:len(rec) - l][:, idx] for l in L], axis=1)
    flat = lambda z: z.transpose(0, 2, 1).reshape(-1, z.shape[1])
    return flat(now), flat(hist)


def sim_linear(J, D, N=200, T=60.0, dt=1e-3, burn=8.0, sub=50, seed=0):
    rng = np.random.default_rng(seed)
    x = np.zeros((4, N)); rec = []; sq = np.sqrt(2 * np.diag(D) * dt)[:, None]
    for k in range(int((T + burn) / dt)):
        x = x + J @ x * dt + sq * rng.standard_normal((4, N))
        if k * dt >= burn and k % sub == 0:
            rec.append(x.copy())
    return np.array(rec), sub * dt


rec, sdt = sim_linear(J, D)
now, hist = lagged(rec, [IS, IA], sdt)
e_live = regress_I(now[:, IE], now[:, [IM, IS, IA]], hist)
recf, _ = sim_linear(Jf, Df, seed=1)
nowf, histf = lagged(recf, [IS], sdt)
e_flame = regress_I(nowf[:, IE], nowf[:, [IS]], histf)
se = 0.5 * 20 / now.shape[0] * 5                        # generous bias/noise scale (dof / n)
assert abs(e_live) < max(se, 2e-3) and abs(e_flame / I_flame - 1) < 0.1, f"SU3 failed {e_live} {e_flame}"
print(f"CHECK SU3 estimator on simulated data (n = {now.shape[0]}): living I_suff {e_live:.4f} (theory 0), "
      f"flame-like {e_flame:.3f} (theory {I_flame:.3f}): OK")


# SU4 ------------------------------------------------------------------------------------------------
P1 = riccati_P(c0); lam_match = alpha + (P1 * c0 / (2 * D_s)) * c0      # optimal filter rate at alpha = 1
rows4 = []
for al in (0.1, 1.0, 10.0):                       # correlation time 1/al at fixed Var(eta) = 1 (De = al)
    Jf_, Df_, _ = system(g=0.0, al=al, lam_w=lam_match, De=al)
    _, If_ = info_terms(Jf_, Df_, internal=False, boundary=(IS,))
    Jl_, Dl_, _ = system(al=al, De=al)                              # living: gain re-optimised (adaptation)
    _, Il_ = info_terms(Jl_, Dl_)
    rows4.append((al, If_, Il_))
assert abs(rows4[1][1]) < 1e-9, f"SU4 matched filter not sufficient {rows4[1]}"
assert rows4[0][1] > 1e-2 and rows4[2][1] > 1e-2 and all(abs(r_[2]) < 1e-9 for r_ in rows4), f"SU4 failed {rows4}"
print(f"CHECK SU4 matched passive wall (lam = {lam_match:g} = optimal rate at alpha = 1): I_suff flame-like / living: "
      + "; ".join(f"alpha={a_:g}: {f_:.1e} / {l_:.1e}" for a_, f_, l_ in rows4)
      + " -- passes only at the matched alpha; living at all: OK")


# SU5 ------------------------------------------------------------------------------------------------
def sim_nonlinear(c=1.0, g=1.0, gam=1.0, N=32, T=120.0, dt=2e-3, burn=10.0, sub=25, seed=4):
    """Doc 47 model (bistable eta, variational mu = (m, v)); no grid filter."""
    k, De, lm, Ds, ta = gam, 0.25 * gam, 1.0, 0.2, 0.05     # gam: environment clock (same p(eta))
    R = 2 * Ds
    rng = np.random.default_rng(seed)
    eta = rng.choice([-1.0, 1.0], N); s = np.zeros(N); a = np.zeros(N); m = np.zeros(N); v = np.full(N, 0.8)
    rec = []
    for step in range(int((T + burn) / dt)):
        dWe, dWs = rng.standard_normal(N) * np.sqrt(dt), rng.standard_normal(N) * np.sqrt(dt)
        dy = c * eta * dt + np.sqrt(R) * dWs
        s = s + (-lm * s + c * eta + a) * dt + np.sqrt(R) * dWs
        a = a - (a + g * c * m) / ta * dt
        m_new = m - k * (m**3 + 3 * m * v - m) * dt + (c * v / R) * (dy - c * m * dt)
        v = np.maximum(v + (-2 * k * (3 * m**2 + 3 * v - 1) * v + 2 * De - c**2 * v**2 / R) * dt, 1e-6)
        m = m_new
        eta = eta - k * (eta**3 - eta) * dt + np.sqrt(2 * De) * dWe
        if step * dt >= burn and step % sub == 0:
            rec.append(np.stack([eta, s, a, m, v]))
    return np.array(rec), sub * dt


feat = lambda z: np.column_stack([z[:, 3], z[:, 3] * z[:, 4], z[:, 3]**3, z[:, IS], z[:, IA]])
rows5 = []
for kk, sd in ((1.0, 4), (4.0, 6)):                   # environment 4x faster, same disturbance
    recn, sdtn = sim_nonlinear(gam=kk, seed=sd)
    nown, histn = lagged(recn, [IS, IA], sdtn)
    n_inf = regress_I(nown[:, IE], np.zeros((len(nown), 0)), feat(nown))
    n_suf = regress_I(nown[:, IE], feat(nown), histn)
    recnf, _ = sim_nonlinear(g=0.0, gam=kk, seed=sd + 1)
    nownf, histnf = lagged(recnf, [IS], sdtn)
    n_flame = regress_I(nownf[:, IE], nownf[:, [IS]], histnf)
    rows5.append((kk, n_inf, n_suf, n_flame))
print("      SU5 rows (clock gam, I(eta;mu,b), living I_suff, flame-like I_suff):", [tuple(round(x, 4) for x in r_) for r_ in rows5])
(_, i1, s1, f1), (_, i4, s4, f4) = rows5
assert min(i1, i4) > 0.1 and 0 < max(s1, s4) < 0.01 and f4 > 3 * s4 and f4 > 3 * f1, f"SU5 failed {rows5}"
print(f"CHECK SU5 nonlinear (variational mu): living I_suff {s1:.4f} (x1), {s4:.4f} (x4 faster), small but > 0; "
      f"flame-like {f1:.4f} (x1, near-matched) -> {f4:.4f} (x4): OK")

print("ALL CHECKS PASSED")
