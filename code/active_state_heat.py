"""Heat of the active states, and the second law of the whole perception-action loop (doc 63).

Run:  /usr/bin/python3 active_state_heat.py > ../results/active_state_heat.out.txt

Model: doc 59 (state order eta, s, a, mu; dx = -A x dt + noise, covariance D dt, D diagonal):
  d eta = -theta eta dt + noise;  d s = (-lam s + c eta + a) dt + noise
  d a   = -rho (a + h mu) dt + noise   (force -(a + h mu), mobility rho, kT_a = n_a / rho)
  d mu  = -gamma k (mu - g s) dt + sqrt(2 gamma kT) dW
Every variable has its own bath (D diagonal: the system is multipartite).

For each variable i (f = -A x the drift, Dc = D/2 the diffusion matrix):
  sigma_i  = entropy produced in bath i = 2<f_i^2>/D_ii + <d_i f_i>   (= heat_i / kT_i)
  l_i      = information flow into i: d/dt I(x_i ; rest) under x_i's own dynamics
           = A_ii - D_ii (S^-1)_ii / 2                                    (Horowitz-Esposito)
  v        = local mean velocity (-A + Dc S^-1) x
H1  Local second law (an identity): sigma_i = l_i + <v_i^2>/Dc_ii, so sigma_i >= l_i for every
    variable; the flows sum to zero (sum_i l_i = tr A - tr(D S^-1)/2 = 0); sum_i sigma_i = the total
    entropy production <v^T Dc^-1 v> (independent formula).
H2  Doc 59's theorem holds for the ACTIVE state (target -h mu, rate rho, stiffness 1): for any Y
    containing a's parent mu,  q_a = rho (V_Y - kT_a) + lag_Y,  l_Y = rho (1 - kT_a / V_Y),
    gap rho (V_Y - kT_a)^2 / V_Y >= 0. l_Y checked independently by finite differences.
H3  The loop budget at doc 59's parameters, h = 1.5 (who learns, who pays); h = 0 control.
H4  2000 random stable parameter sets (h either sign): H1 and H2 exact; sign census of the flows.
H5  Monte Carlo (Stratonovich) heats of a and mu match the analytic values.
"""
import numpy as np
from scipy.linalg import solve_continuous_lyapunov
import os

rng = np.random.default_rng(63)
OUT = []
NAMES = ("eta", "s", "a", "mu")


def log(s):
    print(s, flush=True)
    OUT.append(s)


def model(theta, lam, c, rho, h, gamma, k, g, kT, n_eta=1.0, n_s=0.2, n_a=0.1):
    A = np.array([[theta, 0, 0, 0],
                  [-c, lam, -1, 0],
                  [0, 0, rho, rho * h],
                  [0, -gamma * k * g, 0, gamma * k]])
    D = 2 * np.diag([theta * n_eta, n_s, n_a, gamma * kT])
    return A, D


def budget(A, D):
    S = solve_continuous_lyapunov(A, D)
    Si = np.linalg.inv(S)
    sig = 2 * np.diag(A @ S @ A.T) / np.diag(D) - np.diag(A)
    l = np.diag(A) - 0.5 * np.diag(D) * np.diag(Si)
    Dc = D / 2
    M = -A + Dc @ Si
    loc = np.diag(M @ S @ M.T) / np.diag(Dc)
    tot = np.trace(M.T @ np.linalg.inv(Dc) @ M @ S)
    return S, sig, l, loc, tot


def active_theorem(S, rho, h, kTa, Y):
    C = S[2, Y]
    V = S[2, 2] - C @ np.linalg.solve(S[np.ix_(Y, Y)], C)
    mse = S[2, 2] + 2 * h * S[2, 3] + h ** 2 * S[3, 3]          # <(a + h mu)^2>
    q = rho * mse - rho * kTa
    fb = rho * (V - kTa)
    lag = rho * (mse - V)
    l = rho * (1 - kTa / V)
    return q, fb, lag, l, V


def l_numeric(S, A, D, i, Y, dt=1e-6):
    Am = np.zeros_like(A); Am[i] = A[i]
    Dm = np.zeros_like(D); Dm[i, i] = D[i, i]

    def I(S):
        C = S[i, Y]
        return 0.5 * np.log(S[i, i] / (S[i, i] - C @ np.linalg.solve(S[np.ix_(Y, Y)], C)))
    dS = -Am @ S - S @ Am.T + Dm
    return (I(S + dt * dS) - I(S - dt * dS)) / (2 * dt)


base = dict(theta=0.5, lam=1.0, c=1.0, rho=3.0, h=1.5, gamma=1.5, k=2.0, g=1.0, kT=1.0)
A, D = model(**base)
S, sig, l, loc, tot = budget(A, D)

# ---------------------------------------------------------------- H1
assert np.allclose(sig, l + loc, atol=1e-12) and abs(l.sum()) < 1e-12 and np.all(loc >= -1e-14)
assert abs(sig.sum() - tot) < 1e-12
log("CHECK H1 local second law sigma_i = l_i + <v_i^2>/Dc_ii (identity, err %.1e), so sigma_i >= l_i for each "
    "of eta, s, a, mu; information flows sum to zero (%.1e); sum of bath entropy productions %.6f = total "
    "<v Dc^-1 v> %.6f: OK" % (np.abs(sig - l - loc).max(), l.sum(), sig.sum(), tot))

# ---------------------------------------------------------------- H2
rho, h, kTa = base["rho"], base["h"], 0.1 / base["rho"]
rows = []
for Y, lab in (([3], "mu (a's parent)"), ([0, 1, 3], "all others")):
    q, fb, lag, la, V = active_theorem(S, rho, h, kTa, Y)
    ln = l_numeric(S, A, D, 2, Y)
    gap = fb - kTa * la
    assert abs(la - ln) < 1e-6 and lag >= -1e-12 and abs(q - fb - lag) < 1e-12
    assert abs(gap - rho * (V - kTa) ** 2 / V) < 1e-12 and gap >= 0
    rows.append((lab, V / kTa, q, fb, lag, kTa * la, ln, gap))
assert abs(rows[0][2] / kTa - sig[2]) < 1e-10
log("CHECK H2 doc 59's theorem for the ACTIVE state (heat q_a = %.4f, sigma_a = q_a/kT_a = %.4f):" % (rows[0][2], sig[2]))
for lab, r, q, fb, lag, kl, ln, gap in rows:
    log("    Y = %-16s V_Y/kT_a %.3f  FEP part %.4f  lag %.4f  kT_a l %.4f (finite diff %.4f)  gap %.4f"
        % (lab, r, fb, lag, kl, ln * kTa, gap))
log("  q_a >= rho(V_Y - kT_a) >= kT_a l_Y for both: the action pays at least kT_a x its learning rate about mu, "
    "with the same gap formula as perception: OK")

# ---------------------------------------------------------------- H3
_, sig0, l0, loc0, tot0 = budget(*model(**dict(base, h=0.0)))
Var_s, Var_s0 = S[1, 1], solve_continuous_lyapunov(*model(**dict(base, h=0.0)))[1, 1]
assert abs(sig0[2]) < 1e-12 and l0[2] <= 1e-12 and l[2] > 0 and l[3] < 0 and l[1] > 0 and l[0] < 0
log("CHECK H3 loop budget (entropy per unit time, k_B = 1):")
log("    %-4s %10s %10s %10s     | h = 0: %8s %8s" % ("var", "sigma_i", "l_i", "local", "sigma_i", "l_i"))
for i, nm in enumerate(NAMES):
    log("    %-4s %10.4f %10.4f %10.4f     |        %8.4f %8.4f" % (nm, sig[i], l[i], loc[i], sig0[i], l0[i]))
log("    total %9.4f %10.4f %10.4f     |        %8.4f        Var(s) %.3f vs %.3f without action"
    % (sig.sum(), l.sum(), loc.sum(), sig0.sum(), Var_s, Var_s0))
log("  a learns about mu (l_a > 0) and pays for it; s learns about eta and a; mu, read by a, LOSES information "
    "(l_mu < 0: its noise erases what a copied); eta only loses. h = 0: a produces no entropy: OK")

# ---------------------------------------------------------------- H4
nok = 0; errs = []; census = np.zeros((4, 2), int); a_pos = 0
while nok < 2000:
    p = dict(theta=rng.uniform(0.1, 3), lam=rng.uniform(0.1, 3), c=rng.uniform(-2, 2), rho=rng.uniform(0.2, 5),
             h=rng.uniform(-3, 3), gamma=rng.uniform(0.2, 3), k=rng.uniform(0.2, 3), g=rng.uniform(-2, 2),
             kT=rng.uniform(0.2, 2), n_eta=rng.uniform(0.1, 2), n_s=rng.uniform(0.05, 2), n_a=rng.uniform(0.05, 2))
    Ar, Dr = model(**p)
    if np.min(np.linalg.eigvals(Ar).real) <= 0.02:
        continue
    Sr, sr, lr, locr, totr = budget(Ar, Dr)
    kTar = p["n_a"] / p["rho"]
    e = [np.abs(sr - lr - locr).max(), abs(lr.sum()), abs(sr.sum() - totr)]
    for Y in ([3], [0, 1, 3]):
        q, fb, lag, la, V = active_theorem(Sr, p["rho"], p["h"], kTar, Y)
        e += [abs(q - fb - lag), abs(fb - kTar * la - p["rho"] * (V - kTar) ** 2 / V)]
        assert lag >= -1e-10 and fb - kTar * la >= -1e-10
    e.append(abs(active_theorem(Sr, p["rho"], p["h"], kTar, [3])[0] / kTar - sr[2]))
    assert np.all(locr >= -1e-10)
    errs.append(max(e))
    census[:, 0] += lr > 0; census[:, 1] += lr < 0
    nok += 1
assert max(errs) < 1e-8
log("CHECK H4 2000 random stable sets (h either sign, independent bath temperatures): local laws, zero flow "
    "sum, total EP and active-state theorem exact (max err %.1e); flow sign census (l > 0 / l < 0): %s: OK"
    % (max(errs), ", ".join("%s %d/%d" % (NAMES[i], census[i, 0], census[i, 1]) for i in range(4))))

# ---------------------------------------------------------------- H5
N, dt, nsteps, burn = 4000, 2e-3, 30000, 2000
x = rng.multivariate_normal(np.zeros(4), S, size=N)
sq = np.sqrt(np.diag(D) * dt)
ha = hm = 0.0
k, g = base["k"], base["g"]
for it in range(nsteps):
    xn = x - (x @ A.T) * dt + rng.normal(size=(N, 4)) * sq
    if it >= burn:
        mid = 0.5 * (x + xn)
        ha += -np.sum((mid[:, 2] + h * mid[:, 3]) * (xn[:, 2] - x[:, 2]))
        hm += -np.sum(k * (mid[:, 3] - g * mid[:, 1]) * (xn[:, 3] - x[:, 3]))
    x = xn
T = N * (nsteps - burn) * dt
qa_mc, qm_mc = ha / T, hm / T
qa, qm = sig[2] * kTa, sig[3] * base["kT"]
assert abs(qa_mc - qa) / qa < 0.05 and abs(qm_mc - qm) / qm < 0.05, (qa_mc, qa, qm_mc, qm)
log("CHECK H5 Monte Carlo heats (%d trajectories, Stratonovich): active %.4f vs %.4f, internal %.4f vs %.4f: OK"
    % (N, qa_mc, qa, qm_mc, qm))

log("ALL CHECKS PASSED")
res = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "active_state_heat.out.txt")
with open(res, "w") as fh:
    fh.write("\n".join(OUT) + "\n")
