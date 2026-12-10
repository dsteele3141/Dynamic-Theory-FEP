"""Expected free energy for belief-based policies, and self-consistent preferences (doc 62).

Run:  /usr/bin/python3 efe_belief_policies.py > ../results/efe_belief_policies.out.txt

Doc 60 derived EFE from the path action for policies acting on the TRUE hidden state. Here the
policy acts on the BELIEF mu (Kalman-Bucy posterior mean) under partial observation, and the path
measure is the joint (x, mu) one. Ergodic (per unit time) form of doc 60, scalar, linear-Gaussian:

  dx  = (a x + u) dt + sigma dW1              sigma^2 = 2 Gamma kT (thermal channel, FDT)
  dy  = c x dt + sqrt(rho) dW2                 sensory channel (observation noise rho)
  dmu = (a mu + u) dt + K (dy - c mu dt),      K = c P / rho, P = posterior variance (Riccati)
  u   = -L mu                                  policy acts on the belief
  eps(x) = w x^2 / 2                           expected surprise rate (preferences N(0, 1/w))
  cost rate J(L) = E eps + E u^2/(2 sigma^2)   (2nd term = Girsanov KL rate = control dissipation/4kT)
  path free energy rate lambda = principal eigenvalue of -(L0 - eps), L0 the passive generator.

B1  Full information: min J = lambda exactly (= sigma^2 S/2, S the Riccati root); lambda checked
    independently as the ground-state eigenvalue of the tilted generator on a grid.
B2  Partial information: argmin_L J(L) = sigma^2 S for every observation noise rho (certainty
    equivalence: the belief-optimal policy is the full-information policy applied to mu), and
    min J = lambda + sigma^2 S^2 P / 2 exactly: the price of not knowing, a finite EFE excess over the
    path free energy even with full actuation. rho -> 0 recovers B1 (negative-control limit), and
    rho -> infinity recovers the passive cost w P_passive / 2.
B3  Monte Carlo of the joint (x, mu) diffusion reproduces J(L), its two parts, and Var x.
B4  No epistemic drive: P (and the information rate) is the same for every L; the ambiguity is
    policy-independent, so EFE = KL control on the belief (doc 60 E6, now under partial observation).
B5  Self-consistent preferences: require the controlled steady state to reproduce p~ = N(0, 1/w).
    Full information: the unique fixed point is w* = 2(1 + sqrt(1 + a^2))/sigma^2 in units where the
    surprise is counted per unit time (doc 60 limitation 3). Partial information: unique fixed point,
    and exactly w* < 1/P: preferences cannot be sharper than the posterior uncertainty.
"""
import numpy as np
from scipy.linalg import solve_continuous_lyapunov
from scipy.optimize import minimize_scalar, brentq
import os

rng = np.random.default_rng(62)
OUT = []


def log(s):
    print(s, flush=True)
    OUT.append(s)


a, sig2, c, w = -0.3, 1.0, 1.0, 2.0


def riccati_S(a, sig2, w):
    return (a + np.sqrt(a ** 2 + w * sig2)) / sig2


def riccati_P(a, sig2, c, rho):
    return rho * (a + np.sqrt(a ** 2 + c ** 2 * sig2 / rho)) / c ** 2


def joint_cov(L, rho, a=a, sig2=sig2, c=c):
    P = riccati_P(a, sig2, c, rho)
    K = c * P / rho
    A = np.array([[a, -L], [K * c, a - L - K * c]])
    D = np.diag([sig2, K ** 2 * rho])
    return solve_continuous_lyapunov(A, -D), P


def J_parts(L, rho, w=w):
    S_, P = joint_cov(L, rho)
    return 0.5 * w * S_[0, 0], L ** 2 * S_[1, 1] / (2 * sig2), S_, P


# ---------------------------------------------------------------- B1
S = riccati_S(a, sig2, w)
lam = 0.5 * sig2 * S
Lfull = sig2 * S
Acl = a - Lfull
Vx = sig2 / (2 * abs(Acl))
J_full = 0.5 * w * Vx + Lfull ** 2 * Vx / (2 * sig2)
# independent: ground state of -(L0 - eps) on a grid, L0 f = a x f' + sig2/2 f''
xg = np.linspace(-9, 9, 1201); h = xg[1] - xg[0]
n = len(xg)
M = np.zeros((n, n))
for i in range(1, n - 1):
    M[i, i - 1] = -(-a * xg[i] / (2 * h) + 0.5 * sig2 / h ** 2)
    M[i, i + 1] = -(a * xg[i] / (2 * h) + 0.5 * sig2 / h ** 2)
    M[i, i] = sig2 / h ** 2 + 0.5 * w * xg[i] ** 2
M = M[1:-1, 1:-1]
ev = np.linalg.eigvals(M)
lam_num = np.min(ev.real)
assert abs(J_full - lam) < 1e-12 and abs(lam_num - lam) < 2e-4, (J_full, lam, lam_num)
log("CHECK B1 full information: min cost rate J = E eps + KL rate = %.6f = path free energy rate "
    "lambda = sigma^2 S/2 = %.6f; lambda from the tilted generator's ground state on a grid %.6f: OK"
    % (J_full, lam, lam_num))

# ---------------------------------------------------------------- B2
rows = []
for rho in (1e-4, 0.1, 1.0, 10.0, 1e4):
    res = minimize_scalar(lambda L: sum(J_parts(L, rho)[:2]), bounds=(0.0, 5 * Lfull), method="bounded",
                          options={"xatol": 1e-10})
    P = riccati_P(a, sig2, c, rho)
    Jstar = lam + 0.5 * sig2 * S ** 2 * P
    Jce = sum(J_parts(Lfull, rho)[:2])
    rows.append((rho, res.x, P, res.fun, Jce, Jstar))
    assert abs(res.x - Lfull) < 1e-5 and abs(Jce - Jstar) < 1e-10 and res.fun <= Jce + 1e-12
Ppass = sig2 / (2 * abs(a))
assert abs(rows[0][3] - lam) < 0.01 and abs(rows[-1][5] - 0.5 * w * Ppass) / (0.5 * w * Ppass) < 0.01
assert abs(lam + 0.5 * sig2 * S ** 2 * Ppass - 0.5 * w * Ppass) < 1e-12     # exact rho -> inf limit
log("CHECK B2 partial information, policy u = -L mu: argmin L = sigma^2 S = %.6f for every rho "
    "(certainty equivalence); min J = lambda + sigma^2 S^2 P/2 exactly:" % Lfull)
for rho, Lx, P, Jm, Jce, Js in rows:
    log("    rho = %-7g P = %.4f  argmin L = %.6f  min J = %.6f  formula %.6f  excess over lambda %.4f"
        % (rho, P, Lx, Jm, Js, Js - lam))
log("  rho -> 0 recovers full information (excess -> 0); rho -> inf gives the passive cost w P_passive/2 = "
    "%.4f exactly: the price of not knowing is a finite EFE excess even with full actuation: OK"
    % (0.5 * w * Ppass))

# ---------------------------------------------------------------- B3
rho = 1.0
P = riccati_P(a, sig2, c, rho); K = c * P / rho
Np, dt, Tb, Tm = 20000, 0.002, 10.0, 30.0
x = rng.normal(size=Np) * 0.5; mu = np.zeros(Np)
acc_e = acc_k = acc_x = 0.0; cnt = 0
for nstep in range(int((Tb + Tm) / dt)):
    u = -Lfull * mu
    dW1 = rng.normal(size=Np) * np.sqrt(dt); dW2 = rng.normal(size=Np) * np.sqrt(dt)
    dy = c * x * dt + np.sqrt(rho) * dW2
    x_new = x + (a * x + u) * dt + np.sqrt(sig2) * dW1
    mu = mu + (a * mu + u) * dt + K * (dy - c * mu * dt)
    x = x_new
    if nstep * dt >= Tb and nstep % 10 == 0:
        acc_e += np.mean(0.5 * w * x ** 2); acc_k += np.mean(u ** 2) / (2 * sig2); acc_x += np.mean(x ** 2); cnt += 1
e_mc, k_mc, vx_mc = acc_e / cnt, acc_k / cnt, acc_x / cnt
e_an, k_an, S_an, _ = J_parts(Lfull, rho)
assert abs(e_mc - e_an) / e_an < 0.03 and abs(k_mc - k_an) / k_an < 0.03 and abs(vx_mc - S_an[0, 0]) / S_an[0, 0] < 0.03
log("CHECK B3 Monte Carlo of the joint (x, mu) diffusion (%d paths, rho = 1): E eps %.4f vs %.4f, KL rate "
    "%.4f vs %.4f, Var x %.4f vs %.4f: OK" % (Np, e_mc, e_an, k_mc, k_an, vx_mc, S_an[0, 0]))

# ---------------------------------------------------------------- B4
Ls = np.linspace(0, 3 * Lfull, 7)
Ps = [joint_cov(L, rho)[1] for L in Ls]
errvar = []
for L in Ls:
    S_, _ = joint_cov(L, rho)
    errvar.append(S_[0, 0] - 2 * S_[0, 1] + S_[1, 1])       # Var(x - mu)
assert np.ptp(Ps) == 0 and np.allclose(errvar, P, atol=1e-10)
info_rate = 0.5 * c ** 2 * P / rho                              # Duncan: I-rate of x-path from y-path
log("CHECK B4 no epistemic drive: posterior variance P = %.4f and Var(x - mu) = P for every gain L in "
    "[0, %.2f] (max dev %.1e); information rate c^2 P/(2 rho) = %.4f policy-independent, so ambiguity "
    "cannot rank policies: EFE = KL control on the belief: OK"
    % (P, Ls[-1], np.max(np.abs(np.array(errvar) - P)), info_rate))

# ---------------------------------------------------------------- B5
def var_x_opt(wv, rho=None):
    Sv = riccati_S(a, sig2, wv); Lv = sig2 * Sv
    if rho is None:
        return sig2 / (2 * abs(a - Lv))
    S_, _ = joint_cov(Lv, rho)
    return S_[0, 0]


wstar = 2 * (1 + np.sqrt(1 + a ** 2)) / sig2
f = lambda wv: wv * var_x_opt(wv) - 1
grid = np.logspace(-3, 3, 4000)
sgn = np.sign([f(v) for v in grid]); ncross = np.sum(sgn[1:] != sgn[:-1])
w_num = brentq(f, 1e-3, 1e3)
assert ncross == 1 and abs(w_num - wstar) < 1e-9
log("CHECK B5a self-consistent preferences, full information: the controlled steady state reproduces "
    "p~ = N(0, 1/w) at a unique w* = %.6f = 2(1 + sqrt(1 + a^2))/sigma^2 = %.6f: OK" % (w_num, wstar))
for rho in (0.1, 1.0, 10.0):
    P = riccati_P(a, sig2, c, rho)
    g = lambda wv: wv * var_x_opt(wv, rho) - 1
    sgn = np.sign([g(v) for v in grid]); nc = np.sum(sgn[1:] != sgn[:-1])
    ws = brentq(g, 1e-3, 1e3)
    assert nc == 1 and ws < 1 / P and ws < wstar
    log("CHECK B5b rho = %-4g unique fixed point w* = %.4f < 1/P = %.4f (preferences cannot be sharper than "
        "the posterior), and < full-information w* %.4f: OK" % (rho, ws, 1 / P, wstar))

log("ALL CHECKS PASSED")
res = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "efe_belief_policies.out.txt")
with open(res, "w") as fh:
    fh.write("\n".join(OUT) + "\n")
