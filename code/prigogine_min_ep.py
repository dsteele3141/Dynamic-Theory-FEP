"""Prigogine's minimum entropy production: where it holds and where it fails (doc 26; roadmap P5).

Run:  /usr/bin/python3 prigogine_min_ep.py > ../results/prigogine_min_ep.out.txt

PR1  Linear Onsager regime, SYMMETRIC coefficients: entropy production sigma = X^T L X with
     some forces fixed and the rest free; minimising sigma over the free forces gives exactly
     the stationary state (free fluxes J = L X vanish).
PR2  With an ANTISYMMETRIC part A in the Onsager matrix (L = S + A): sigma = X^T S X does not
     see A, but the stationary condition J_free = 0 does, so the minimiser differs from the
     stationary state by an amount that grows with A (and is zero at A = 0).
PR3  Driven 4-state ring (master equation, random energies and rate prefactors, cycle force
     eps): the distribution minimising the Schnakenberg entropy production agrees with the
     TRUE stationary distribution to FIRST order: ||p_minEP - p_ss|| = O(eps^2) while
     ||p_ss - p_eq|| = O(eps) (Klein-Meijer).
PR4  Far from equilibrium the true steady state produces MORE entropy than the minimum, by a
     relative excess that rises monotonically with driving (0 at eps -> 0; >20% at eps = 20):
     minimum entropy production FAILS. (The distance |p_min - p_ss| is also printed but is
     path-dependent and not monotone, so it is not used as the criterion.)
N1   At eps = 0: p_ss = p_minEP = p_eq (Boltzmann) and sigma = 0.
"""
import numpy as np
from scipy.optimize import minimize
from scipy.linalg import null_space

rng = np.random.default_rng(20261003)

# ------------------------------------------------------------------ PR1 / PR2
for trial in range(20):
    n, nfix = 5, 2
    R = rng.normal(size=(n, n)); S = R @ R.T + n * np.eye(n)       # symmetric positive definite
    W = rng.normal(size=(n, n)); A0 = W - W.T
    Xfix = rng.normal(size=nfix)
    fr, fx = slice(nfix, n), slice(0, nfix)
    # minimiser of sigma = X^T S X over the free forces
    Xfree_min = -np.linalg.solve(S[fr, fr], S[fr, fx] @ Xfix)
    for scale in (0.0, 0.5, 2.0):
        L = S + scale * A0
        Xfree_ss = -np.linalg.solve(L[fr, fr], L[fr, fx] @ Xfix)    # stationary: J_free = 0
        gap = np.linalg.norm(Xfree_ss - Xfree_min)
        if scale == 0.0:
            assert gap < 1e-10, "PR1 failed: symmetric L, minimiser != stationary state"
        else:
            assert gap > 1e-4, "PR2 failed: antisymmetric part did not separate them"
        if scale == 2.0:
            assert gap > gap_half, "PR2 failed: gap does not grow with A"
        if scale == 0.5:
            gap_half = gap
print("CHECK PR1 symmetric Onsager coefficients: min entropy production = stationary state exactly: OK")
print("CHECK PR2 antisymmetric part: minimiser != stationary state, gap grows with it: OK")

# ------------------------------------------------------------------ ring master equation
N = 4
E = rng.normal(size=N) * 0.8                 # state energies (kT = 1)
kap = rng.uniform(0.5, 2.0, size=N)          # symmetric rate prefactors per link i <-> i+1


def rates(eps):
    """Forward (i -> i+1) and backward rates on each link, cycle force eps spread evenly."""
    f = eps / N
    dE = np.roll(E, -1) - E                  # E_{i+1} - E_i
    wf = kap * np.exp(-dE / 2 + f / 2)
    wb = kap * np.exp(dE / 2 - f / 2)
    return wf, wb


def generator(eps):
    wf, wb = rates(eps)
    G = np.zeros((N, N))
    for i in range(N):
        j = (i + 1) % N
        G[j, i] += wf[i]; G[i, i] -= wf[i]
        G[i, j] += wb[i]; G[j, j] -= wb[i]
    return G


def p_stationary(eps):
    v = null_space(generator(eps))[:, 0]
    return v / v.sum()


def sigma(p, eps):
    wf, wb = rates(eps)
    a = wf * p; b = wb * np.roll(p, -1)
    return np.sum((a - b) * np.log(a / b))


def p_min_ep(eps, p0):
    obj = lambda th: sigma(np.exp(th - th.max()) / np.exp(th - th.max()).sum(), eps) / max(eps, 1e-3)**2
    res = minimize(obj, np.log(p0), method="BFGS", options={"gtol": 1e-13, "maxiter": 20000})
    th = res.x
    return np.exp(th - th.max()) / np.exp(th - th.max()).sum()


p_eq = np.exp(-E) / np.exp(-E).sum()
# N1
assert np.allclose(p_stationary(0.0), p_eq, atol=1e-12) and abs(sigma(p_eq, 0.0)) < 1e-14, "N1 failed"
print("CHECK N1 eps = 0: stationary = Boltzmann, entropy production = 0: OK")

eps_list = [0.02, 0.04, 0.08, 0.16]
d_min, d_eq = [], []
for eps in eps_list:
    pss = p_stationary(eps)
    pmin = p_min_ep(eps, pss)
    d_min.append(np.linalg.norm(pmin - pss)); d_eq.append(np.linalg.norm(pss - p_eq))
slope_min = np.polyfit(np.log(eps_list), np.log(d_min), 1)[0]
slope_eq = np.polyfit(np.log(eps_list), np.log(d_eq), 1)[0]
print("      eps:            " + "  ".join(f"{e:9.3f}" for e in eps_list))
print("      |p_ss - p_eq|:  " + "  ".join(f"{d:9.2e}" for d in d_eq))
print("      |p_minEP - p_ss|:" + "  ".join(f"{d:9.2e}" for d in d_min))
assert abs(slope_eq - 1) < 0.1, f"PR3 failed: |p_ss - p_eq| slope {slope_eq} (expected 1)"
assert abs(slope_min - 2) < 0.2, f"PR3 failed: |p_minEP - p_ss| slope {slope_min} (expected 2)"
print(f"CHECK PR3 near equilibrium: departure from equilibrium ~ eps^{slope_eq:.2f}, "
      f"min-EP error ~ eps^{slope_min:.2f}: valid to first order: OK")

eps_far = [0.02, 0.5, 1.0, 2.0, 4.0, 8.0, 12.0, 20.0]
excess, dist_ratio = [], []
for eps in eps_far:
    pss = p_stationary(eps)
    pmin = p_min_ep(eps, pss)
    excess.append(sigma(pss, eps) / sigma(pmin, eps) - 1)          # extra entropy produced by the true steady state
    dist_ratio.append(np.linalg.norm(pmin - pss) / np.linalg.norm(pss - p_eq))
print("      eps:                         " + "  ".join(f"{e:7.2f}" for e in eps_far))
print("      sigma(p_ss)/sigma_min - 1:   " + "  ".join(f"{x:7.1e}" for x in excess))
print("      |p_min - p_ss|/|p_ss - p_eq|:" + "  ".join(f"{x:7.3f}" for x in dist_ratio)
      + "   (distance measure: path-dependent, not monotone)")
assert all(excess[i] < excess[i + 1] for i in range(len(excess) - 1)), "PR4 failed: excess not monotone"
assert excess[0] < 1e-5 and excess[-1] > 0.2, "PR4 failed: excess not small near / large far from equilibrium"
print(f"CHECK PR4 far from equilibrium: the true steady state produces {100*excess[-1]:.0f}% more entropy than the "
      f"minimum at eps = 20 (vs {excess[0]:.0e} at eps = 0.02), rising monotonically: min entropy production fails: OK")
print("ALL CHECKS PASSED")
