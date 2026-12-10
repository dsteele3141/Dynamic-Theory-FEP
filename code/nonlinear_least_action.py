"""Free energy minimisation over paths vs least action, nonlinear case (doc 51; SI S8.1-S8.2).

Run:  /usr/bin/python3 nonlinear_least_action.py > ../results/nonlinear_least_action.out.txt

Model: the doc 47 environment and sensory channel in discrete time (Euler step dt), over a window of
n steps: eta_{t+1} = eta_t + f(eta_t) dt + N(0, 2 D_eta dt), dy_t = c eta_t dt + N(0, R dt),
eta_0 ~ stationary prior. f = -k(eta^3 - eta) (bistable) or the linear control f = -eta (OU).
  Action (negative log joint, Onsager-Machlup in discrete form):
    A[eta; y] = -ln p0(eta_0) + sum (eta_{t+1} - eta_t - f dt)^2 / (4 D_eta dt) + sum (dy_t - c eta_t dt)^2 / (2 R dt) + const.
  Least-action path = argmin A = the most probable (MAP) environment path given the sensory path.
  Variational free energy over paths: F[q] = E_q[A] - H[q] >= -ln p(y) (path surprisal), with q a
  Gaussian path density (Markov: bidiagonal-Cholesky precision); its Gaussian moments are analytic.
  Exact reference: grid forward-backward gives -ln p(y) and the exact posterior mean path.

LA1 Linear control (OU): min F = -ln p(y) (gap < 1e-4) and the free-energy path mean = least-action path
    = exact posterior mean (to 1e-4): free energy minimisation IS least action (cf. C1, doc 17).
LA2 Nonlinear (doc 47 noise, 12 windows): F* > -ln p(y) in every window (bound, gap = KL > 0); the
    free-energy path mean is close to the least-action path (median rms difference < 0.3 posterior sd)
    but not equal (> 1e-3): approximate least action.
LA3 Small-noise limit (D_eta, R scaled by eps = 1, 0.3, 0.1): the gap and the mean-vs-least-action
    distance (in posterior sd) fall monotonically: least action is recovered as the limit (Laplace).
LA4 NOTE only (demoted 2026-10-04: first run passed by a margin of 0.008, not robust): relation between
    the gap (KL, ambiguity) and the mean-vs-least-action distance across windows; reported, not asserted.
"""
import os
os.environ.setdefault("OMP_NUM_THREADS", "1"); os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
from multiprocessing import Pool
import numpy as np
from scipy.optimize import minimize

dt, n, c, k = 0.05, 40, 1.0, 1.0
D0, R0 = 0.25, 0.4                                      # doc 47: D_eta = 0.25, R = 2 D_s = 0.4


def model(kind, eps):
    De, R = D0 * eps, R0 * eps
    if kind == "lin":
        al, be, p2, p4 = 1 - dt, 0.0, 1 / (2 * De), 0.0
    else:
        al, be, p2, p4 = 1 + k * dt, k * dt, -k / (2 * De), k / (4 * De)
    return dict(De=De, R=R, al=al, be=be, p2=p2, p4=p4)


def simulate(M, rng):
    eta = np.empty(n + 1)
    x = rng.choice([-1.0, 1.0]) if M["be"] else rng.normal(0, np.sqrt(M["De"]))
    for _ in range(200):                                # burn in to the stationary prior
        x = M["al"] * x - M["be"] * x**3 + np.sqrt(2 * M["De"] * dt) * rng.standard_normal()
    eta[0] = x
    for t in range(n):
        eta[t + 1] = M["al"] * eta[t] - M["be"] * eta[t]**3 + np.sqrt(2 * M["De"] * dt) * rng.standard_normal()
    dy = c * eta[:-1] * dt + np.sqrt(M["R"] * dt) * rng.standard_normal(n)
    return eta, dy


def grid(M):
    h = 0.005 if M["De"] < 0.05 else 0.01
    return np.arange(-3, 3 + h / 2, h), h


def lnZ(M):
    x, h = grid(M)
    return np.log(np.sum(np.exp(-(M["p2"] * x**2 + M["p4"] * x**4))) * h)


def action(eta, dy, M, Z):
    """A[eta; y] = negative log joint density (all constants kept)."""
    u, w = eta[:-1], eta[1:]
    q2 = 2 * M["De"] * dt
    A = M["p2"] * eta[0]**2 + M["p4"] * eta[0]**4 + Z
    A += np.sum((w - M["al"] * u + M["be"] * u**3)**2) / (2 * q2) + n * 0.5 * np.log(2 * np.pi * q2)
    A += np.sum((dy - c * u * dt)**2) / (2 * M["R"] * dt) + n * 0.5 * np.log(2 * np.pi * M["R"] * dt)
    return A


def gauss_moments(mu, s):
    return (mu, mu**2 + s, mu**3 + 3 * mu * s, mu**4 + 6 * mu**2 * s + 3 * s**2,
            mu**6 + 15 * mu**4 * s + 45 * mu**2 * s**2 + 15 * s**3)


def unpack(p):
    m = p[:n + 1]
    B = np.diag(np.exp(p[n + 1:2 * n + 2])) + np.diag(p[2 * n + 2:], -1)
    return m, B


def free_energy(p, dy, M, Z):
    m, B = unpack(p)
    S = np.linalg.inv(B @ B.T)
    sv, cv = np.diag(S), np.diag(S, -1)
    mu, su, mw, sw = m[:-1], sv[:-1], m[1:], sv[1:]
    E1, E2, E3, E4, E6 = gauss_moments(mu, su)
    bb = cv / su
    Ewu = mw * E1 + cv
    Ewu3 = mw * E3 + bb * (E4 - mu * E3)
    al, be = M["al"], M["be"]
    Etrans = (mw**2 + sw) - 2 * (al * Ewu - be * Ewu3) + al**2 * E2 - 2 * al * be * E4 + be**2 * E6
    q2 = 2 * M["De"] * dt
    m0 = gauss_moments(m[0], sv[0])
    EA = M["p2"] * m0[1] + M["p4"] * m0[3] + Z
    EA += np.sum(Etrans) / (2 * q2) + n * 0.5 * np.log(2 * np.pi * q2)
    EA += np.sum((dy - c * mu * dt)**2 + (c * dt)**2 * su) / (2 * M["R"] * dt) + n * 0.5 * np.log(2 * np.pi * M["R"] * dt)
    H = 0.5 * (n + 1) * np.log(2 * np.pi * np.e) - np.sum(np.log(np.diag(B)))   # 0.5 ln det(2 pi e S)
    return EA - H


def exact(dy, M):
    """Grid forward-backward: -ln p(y) and the exact posterior mean path."""
    x, h = grid(M)
    q2 = 2 * M["De"] * dt
    K = np.exp(-(x[None, :] - (M["al"] * x - M["be"] * x**3)[:, None])**2 / (2 * q2)) / np.sqrt(2 * np.pi * q2) * h
    p0 = np.exp(-(M["p2"] * x**2 + M["p4"] * x**4)); p0 /= p0.sum()
    lik = np.exp(-(dy[:, None] - c * x[None, :] * dt)**2 / (2 * M["R"] * dt)) / np.sqrt(2 * np.pi * M["R"] * dt)
    fw = np.empty((n + 1, x.size)); logp = 0.0
    for t in range(n + 1):
        a = p0 if t == 0 else fw[t - 1] @ K
        if t < n:
            a = a * lik[t]
        z = a.sum(); logp += np.log(z); fw[t] = a / z          # filtered probabilities
    bw = np.ones(x.size); mean = np.empty(n + 1)
    mean[n] = fw[n] @ x
    for t in range(n - 1, -1, -1):
        bw = K @ (bw * (lik[t + 1] if t + 1 < n else 1.0)); bw /= bw.sum()
        post = fw[t] * bw; mean[t] = post @ x / post.sum()
    return -logp, mean


def solve(dy, M, Z, eta_init):
    p0 = np.concatenate([eta_init, np.full(n + 1, -0.5 * np.log(0.1)), np.zeros(n)])
    rf = minimize(free_energy, p0, args=(dy, M, Z), method="L-BFGS-B", options=dict(maxiter=20000, maxfun=10**7, ftol=1e-15, gtol=1e-9))
    m, B = unpack(rf.x)
    sd = np.sqrt(np.diag(np.linalg.inv(B @ B.T)))
    ra = minimize(action, m, args=(dy, M, Z), method="L-BFGS-B", options=dict(maxiter=20000, ftol=1e-15, gtol=1e-10))
    return rf.fun, m, sd, ra.x


def window(kind, eps=None, seed=None):
    if seed is None:
        kind, eps, seed = kind
    M = model(kind, eps); Z = lnZ(M)
    rng = np.random.default_rng(seed)
    eta, dy = simulate(M, rng)
    surpr, emean = exact(dy, M)
    F, m, sd, la = solve(dy, M, Z, emean)
    dist = np.sqrt(np.mean(((m - la) / sd)**2))
    return dict(gap=F - surpr, dist=dist, m=m, la=la, em=emean, sd=sd)


if __name__ == "__main__":
    # LA1
    r = window("lin", 1.0, 1)
    e1 = max(np.abs(r["m"] - r["la"]).max(), np.abs(r["m"] - r["em"]).max())
    assert abs(r["gap"]) < 1e-4 and e1 < 1e-4, f"LA1 failed gap {r['gap']} e {e1}"
    print(f"CHECK LA1 linear control (OU): min F - (-ln p(y)) = {r['gap']:.1e}; |free-energy mean - least-action path| "
          f"and |.. - exact posterior mean| <= {e1:.1e}: free energy minimisation IS least action: OK")
    # LA2 / LA4
    NW = 12
    with Pool(12) as pool:
        allw = pool.map(window, [("nl", e, 100 + s) for e in (1.0, 0.3, 0.1) for s in range(NW)])
    W = allw[:NW]
    gaps = np.array([w["gap"] for w in W]); dists = np.array([w["dist"] for w in W])
    assert np.all(gaps > 0) and np.median(dists) < 0.3 and dists.min() > 1e-3, f"LA2 failed {gaps} {dists}"
    print(f"CHECK LA2 nonlinear (doc 47 noise, 12 windows): F* > -ln p(y) in all (gap = KL: median {np.median(gaps):.3f}, "
          f"max {gaps.max():.3f} nats); rms(free-energy mean - least-action path)/posterior sd: median "
          f"{np.median(dists):.3f}, range {dists.min():.3f}-{dists.max():.3f}: approximate least action: OK")
    iw = int(np.argmax(gaps))
    print(f"NOTE  LA4 (not a check; weak): the most ambiguous window (largest gap {gaps[iw]:.3f}) has distance {dists[iw]:.3f} "
          f"; 75th percentile {np.quantile(dists, 0.75):.3f}; corr(gap, distance) = {np.corrcoef(gaps, dists)[0, 1]:.2f}")
    # LA3
    rows = []
    for eps in (1.0, 0.3, 0.1):
        Ws = allw[[1.0, 0.3, 0.1].index(eps) * NW:][:NW]
        rows.append((eps, np.median([w["gap"] for w in Ws]), np.median([w["dist"] for w in Ws])))
    g, d = [r_[1] for r_ in rows], [r_[2] for r_ in rows]
    assert g[0] > g[1] > g[2] and d[0] > d[1] > d[2], f"LA3 failed {rows}"
    print("CHECK LA3 small-noise limit: (eps, median gap, median distance/sd) = "
          + ", ".join(f"({e}, {a:.4f}, {b:.4f})" for e, a, b in rows)
          + ": both fall, least action recovered as noise -> 0: OK")
    print("ALL CHECKS PASSED")
