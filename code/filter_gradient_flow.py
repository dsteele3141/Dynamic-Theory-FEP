"""Is the exact nonlinear filter a gradient flow of F on density space? (spine row 4, doc 65)

Run:  /usr/bin/python3 filter_gradient_flow.py   (writes ../results/filter_gradient_flow.out.txt)

Doc 64: the finite-dimensional (Laplace) F-descent fails nonlinearly. Here mu is the WHOLE density q.
The exact filter = prediction (Fokker-Planck) o correction (Bayes). Claims tested:

G1  Variational: for ANY likelihood, F[q] = KL(q||prior) - E_q ln lik satisfies F[q] - F[post] = KL(q||post)
    exactly, with F[post] = -ln Z. The posterior is the unique global minimiser of F over densities.
G2  Correction = Fisher-Rao gradient flow of F:  d ln q/dtau = -(phi - E_q phi),  phi = dF/dq = ln(q/prior) - ln lik.
    Closed form: ln q_tau = e^-tau ln q_0 + (1 - e^-tau) ln post + c.  From the prior it runs along the
    tempering path prior * lik^beta, beta = 1 - e^-tau. dF/dtau = -Var_q(phi) (strict descent).
G3  Bayes in finite time: the Fisher-Rao gradient flow of E_q[ln lik] (replicator) for unit time is exact Bayes.
G4  Wasserstein (W2) gradient flow of F (Fokker-Planck towards post) also descends F, dF/dtau = -relative Fisher
    information, and converges to post; contrast: the best Gaussian (Laplace/VB family) has a F gap = min KL > 0.
G5  Full nonlinear filter (double well): replacing every Bayes step by the FR F-flow reproduces the exact filter;
    a finite relaxation time tau per observation gives a tempered (under-confident) filter, departure measured.
G6  Prediction step geometry (2-D OU, NESS with circulation Q): d KL(q||p_ss)/dt = -E[grad ln(q/p_ss)' D grad ln(q/p_ss)]
    exactly for any Q; the solenoidal part contributes exactly zero to dKL/dt but changes the path. So prediction is a
    W2 gradient flow of KL plus a KL-neutral circulation: a pure gradient flow only when Q = 0 (detailed balance).
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.linalg import expm
from scipy.optimize import minimize
import os, time

rng = np.random.default_rng(65)
OUT = []
t0 = time.time()


def log(s):
    print(s, flush=True)
    OUT.append(s)


def check(name, cond, detail=""):
    log("CHECK %-62s : %s  %s" % (name, "OK" if cond else "FAIL", detail))
    assert cond, name


# ---------------------------------------------------------------- grid helpers
L, N = 2.6, 801
x = np.linspace(-L, L, N); h = x[1] - x[0]
I = lambda f: f.sum() * h
norm = lambda q: q / I(q)
sig = 0.8
U = -x ** 2 + 0.5 * x ** 4                     # double well, drift 2(x - x^3) = -U'
prior = norm(np.exp(-2 * U / sig ** 2))

LIKS = {"linear sensor h=x, y=0.1, r=0.5": -(0.1 - x) ** 2 / (2 * 0.5),
        "nonlinear sensor h=x^2, y=1.0, r=0.1": -(1.0 - x ** 2) ** 2 / (2 * 0.1)}


def F(q, p0, ell):
    q = np.maximum(q, 1e-300)
    return I(q * (np.log(q) - np.log(p0))) - I(q * ell)


def KL(q, p):
    q = np.maximum(q, 1e-300)
    return I(q * (np.log(q) - np.log(p)))


def fr_flow(u0, lnp0, ell, tau, dt=0.02, record=False):
    """Fisher-Rao gradient flow of F in log space, RK4. u = ln q."""
    def rhs(u):
        q = np.exp(u); phi = u - lnp0 - ell
        return -(phi - I(q * phi) / I(q))
    u = u0.copy(); Fs = []
    for _ in range(int(round(tau / dt))):
        if record:
            q = np.exp(u); phi = u - lnp0 - ell
            Fs.append((F(q, np.exp(lnp0), ell), -(I(q * phi ** 2) - I(q * phi) ** 2)))
        k1 = rhs(u); k2 = rhs(u + dt / 2 * k1); k3 = rhs(u + dt / 2 * k2); k4 = rhs(u + dt * k3)
        u = u + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    return (u, Fs) if record else u


def bern(z):
    z = np.asarray(z, float); out = np.ones_like(z); m = np.abs(z) > 1e-10
    out[m] = z[m] / np.expm1(z[m]); return out


# ================================================================ G1
log("=== G1  posterior = unique global minimiser of F over densities")
for name, ell in LIKS.items():
    Z = I(prior * np.exp(ell)); post = prior * np.exp(ell) / Z
    e1 = abs(F(post, prior, ell) + np.log(Z))
    worst = 0.0; minkl = np.inf
    for _ in range(300):
        q = norm(np.exp(rng.normal(size=N).cumsum() * 0.15 + np.log(post) * rng.uniform(0, 1.2)))
        worst = max(worst, abs(F(q, prior, ell) - F(post, prior, ell) - KL(q, post)))
        minkl = min(minkl, KL(q, post))
    log("  %s:  -ln Z = %.6f, F[post] = %.6f" % (name, -np.log(Z), F(post, prior, ell)))
    check("G1 F[post] = -ln Z  (%s)" % name[:24], e1 < 1e-10, "err %.1e" % e1)
    check("G1 F[q]-F[post] = KL(q||post), 300 random q (%s)" % name[:12], worst < 1e-10,
          "max err %.1e, min gap %.3g > 0" % (worst, minkl))

# ================================================================ G2, G3
log("=== G2  Fisher-Rao gradient flow of F;  G3  replicator of E ln lik for unit time = Bayes")
for name, ell in LIKS.items():
    lnp0 = np.log(prior); Z = I(prior * np.exp(ell)); post = prior * np.exp(ell) / Z
    u, Fs = fr_flow(lnp0, lnp0, ell, 14.0, dt=0.005, record=True)
    Fv = np.array([a for a, _ in Fs]); dFp = np.array([b for _, b in Fs])
    mono = np.all(np.diff(Fv) < 1e-14)
    # per-step: Delta F vs trapezoid of the predicted rate -Var_q(phi)
    err_rate = np.max(np.abs(np.diff(Fv) - 0.0025 * (dFp[:-1] + dFp[1:]))) / np.max(np.abs(0.005 * dFp))
    # closed form along the way
    errs = []
    for tau in (0.5, 1.0, 3.0):
        ut = fr_flow(lnp0, lnp0, ell, tau, dt=0.005)
        beta = 1 - np.exp(-tau); qc = norm(prior * np.exp(beta * ell))
        errs.append(np.max(np.abs(np.exp(ut) - qc)) / qc.max())
    # from a random start
    q0 = norm(np.exp(rng.normal(size=N).cumsum() * 0.1)); u0 = np.log(q0)
    qc = norm(np.exp(np.exp(-2.0) * u0 + (1 - np.exp(-2.0)) * np.log(post)))
    er = [np.max(np.abs(np.exp(fr_flow(u0, lnp0, ell, 2.0, dt=d)) - qc)) / qc.max() for d in (0.004, 0.002)]
    err_rand, order = er[1], np.log2(er[0] / er[1])
    kl_end = KL(np.exp(u), post)
    log("  %s: F(tau=0) = %.5f -> F(14) = %.8f, -ln Z = %.8f; KL(q_14||post) = %.1e"
        % (name, Fv[0], F(np.exp(u), prior, ell), -np.log(Z), kl_end))
    check("G2 F strictly decreasing along FR flow (%s)" % name[:12], mono)
    check("G2 dF/dtau = -Var_q(dF/dq)  (%s)" % name[:12], err_rate < 1e-3, "rel err %.1e" % err_rate)
    check("G2 path = tempering prior*lik^(1-e^-tau), tau=.5,1,3 (%s)" % name[:12], max(errs) < 1e-8,
          "max rel err %.1e" % max(errs))
    check("G2 closed form from random start (%s)" % name[:12], err_rand < 1e-6 and order > 3.5,
          "rel err %.1e, observed order %.2f (RK4 = 4: error is integration, not model)" % (err_rand, order))
    check("G2 converges to exact posterior (%s)" % name[:12], kl_end < 1e-9)

    # G3 replicator of E ln lik, unit time
    uu = lnp0.copy(); dt = 0.01
    rep = lambda u: ell - I(np.exp(u) * ell) / I(np.exp(u))
    for _ in range(100):
        k1 = rep(uu); k2 = rep(uu + dt / 2 * k1); k3 = rep(uu + dt / 2 * k2); k4 = rep(uu + dt * k3)
        uu = uu + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
    e3 = np.max(np.abs(np.exp(uu) - post)) / post.max()
    check("G3 FR flow of E ln lik for tau=1 = exact Bayes (%s)" % name[:12], e3 < 1e-9, "rel err %.1e" % e3)

# ================================================================ G4
log("=== G4  Wasserstein gradient flow of F; best Gaussian has a F gap")
for name, ell in LIKS.items():
    Z = I(prior * np.exp(ell)); post = prior * np.exp(ell) / Z
    V = -np.log(post)
    dV = np.diff(V)
    # SG generator for dq/dtau = d/dx (dq/dx + q V'):  J_{i+1/2} = -(B(-dV) q_{i+1} - B(dV) q_i)/h
    a = bern(dV) / h ** 2; c = bern(-dV) / h ** 2            # flux coefficients (steady state q_{i+1}/q_i = e^-dV)
    i = np.arange(N - 1)
    M = sp.lil_matrix((N, N))
    M[i, i] -= a; M[i, i + 1] += c; M[i + 1, i] += a; M[i + 1, i + 1] -= c
    M = M.tocsc()
    dtau = 2e-4; T = 30.0
    A = (sp.identity(N, format="csc") - dtau * M); lu = spla.splu(A)
    q = prior.copy(); Fv = [F(q, prior, ell)]; rate_err = []; tt = 0.0
    nst = int(T / dtau); checkpoints = set(np.unique(np.geomspace(1, nst, 60).astype(int)))
    for k in range(1, nst + 1):
        qn = lu.solve(q)
        if k in checkpoints and k < nst // 4:
            dF = (F(qn, prior, ell) - F(q, prior, ell)) / dtau
            w = q / post                                              # relative density
            lm = np.where(np.abs(np.diff(np.log(w))) > 1e-12,
                          (q[1:] - q[:-1]) / (np.log(q[1:]) - np.log(q[:-1]) + 1e-300), 0.5 * (q[1:] + q[:-1]))
            lm = np.where(np.abs(np.log(q[1:]) - np.log(q[:-1])) > 1e-12, lm, 0.5 * (q[1:] + q[:-1]))
            fish = np.sum(lm * (np.diff(np.log(w)) / h) ** 2) * h
            if fish > 1e-3:
                rate_err.append(abs(dF + fish) / fish)
        if k % 500 == 0:
            Fv.append(F(qn, prior, ell))
        q = qn
    Fv.append(F(q, prior, ell))
    kl_end = KL(q, post)
    log("  %s: F %.5f -> %.6f (-ln Z %.6f), KL(q_T||post) = %.1e, Fisher-dissipation rel err (median) %.2e"
        % (name, Fv[0], Fv[-1], -np.log(Z), kl_end, np.median(rate_err)))
    check("G4 F decreasing along W2 flow (%s)" % name[:12], np.all(np.diff(Fv) < 1e-12))
    check("G4 dF/dtau = -relative Fisher information (%s)" % name[:12], np.median(rate_err) < 2e-2,
          "median rel err %.1e (time-step + grid)" % np.median(rate_err))
    check("G4 W2 flow converges to posterior (%s)" % name[:12], kl_end < 1e-6, "KL %.1e" % kl_end)

    # best Gaussian (full VB, not just Laplace) by direct minimisation of F
    def Fg(p):
        m, ls = p; g = np.exp(-(x - m) ** 2 / (2 * np.exp(2 * ls))); g = g / I(g)
        return F(g, prior, ell)
    best = min((minimize(Fg, [m0, np.log(0.4)], method="Nelder-Mead",
                         options=dict(xatol=1e-8, fatol=1e-12, maxiter=4000)) for m0 in (-1.0, 0.0, 1.0)),
               key=lambda r: r.fun)
    gap = best.fun + np.log(Z)
    log("  best Gaussian: m = %.3f, s = %.3f, F gap = min KL(N||post) = %.4f nats" % (best.x[0], np.exp(best.x[1]), gap))
    check("G4 Gaussian family cannot reach F_min (%s)" % name[:12], gap > 1e-2, "gap %.3f nats" % gap)
    if "nonlinear" in name:
        check("G4 symmetric bimodal posterior: Gaussian gap ~ ln 2", abs(gap - np.log(2)) < 0.1, "%.3f vs %.3f" % (gap, np.log(2)))

# ================================================================ G5
log("=== G5  full nonlinear filter: Bayes steps replaced by the FR F-flow")
xs = np.linspace(-2.6, 2.6, 241); hs = xs[1] - xs[0]
f = lambda z: 2 * (z - z ** 3)
sg2 = 1.0; rho = 0.5; Dt = 0.02; nsteps = 3000; sub = 10
xf = 0.5 * (xs[1:] + xs[:-1]); D = sg2 / 2; Pe = f(xf) * hs / D
a = D / hs * bern(-Pe); c = -D / hs * bern(Pe)
A = np.zeros((len(xs), len(xs))); j = np.arange(len(xs) - 1)
A[j, j] -= a / hs; A[j, j + 1] -= c / hs; A[j + 1, j] += a / hs; A[j + 1, j + 1] += c / hs
P = expm(A * Dt)
r = np.random.default_rng(5)
ntr = 6
TAUS = [0.25, 0.5, 1.0, 2.0, 4.0, 12.0]


def run_filters():
    se = {k: 0.0 for k in ["exact"] + TAUS}; maxdiff = 0.0; cnt = 0
    for tr in range(ntr):
        xt = r.choice([-1.0, 1.0])
        qs = {k: np.full(len(xs), 1 / (len(xs) * hs)) for k in se}
        for it in range(nsteps):
            for _ in range(sub):
                xt = xt + f(xt) * Dt / sub + np.sqrt(sg2 * Dt / sub) * r.normal()
            z = xt + np.sqrt(rho / Dt) * r.normal()
            ell = -(z - xs) ** 2 * Dt / (2 * rho)
            for k in se:
                pr = np.maximum(P @ qs[k], 1e-300)
                if k == "exact":
                    qn = pr * np.exp(ell)
                else:
                    lp = np.log(pr); u = fr_flow(lp, lp, ell, k, dt=0.05 if k > 2 else 0.025)
                    qn = np.exp(u)
                qs[k] = qn / (qn.sum() * hs)
            if it >= 250:
                mse = lambda q: ((q * xs).sum() * hs - xt) ** 2
                for k in se:
                    se[k] += mse(qs[k])
                maxdiff = max(maxdiff, np.max(np.abs(qs[12.0] - qs["exact"])) / qs["exact"].max())
                cnt += 1
    return {k: v / cnt for k, v in se.items()}, maxdiff


mses, md = run_filters()
log("  double well dx = 2(x-x^3)dt + dW, dy = x dt + sqrt(0.5) dV; %d trajectories x %d steps" % (ntr, nsteps))
log("  exact Bayes filter MSE %.4f" % mses["exact"])
for k in TAUS:
    log("  FR F-flow, relaxation tau = %5.2f per step (beta = %.4f): MSE %.4f  (excess %+.1f%%)"
        % (k, 1 - np.exp(-k), mses[k], 100 * (mses[k] / mses["exact"] - 1)))
check("G5 FR F-flow (tau=12) reproduces exact filter densities", md < 1e-4, "max rel density diff %.1e" % md)
check("G5 FR F-flow (tau=12) MSE = exact MSE", abs(mses[12.0] / mses["exact"] - 1) < 1e-3)
check("G5 finite tau: tempered filter, excess MSE falls as tau grows",
      mses[0.25] > mses[1.0] > mses["exact"] * (1 - 1e-6) and mses[0.25] > mses[4.0])

# ================================================================ G6
log("=== G6  prediction step geometry: W2 gradient flow of KL + KL-neutral circulation")


def moments_rhs(m, S, B, Dm):
    return -B @ m, -B @ S - S @ B.T + 2 * Dm


def kl_gauss(m, S, Sig):
    Si = np.linalg.inv(Sig)
    return 0.5 * (np.trace(Si @ S) + m @ Si @ m - len(m) - np.log(np.linalg.det(Si @ S)))


worst_id = worst_q = 0.0
for trial in range(500):
    Lc = rng.normal(size=(2, 2)); Sig = Lc @ Lc.T + 0.3 * np.eye(2)
    Ld = rng.normal(size=(2, 2)); Dm = Ld @ Ld.T + 0.2 * np.eye(2)
    qv = rng.normal() * 2; Q = qv * np.array([[0, 1.0], [-1.0, 0]])
    Si = np.linalg.inv(Sig); B = (Dm + Q) @ Si
    m = rng.normal(size=2) * 1.5; Ls = rng.normal(size=(2, 2)); S = Ls @ Ls.T + 0.1 * np.eye(2)
    md_, Sd = moments_rhs(m, S, B, Dm)
    Sinv = np.linalg.inv(S)
    dKL = 0.5 * (np.trace(Si @ Sd) + 2 * m @ Si @ md_ - np.trace(Sinv @ Sd))
    Ar = Si - Sinv
    fisher = np.trace(Dm @ Ar @ S @ Ar.T) + m @ Si @ Dm @ Si @ m
    worst_id = max(worst_id, abs(dKL + fisher) / max(fisher, 1e-12))
    # Q-part alone
    mq = -Q @ Si @ m; Sq = -Q @ Si @ S - S @ Si @ Q.T
    dKLq = 0.5 * (np.trace(Si @ Sq) + 2 * m @ Si @ mq - np.trace(Sinv @ Sq))
    worst_q = max(worst_q, abs(dKLq) / max(fisher, 1e-12))
check("G6 dKL/dt = -E[grad ln(q/pss)' D grad ln(q/pss)], 500 random NESS", worst_id < 1e-10, "max rel err %.1e" % worst_id)
check("G6 circulation Q contributes exactly 0 to dKL/dt", worst_q < 1e-10, "max rel %.1e" % worst_q)

# one illustrative pair: same D, Sigma, start; Q = 0 vs Q != 0
Sig = np.array([[1.0, 0.3], [0.3, 0.8]]); Dm = np.diag([1.0, 0.5]); Si = np.linalg.inv(Sig)
m0 = np.array([1.5, -1.0]); S0 = np.diag([0.2, 0.3])
res = {}
for qv in (0.0, 1.5):
    Q = qv * np.array([[0, 1.0], [-1.0, 0]]); B = (Dm + Q) @ Si
    m, S = m0.copy(), S0.copy(); dt = 1e-3; kls = []
    for k in range(3000):
        def rk(m, S):
            return moments_rhs(m, S, B, Dm)
        k1 = rk(m, S); k2 = rk(m + dt / 2 * k1[0], S + dt / 2 * k1[1]); k3 = rk(m + dt / 2 * k2[0], S + dt / 2 * k2[1])
        k4 = rk(m + dt * k3[0], S + dt * k3[1])
        m = m + dt / 6 * (k1[0] + 2 * k2[0] + 2 * k3[0] + k4[0]); S = S + dt / 6 * (k1[1] + 2 * k2[1] + 2 * k3[1] + k4[1])
        kls.append(kl_gauss(m, S, Sig))
    res[qv] = (m, S, np.array(kls))
d_path = np.linalg.norm(res[0.0][0] - res[1.5][0]) + np.linalg.norm(res[0.0][1] - res[1.5][1])
log("  Q=0  : KL(t=0.5) = %.4f, KL(t=1) = %.4f, KL(t=3) = %.5f" % (res[0.0][2][499], res[0.0][2][999], res[0.0][2][-1]))
log("  Q=1.5: KL(t=0.5) = %.4f, KL(t=1) = %.4f, KL(t=3) = %.5f" % (res[1.5][2][499], res[1.5][2][999], res[1.5][2][-1]))
check("G6 KL monotone in both cases (H-theorem)", all(np.all(np.diff(res[q][2]) < 1e-13) for q in res))
check("G6 circulation changes the path (not a pure gradient flow)", d_path > 1e-2, "path separation %.3f at t=3" % d_path)

log("ALL CHECKS PASSED  (%.0f s)" % (time.time() - t0))
res_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "filter_gradient_flow.out.txt")
with open(res_path, "w") as fh:
    fh.write("\n".join(OUT) + "\n")
