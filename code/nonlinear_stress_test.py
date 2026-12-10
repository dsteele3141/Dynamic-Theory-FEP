"""Nonlinear stress test of spine rows 3c, 4 and 6 (doc 64).

Run:  /usr/bin/python3 nonlinear_stress_test.py > ../results/nonlinear_stress_test.out.txt

Rows 3c, 4 and 6 were exact in the linear-Gaussian case. Which statements survive nonlinearity?

N1  Row 3c (inference heat bound), nonlinear. Two-variable NESS (s, mu), no feedback mu -> s:
      ds  = U(s) dt + sqrt(2 Ds) dW,            U(s) = s - s^3 (double well)
      dmu = -gamma F dt + sqrt(2 gamma kT) dW,  F = dE/dmu, E = k/2 (mu - phi(s))^2 + b/4 mu^4,
                                                phi(s) = g tanh(s)
    THEOREM (nonlinear, proof: integration by parts + Cauchy-Schwarz). With I = <(d_mu ln p(mu|s))^2>
    (conditional Fisher information) and kappa = <d_mu F> (mean stiffness):
      qdot = gamma <F^2> - gamma kT kappa                         (Sekimoto heat)
      l    = gamma (kappa - kT I)                                 (information flow into mu)
      qdot = gamma (kappa^2/I - kT kappa) + lag,  lag = gamma(<F^2> - kappa^2/I) >= 0  (C-S, since
             kappa = -<F d_mu ln p>)
      FEP part - kT l = gamma (kappa - kT I)^2 / I >= 0.
    Linear case: kappa = k, I = 1/V: doc 59's theorem. So 1/V -> Fisher information.
    Checked on a 2-D Fokker-Planck grid (Scharfetter-Gummel, steady state by sparse solve): the heat and
    flow from face currents (independent of the moment formulas); the linear limit against Lyapunov;
    the naive linear formula (V = E Var(mu|s)) tested as a candidate and its violations counted;
    100 random nonlinear sets; Monte Carlo heat.
N2  Row 4 (gradient flow on F), nonlinear. Hidden double-well state, linear sensor:
      dx = f(x) dt + sigma dW, dy = x dt + sqrt(rho) dW.
    Exact posterior mean from a grid filter (Fokker-Planck propagator x Bayes) vs the Laplace-encoded
    F-descent (extended Kalman-Bucy: mean + P-preconditioned gradient of F). Linear control: identical.
N3  Row 6 (EFE optimum = path free energy), nonlinear. Ergodic control of a double-well diffusion with
    non-quadratic surprise eps(x), force along the noise (FDT): min [E eps + E u^2/(2 sigma^2)] = lambda,
    the principal eigenvalue of -(L0 - eps); optimal u = sigma^2 d ln psi. Perturbed policies cost more.
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.linalg import solve_continuous_lyapunov, expm, eig
import os
import time

rng = np.random.default_rng(64)
OUT = []
t0 = time.time()


def log(s):
    print(s, flush=True)
    OUT.append(s)


def bern(z):
    z = np.asarray(z, float)
    out = np.ones_like(z)
    m = np.abs(z) > 1e-8
    out[m] = z[m] / np.expm1(z[m])
    return out


# =============================================================== N1
def fp2d(Us, Ds, Fm, gamma, kT, Ls=3.0, Lm=4.0, n=161):
    """Steady state of the 2-D FP. Returns grid data and face quantities in the mu direction."""
    s = np.linspace(-Ls, Ls, n); m = np.linspace(-Lm, Lm, n)
    hs, hm = s[1] - s[0], m[1] - m[0]
    S, M = np.meshgrid(s, m, indexing="ij")
    idx = np.arange(n * n).reshape(n, n)
    rows, cols, vals = [], [], []

    def add_faces(fface, D, h, iL, iR):
        Pe = fface * h / D
        a = D / h * bern(-Pe); c = -D / h * bern(Pe)       # J = a pL + c pR
        for (r, cc, v) in ((iL, iL, -a / h), (iL, iR, -c / h), (iR, iL, a / h), (iR, iR, c / h)):
            rows.append(r.ravel()); cols.append(cc.ravel()); vals.append(v.ravel())
        return a, c

    sface = 0.5 * (s[1:] + s[:-1])
    fs = np.repeat(Us(sface)[:, None], n, axis=1)
    add_faces(fs, Ds, hs, idx[:-1, :], idx[1:, :])
    mface = 0.5 * (m[1:] + m[:-1])
    Sf, Mf = np.meshgrid(s, mface, indexing="ij")
    Ff = Fm(Sf, Mf)
    Dm = gamma * kT
    am, cm = add_faces(-gamma * Ff, Dm, hm, idx[:, :-1], idx[:, 1:])
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n * n, n * n))
    A = A.tolil(); A[0, :] = hs * hm; A = A.tocsr()
    rhs = np.zeros(n * n); rhs[0] = 1.0
    p = spla.spsolve(A, rhs).reshape(n, n)
    p = np.maximum(p, 1e-300)
    Jm = am * p[:, :-1] + cm * p[:, 1:]                       # mu-direction face currents
    return dict(s=s, m=m, S=S, M=M, hs=hs, hm=hm, p=p, Jm=Jm, Ff=Ff, Dm=Dm, mface=mface)


def n1_quantities(G, Fm, dFm, gamma, kT):
    p, hs, hm = G["p"], G["hs"], G["hm"]
    w = p * hs * hm
    F = Fm(G["S"], G["M"]); dF = dFm(G["S"], G["M"])
    EF2, kap = np.sum(w * F ** 2), np.sum(w * dF)
    pL, pR = p[:, :-1], p[:, 1:]
    dln = (np.log(pR) - np.log(pL)) / hm                     # consistent with the SG exponential profile
    with np.errstate(invalid="ignore", divide="ignore"):
        pf = np.where(np.abs(pR - pL) > 1e-12 * pL, (pR - pL) / (np.log(pR) - np.log(pL)), pL)   # log mean
    Ifis = np.sum(pf * dln ** 2) * hs * hm
    Jm = G["Jm"]
    q_mom = gamma * EF2 - gamma * kT * kap
    q_cur = -np.sum(Jm * G["Ff"]) * hs * hm
    l_mom = gamma * (kap - kT * Ifis)
    l_cur = np.sum(Jm * (np.log(p[:, 1:]) - np.log(p[:, :-1])) / hm) * hs * hm
    local = np.sum(Jm ** 2 / (G["Dm"] * pf)) * hs * hm
    fb = gamma * (kap ** 2 / Ifis - kT * kap)
    lag = gamma * (EF2 - kap ** 2 / Ifis)
    gap = gamma * (kap - kT * Ifis) ** 2 / Ifis
    # naive linear transplant: V = E Var(mu | s)
    ps = p.sum(axis=1)
    mcond = (p * G["M"]).sum(axis=1) / ps
    vcond = (p * G["M"] ** 2).sum(axis=1) / ps - mcond ** 2
    V = np.sum(ps * vcond) / np.sum(ps)
    fb_lin = gamma * kap * (kap * V - kT)
    return dict(q_mom=q_mom, q_cur=q_cur, l_mom=l_mom, l_cur=l_cur, local=local, fb=fb, lag=lag, gap=gap,
                I=Ifis, kap=kap, V=V, fb_lin=fb_lin, EF2=EF2)


# ---- N1a linear control vs Lyapunov
th, Ds, gm, k, g, kT = 1.0, 0.5, 1.5, 2.0, 1.0, 1.0
G = fp2d(lambda s: -th * s, Ds, lambda s, m: k * (m - g * s), gm, kT)
R = n1_quantities(G, lambda s, m: k * (m - g * s), lambda s, m: k + 0 * m, gm, kT)
Al = np.array([[th, 0], [-gm * k * g, gm * k]]); Dl = 2 * np.diag([Ds, gm * kT])
Sl = solve_continuous_lyapunov(Al, Dl)
Vl = Sl[1, 1] - Sl[0, 1] ** 2 / Sl[0, 0]
ql = gm * k ** 2 * (Sl[1, 1] - 2 * g * Sl[0, 1] + g ** 2 * Sl[0, 0]) - gm * k * kT
ll = gm * (k - kT / Vl)
assert abs(R["q_mom"] - ql) / ql < 5e-3 and abs(R["l_mom"] - ll) / abs(ll) < 2e-2 and abs(1 / R["I"] - Vl) / Vl < 1e-2
log("CHECK N1a linear limit (grid vs Lyapunov): heat %.5f vs %.5f, flow %.5f vs %.5f, 1/Fisher %.5f vs V %.5f: OK"
    % (R["q_mom"], ql, R["l_mom"], ll, 1 / R["I"], Vl))

# ---- N1b a strongly nonlinear case
pars = dict(Ds=0.4, gm=1.5, k=2.0, g=1.5, kT=1.0, b=0.6)
Us = lambda s: s - s ** 3
mk = lambda P: ((lambda s, m: P["k"] * (m - P["g"] * np.tanh(s)) + P["b"] * m ** 3),
                (lambda s, m: P["k"] + 3 * P["b"] * m ** 2))
Fm, dFm = mk(pars)
G = fp2d(Us, pars["Ds"], Fm, pars["gm"], pars["kT"])
R = n1_quantities(G, Fm, dFm, pars["gm"], pars["kT"])
kT = pars["kT"]
assert abs(R["q_mom"] - R["q_cur"]) / R["q_mom"] < 5e-3 and abs(R["l_mom"] - R["l_cur"]) / abs(R["l_mom"]) < 3e-2
id_err = abs(R["q_cur"] / kT - R["l_cur"] - R["local"]) / (R["q_cur"] / kT)
assert id_err < 5e-3, id_err
assert R["lag"] > 0 and R["fb"] - kT * R["l_mom"] > 0 and abs(R["fb"] - kT * R["l_mom"] - R["gap"]) < 1e-12
log("CHECK N1b nonlinear (double-well s, phi = g tanh s, quartic E): heat from moments %.5f = from face currents "
    "%.5f; flow gamma(kappa - kT I) %.5f = from currents %.5f; sigma = l + local (grid err %.1e); chain "
    "q %.4f >= FEP part gamma(kappa^2/I - kT kappa) %.4f >= kT l %.4f, gap %.4f = gamma(kappa - kT I)^2/I: OK"
    % (R["q_mom"], R["q_cur"], R["l_mom"], R["l_cur"], id_err, R["q_mom"], R["fb"], kT * R["l_mom"], R["gap"]))
log("    kappa = <dF> %.4f vs k %.1f; 1/I %.4f vs E Var(mu|s) %.4f (non-Gaussian: they differ); naive linear "
    "transplant gamma kappa(kappa V - kT) = %.4f" % (R["kap"], pars["k"], 1 / R["I"], R["V"], R["fb_lin"]))
R1b, G1b = R, G

# ---- N1c random nonlinear sets
nset, viol_lin_up, viol_lin_low, errs, ratios = 0, 0, 0, [], []
while nset < 100:
    P = dict(Ds=rng.uniform(0.2, 1.0), gm=rng.uniform(0.5, 2.5), k=rng.uniform(0.3, 3.0), g=rng.uniform(-2.5, 2.5),
             kT=rng.uniform(0.3, 1.5), b=rng.uniform(0.0, 1.5))
    Fm, dFm = mk(P)
    G = fp2d(Us, P["Ds"], Fm, P["gm"], P["kT"], n=121)
    R = n1_quantities(G, Fm, dFm, P["gm"], P["kT"])
    sc_q, sc_l = P["gm"] * R["EF2"], P["gm"] * R["kap"]          # size of the terms being differenced
    errs.append(max(abs(R["q_mom"] - R["q_cur"]) / sc_q, abs(R["l_mom"] - R["l_cur"]) / sc_l))
    assert R["lag"] >= -1e-9 and R["fb"] - P["kT"] * R["l_mom"] >= -1e-9
    viol_lin_up += R["fb_lin"] > R["q_mom"] + 1e-9
    viol_lin_low += R["fb_lin"] < P["kT"] * R["l_mom"] - 1e-9
    ratios.append(R["V"] * R["I"])
    nset += 1
assert max(errs) < 1e-2, max(errs)
log("CHECK N1c 100 random nonlinear sets: Fisher chain q >= FEP part >= kT l holds in 100/100 (moment vs "
    "current max err %.1e, relative to the terms gamma<F^2>, gamma kappa); the naive linear transplant (V = E Var(mu|s)) breaks the chain in %d/100 "
    "(above q: %d, below kT l: %d); V x I ranges %.3f-%.3f (= 1 only if Gaussian): OK"
    % (max(errs), viol_lin_up + viol_lin_low, viol_lin_up, viol_lin_low, min(ratios), max(ratios)))

# ---- N1d Monte Carlo heat, case N1b
Fm, dFm = mk(pars)
Np, dt, nst, burn = 4000, 1e-3, 40000, 5000
x = np.zeros((Np, 2)); x[:, 0] = rng.choice([-1, 1], Np)
heat = 0.0
for it in range(nst):
    s, m = x[:, 0], x[:, 1]
    sn = s + Us(s) * dt + np.sqrt(2 * pars["Ds"] * dt) * rng.normal(size=Np)
    mn = m - pars["gm"] * Fm(s, m) * dt + np.sqrt(2 * pars["gm"] * pars["kT"] * dt) * rng.normal(size=Np)
    if it >= burn:
        heat += -np.sum(Fm(0.5 * (s + sn), 0.5 * (m + mn)) * (mn - m))
    x[:, 0], x[:, 1] = sn, mn
q_mc = heat / (Np * (nst - burn) * dt)
assert abs(q_mc - R1b["q_mom"]) / R1b["q_mom"] < 0.04, (q_mc, R1b["q_mom"])
log("CHECK N1d Monte Carlo heat (nonlinear case, %d paths, Stratonovich): %.4f vs grid %.4f: OK"
    % (Np, q_mc, R1b["q_mom"]))


# =============================================================== N2
def fp1d_matrix(x, f, D):
    n = len(x); h = x[1] - x[0]
    xf = 0.5 * (x[1:] + x[:-1])
    Pe = f(xf) * h / D
    a = D / h * bern(-Pe); c = -D / h * bern(Pe)
    A = np.zeros((n, n))
    i = np.arange(n - 1)
    A[i, i] -= a / h; A[i, i + 1] -= c / h; A[i + 1, i] += a / h; A[i + 1, i + 1] += c / h
    return A, xf, a, c


def filter_test(f, fp, sig2, rho, ntraj=40, T=200.0, Dt=0.01, sub=10, L=3.5, n=161, seed=0):
    r = np.random.default_rng(seed)
    xg = np.linspace(-L, L, n)
    A, *_ = fp1d_matrix(xg, f, sig2 / 2)
    Tm = expm(A * Dt).T
    x = r.choice([-1.0, 1.0], ntraj)
    W = np.tile(np.exp(-xg ** 2), (ntraj, 1)); W /= W.sum(1, keepdims=True)
    mu = np.zeros(ntraj); P = np.ones(ntraj)
    se_g = se_e = se_ge = 0.0; cnt = 0
    nsteps = int(T / Dt); burn = int(20 / Dt)
    for it in range(nsteps):
        x0 = x.copy()
        for _ in range(sub):
            x = x + f(x) * (Dt / sub) + np.sqrt(sig2 * Dt / sub) * r.normal(size=ntraj)
        z = x + np.sqrt(rho / Dt) * r.normal(size=ntraj)           # dy/Dt, obs variance rho/Dt
        # exact (grid) filter
        W = W @ Tm
        W *= np.exp(-(z[:, None] - xg[None, :]) ** 2 * Dt / (2 * rho))
        W /= W.sum(1, keepdims=True)
        mg = W @ xg
        # Laplace F-descent (extended Kalman-Bucy)
        for _ in range(sub):
            P = P + (2 * fp(mu) * P + sig2) * (Dt / sub)
            mu = mu + f(mu) * (Dt / sub)
        K = P / (P + rho / Dt)
        mu = mu + K * (z - mu); P = (1 - K) * P
        if it >= burn:
            se_g += np.sum((mg - x) ** 2); se_e += np.sum((mu - x) ** 2); se_ge += np.sum((mu - mg) ** 2); cnt += ntraj
    return se_g / cnt, se_e / cnt, se_ge / cnt


lin = filter_test(lambda x: -x, lambda x: -1 + 0 * x, 0.5, 0.2, seed=1)
assert abs(lin[1] / lin[0] - 1) < 0.02 and lin[2] / lin[0] < 0.02
log("CHECK N2a linear control: exact filter MSE %.5f, Laplace F-descent MSE %.5f (excess %.2f%%), "
    "<(mu - m_exact)^2>/MSE = %.4f: identical up to discretisation: OK"
    % (lin[0], lin[1], 100 * (lin[1] / lin[0] - 1), lin[2] / lin[0]))
fdw = lambda x: 2 * (x - x ** 3); fdwp = lambda x: 2 * (1 - 3 * x ** 2)
rowsN2 = []
for scale in (1.0, 0.5, 0.25):
    r_ = filter_test(fdw, fdwp, 0.8 * scale, 0.5 * scale, seed=2)
    rowsN2.append((scale, *r_))
    log("    double well, noise scale %.2f: exact MSE %.5f, F-descent MSE %.5f, excess %.1f%%, "
        "<(mu - m_exact)^2>/MSE %.3f" % (scale, r_[0], r_[1], 100 * (r_[1] / r_[0] - 1), r_[2] / r_[0]))
exc = [r_[2] / r_[1] - 1 for r_ in rowsN2]
assert all(r_[2] > r_[1] * 1.02 for r_ in rowsN2)
log("CHECK N2b nonlinear (double well): the Laplace-encoded F-descent is NOT the exact posterior mean (excess "
    "MSE > 2% at every noise scale tried): row 4 is exact only in the linear case: OK")

# =============================================================== N3
def ergodic_control(b, eps, sig2, L=4.0, n=1201):
    x = np.linspace(-L, L, n); h = x[1] - x[0]
    A, xf, *_ = fp1d_matrix(x, b, sig2 / 2)
    H = A - np.diag(eps(x))
    ev, vl = eig(H.T)
    i = np.argmax(ev.real)
    lam = -ev[i].real
    psi = np.abs(vl[:, i].real)
    u = sig2 * (np.log(psi[1:]) - np.log(psi[:-1])) / h            # optimal control at faces

    def cost(uf):
        Bf = b(xf) + uf
        Pe = Bf * h / (sig2 / 2)
        a = sig2 / 2 / h * bern(-Pe); c = -sig2 / 2 / h * bern(Pe)
        Mx = np.zeros((n, n)); i_ = np.arange(n - 1)
        Mx[i_, i_] -= a / h; Mx[i_, i_ + 1] -= c / h; Mx[i_ + 1, i_] += a / h; Mx[i_ + 1, i_ + 1] += c / h
        Mx[0, :] = h; rhs = np.zeros(n); rhs[0] = 1
        p = np.linalg.solve(Mx, rhs)
        pf = 0.5 * (p[1:] + p[:-1])
        return np.sum(p * eps(x)) * h + np.sum(pf * uf ** 2) * h / (2 * sig2)
    return lam, u, xf, cost


bdw = lambda x: x - x ** 3
cases = (("quadratic surprise, prefer right well", lambda x: 1.0 * (x - 1) ** 2),
         ("bimodal preference -ln p~, p~ ~ exp(-(x^2-1)^2/0.3)", lambda x: (x ** 2 - 1) ** 2 / 0.3),
         ("quartic surprise", lambda x: 0.5 * x ** 4))
for name, eps in cases:
    lam, u, xf, cost = ergodic_control(bdw, eps, 0.6)
    Jopt = cost(u)
    Jp = [cost(u + d * np.cos(xf)) for d in (0.2, -0.2)] + [cost(1.1 * u), cost(0.9 * u)]
    assert abs(Jopt - lam) / lam < 2e-3 and min(Jp) > Jopt
    log("CHECK N3 %s: min cost E eps + KL rate = %.5f = path free energy lambda %.5f (rel %.1e); perturbed "
        "policies cost %.4f-%.4f > optimum: OK" % (name, Jopt, lam, abs(Jopt - lam) / lam, min(Jp), max(Jp)))

log("ALL CHECKS PASSED  (%.0f s)" % (time.time() - t0))
res = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "nonlinear_stress_test.out.txt")
with open(res, "w") as fh:
    fh.write("\n".join(OUT) + "\n")
