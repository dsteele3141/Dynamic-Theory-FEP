"""Row 3b nonlinear: does the KL (not Fisher) form survive beyond linear-Gaussian? (doc 73)

Run:  /usr/bin/python3 kl_form_nonlinear.py > ../results/kl_form_nonlinear.out.txt

Setting. Internal state mu with physical energy E(mu, b), overdamped Langevin at temperature kT,
dmu = -gamma dE/dmu dt + sqrt(2 gamma kT) dW, blanket b clamped. External state eta with a NON-Gaussian
posterior p(eta | b) (bimodal prior, saturating likelihood). Synchronisation map eta_hat(mu), fixed
(b-independent), nonlinear.

THEOREM (pull-back condition = nonlinear kappa = 1). If for every b
    E(mu, b)/kT = -ln p(eta_hat(mu) | b) - ln eta_hat'(mu) + c(b)                      (PB)
then eta_hat pushes the internal equilibrium p_eq(mu|b) onto the posterior, and for ANY internal ensemble
p_mu:  KL[eta_hat_* p_mu || p(eta|b)] = KL[p_mu || p_eq(mu|b)] = Sigma_relax (total entropy produced as
the internal states relax at fixed b) = (max extractable work)/kT. (KL is invariant under diffeomorphisms;
-dKL/dt = entropy production rate for detailed-balance dynamics.) In 1-D a map T_b with T_b* p_eq = p(.|b)
always exists for each b (quantile map); (PB) is the requirement that ONE map serves every b.

Checks
 C1  Nonlinear theorem: Sigma_relax integrated in time from Schnakenberg entropy production of the
     discretised Fokker-Planck dynamics (independent of any KL formula) equals the KL computed in eta-space
     on a separate grid, for 4 blanket values x 4 ensembles (Gaussian, offset, bimodal, Laplace preimage).
 C2a Linear-Gaussian limit (positive control): the quantile maps T_b are b-independent iff kappa = 1 (doc 58).
 C2b CONTROL (should fail): translation-family internal energy E = k/2 (mu - g b)^2 with the same non-Gaussian
     posterior: the quantile maps differ across b, so no b-independent map exists; a map exact at b0 breaks
     the KL identity at other b. Recorded as failure of the identity, i.e. (PB) is necessary.
 C3  Laplace belief: min over (mean, var) of KL[N || p(eta|b)] > 0 for a non-Gaussian posterior: the Laplace
     belief carries an irreducible excess free energy (nats) even at its best; = 0 in the Gaussian control.
 C4  Steady tracking (row 3c in KL form, doc 64 model): exact identity q/kT - l = gamma kT <I_rel>
     (relative Fisher information of p(mu|s) to p_eq(mu|s)); KL form as an INEQUALITY via the Bakry-Emery
     log-Sobolev inequality, q/kT - l >= 2 gamma rho <KL[p(mu|s) || p_eq(mu|s)]>, rho = min d^2E/dmu^2 > 0.
     Checked on the base case and random sets; efficiency ratio reported. Control: a non-convex internal
     energy (rho < 0) where the bound is unavailable; test whether the naive transplant rho -> kappa = <dF>
     still holds (recorded either way).
"""
import numpy as np
import scipy.sparse as sp
import scipy.sparse.linalg as spla
from scipy.linalg import expm
import time

rng = np.random.default_rng(73)
OUT = []
t0 = time.time()


def log(s):
    print(s, flush=True)
    OUT.append(s)


def check(name, cond, msg):
    if cond:
        log("CHECK %s %s: OK" % (name, msg))
    else:
        log("CHECK %s %s: FAIL" % (name, msg))
        raise SystemExit(1)


kT, gam = 1.0, 1.0

# ---------------------------------------------------------------- generative model (non-Gaussian)
def neg_log_post(eta, b):
    """-ln p(eta|b) up to a b-dependent constant: bimodal prior x saturating likelihood."""
    prior = (eta ** 2 - 1.0) ** 2 / 0.5
    lik = (b - np.tanh(2.0 * eta)) ** 2 / (2 * 0.3 ** 2)
    return prior + lik


def post_on(eta, b):
    u = neg_log_post(eta, b)
    p = np.exp(-(u - u.min()))
    return p / np.trapezoid(p, eta)


ETA = np.linspace(-4, 4, 8001)

# synchronisation map (nonlinear, b-independent, monotone)
c3 = 0.2
eh = lambda m: m + c3 * m ** 3
ehp = lambda m: 1 + 3 * c3 * m ** 2


def eh_inv(e):
    m = np.cbrt(e / (1 + 1e-12))
    for _ in range(60):
        m = m - (eh(m) - e) / ehp(m)
    return m


# ---------------------------------------------------------------- discrete detailed-balance FP on mu
MU = np.linspace(-1.75, 1.75, 241)          # eta_hat(1.75) = 2.82: posterior tails < e^-90
hmu = MU[1] - MU[0]


def generator(E):
    """SG generator with exact detailed balance wrt pi ~ exp(-E/kT). Returns W (dp/dt = W p), rates."""
    D = gam * kT
    dE = (E[1:] - E[:-1]) / kT
    def B(z):
        out = np.ones_like(z); m = np.abs(z) > 1e-10; out[m] = z[m] / np.expm1(z[m]); return out
    kf = D / hmu ** 2 * B(dE)       # i -> i+1
    kb = D / hmu ** 2 * B(-dE)      # i+1 -> i
    n = len(E)
    W = np.zeros((n, n))
    i = np.arange(n - 1)
    W[i + 1, i] += kf; W[i, i] -= kf
    W[i, i + 1] += kb; W[i + 1, i + 1] -= kb
    return W, kf, kb


def relax_entropy(E, p0, nt=4000):
    """Integrate the Schnakenberg entropy production of the relaxation p0 -> pi. Returns Sigma, KL_discrete."""
    # Direct (non-symmetrised) propagation: expm(W dt) in blocks of 64 uniform steps, dt doubling per block.
    # (A first version used the symmetrised eigenbasis; it lost all precision when p0/pi spans > 1e30.)
    W, kf, kb = generator(E)
    pi = np.exp(-(E - E.min()) / kT); pi /= pi.sum()

    def ep(p):
        pc = np.maximum(p, 0.0)
        ok = (np.minimum(pc[:-1], pc[1:]) > 1e-13 * pc.max())   # roundoff floor of expm
        a, c = kf[ok] * pc[:-1][ok], kb[ok] * pc[1:][ok]
        return np.sum((a - c) * np.log(a / c))

    def kl(p):
        pc = np.maximum(p, 1e-300); pc = pc / pc.sum()
        return np.sum(pc * np.log(pc / pi))

    p, t, Sigma, dt = p0.copy(), 0.0, 0.0, 1e-6
    KL0 = kl(p0)
    for blk in range(80):
        Pm = expm(W * dt)
        s_prev = ep(p)
        for _ in range(64):
            p = Pm @ p
            s_new = ep(p)
            Sigma += 0.5 * dt * (s_prev + s_new)
            s_prev = s_new
        t += 64 * dt
        if kl(p) < 1e-10 * max(KL0, 1e-3):
            break
        dt *= 2
    Sigma += kl(p)          # remaining (negligible) tail
    return Sigma, KL0, t


def kl_eta_of_mu_ensemble(pmu_fun, b):
    """KL in eta space between eta_hat_* p_mu (analytic p_mu) and p(eta|b), on the eta grid."""
    m = eh_inv(ETA)
    q = pmu_fun(m) / ehp(m)
    q /= np.trapezoid(q, ETA)
    p = post_on(ETA, b)
    w = q > 1e-300
    return np.trapezoid(np.where(w, q * np.log(np.where(w, q, 1) / np.maximum(p, 1e-300)), 0.0), ETA)


gauss = lambda m0, s0: (lambda m: np.exp(-(m - m0) ** 2 / (2 * s0 ** 2)))
mix = lambda m: np.exp(-(m + 0.9) ** 2 / 0.08) + 0.5 * np.exp(-(m - 1.0) ** 2 / 0.02)

# ================================================================ C1 nonlinear theorem
bs = [-0.5, 0.0, 0.3, 0.8]
worst, worstd, nrow = 0.0, 0.0, 0
for b in bs:
    E = kT * (neg_log_post(eh(MU), b) - np.log(ehp(MU)))       # (PB)
    # Laplace belief: Gaussian at the posterior mode with curvature variance, pulled back to mu
    p = post_on(ETA, b); im = np.argmax(p)
    curv = (neg_log_post(ETA[im] + 1e-4, b) - 2 * neg_log_post(ETA[im], b) + neg_log_post(ETA[im] - 1e-4, b)) / 1e-8
    eL, sL = ETA[im], 1 / np.sqrt(curv)
    lap_pre = lambda m, eL=eL, sL=sL: np.exp(-(eh(m) - eL) ** 2 / (2 * sL ** 2)) * ehp(m)
    ens = {"gauss(0,0.3)": gauss(0.0, 0.3), "gauss(0.8,0.2)": gauss(0.8, 0.2), "bimodal": mix, "Laplace preimage": lap_pre}
    for name, f in ens.items():
        p0 = f(MU); p0 = p0 / p0.sum()
        Sig, KLd, gap = relax_entropy(E, p0)
        KLe = kl_eta_of_mu_ensemble(f, b)
        rel = abs(Sig - KLe) / KLe
        reld = abs(Sig - KLd) / KLd
        worst, worstd = max(worst, rel), max(worstd, reld)
        nrow += 1
        log("    b=%+.1f %-17s Sigma_relax %.5f  KL_eta %.5f  KL_mu(discrete) %.5f  rel %.1e" % (b, name, Sig, KLe, KLd, rel))
check("C1", worst < 5e-3 and worstd < 1e-3,
      "nonlinear pull-back theorem: Sigma_relax (time-integrated Schnakenberg EP) = KL[eta_hat_* p_mu || p(eta|b)] "
      "in %d cases (4 blankets x 4 ensembles incl. bimodal and the Laplace preimage), max rel err %.1e vs eta-grid KL, "
      "%.1e vs discrete KL" % (nrow, worst, worstd))


# ================================================================ quantile maps
MW = np.linspace(-6, 6, 4801); hW = MW[1] - MW[0]     # wide grid for the quantile-map tests


def quantile_map(peq_mu, post_eta):
    """T with T_* peq = post (1-D monotone transport), evaluated on MU."""
    Fm = np.cumsum(peq_mu); Fm /= Fm[-1]
    Fe = np.concatenate([[0], np.cumsum(0.5 * (post_eta[1:] + post_eta[:-1]) * np.diff(ETA))]); Fe /= Fe[-1]
    return np.interp(Fm - 0.5 * peq_mu / peq_mu.sum(), Fe, ETA)


# ---- C2a linear-Gaussian: b-independence of T_b iff kappa = 1
a_eta, c_lik, r_lik = 1.0, 1.0, 0.5          # prior N(0,1/a), b = c eta + noise(r)
s_post = 1 / (a_eta + c_lik ** 2 / r_lik); beta = s_post * c_lik / r_lik
lin_post = lambda e, b: np.exp(-(e - beta * b) ** 2 / (2 * s_post))
k_int, g = 2.0, 1.0
spreads = {}
for kap in (1.0, 0.5, 2.0):
    # kappa = k s_post alpha^2/(beta^2 kT) with alpha = g; choose k to set kappa
    k = kap * beta ** 2 * kT / (s_post * g ** 2)
    Ts = []
    for b in (-1.0, 0.0, 1.0):
        peq = np.exp(-k * (MW - g * b) ** 2 / (2 * kT)); pe = lin_post(ETA, b)
        Ts.append(quantile_map(peq, pe))
    core = np.abs(MW) < 1.0
    spreads[kap] = max(np.max(np.abs(Ts[i][core] - Ts[1][core])) for i in (0, 2))
check("C2a", spreads[1.0] < 2e-2 and spreads[0.5] > 0.1 and spreads[2.0] > 0.1,
      "linear-Gaussian limit: max spread of quantile maps T_b over b = -1,0,1 is %.1e at kappa = 1 (b-independent: "
      "doc 58), %.3f at kappa = 0.5, %.3f at kappa = 2" % (spreads[1.0], spreads[0.5], spreads[2.0]))

# ---- C2b control: translation family + non-Gaussian posterior
k, g = 4.0, 0.8
Ts, peqs = [], []
for b in bs:
    peq = np.exp(-k * (MW - g * b) ** 2 / (2 * kT)); peqs.append(peq)
    Ts.append(quantile_map(peq, post_on(ETA, b)))
core = np.abs(MW) < 0.8
spread = max(np.max(np.abs(Ts[i][core] - Ts[1][core])) for i in range(len(bs)) if i != 1)
# map exact at b0 = 0 used at the other b: KL identity
T0 = Ts[1]
dT0 = np.gradient(T0, MW)
errs = []
for ib, b in enumerate(bs):
    pi = peqs[ib] / peqs[ib].sum()
    for f in (gauss(0.0, 0.3), gauss(0.3, 0.2)):
        p0 = f(MW); p0 /= p0.sum()
        KLmu = np.sum(p0 * np.log(np.maximum(p0, 1e-300) / pi))
        # push p0 through T0 onto eta grid
        dens_mu = p0 / hW
        q = np.interp(ETA, T0, dens_mu / np.maximum(dT0, 1e-12), left=0, right=0)
        q /= np.trapezoid(q, ETA)
        pe = post_on(ETA, b)
        w = q > 1e-300
        KLe = np.trapezoid(np.where(w, q * np.log(np.where(w, q, 1) / np.maximum(pe, 1e-300)), 0), ETA)
        errs.append((b, KLmu, KLe, abs(KLe - KLmu) / KLmu))
for (b, KLmu, KLe, r) in errs:
    log("    control b=%+.1f  KL_mu (= Sigma_relax) %.4f  vs  KL_eta through map exact at b=0: %.4f  (rel %.2f)" % (b, KLmu, KLe, r))
off = [r for (b, _, _, r) in errs if b != 0.0]
on = [r for (b, _, _, r) in errs if b == 0.0]
check("C2b", spread > 0.05 and max(off) > 0.1 and max(on) < 2e-2,
      "CONTROL (identity fails without PB): translation-family internal energy, non-Gaussian posterior: quantile "
      "maps spread %.3f over b, so no b-independent map exists; a map exact at b=0 (rel err %.1e there) misstates "
      "the dissipation elsewhere by up to %.0f%%" % (spread, max(on), 100 * max(off)))

# ================================================================ C3 Laplace floor
from scipy.optimize import minimize


def best_gauss_kl(pe):
    def f(th):
        m, ls = th; s2 = np.exp(2 * ls)
        q = np.exp(-(ETA - m) ** 2 / (2 * s2)) / np.sqrt(2 * np.pi * s2)
        w = q > 1e-300
        return np.trapezoid(np.where(w, q * (np.log(np.where(w, q, 1)) - np.log(np.maximum(pe, 1e-300))), 0), ETA)
    best = None
    for m0 in (-1.0, 0.0, 1.0):
        r = minimize(f, [m0, np.log(0.3)], method="Nelder-Mead", options=dict(xatol=1e-7, fatol=1e-10, maxiter=4000))
        best = r.fun if best is None else min(best, r.fun)
    return best


floors = [best_gauss_kl(post_on(ETA, b)) for b in bs]
gfloor = best_gauss_kl(lin_post(ETA, 0.7) / np.trapezoid(lin_post(ETA, 0.7), ETA))
check("C3", min(floors) > 1e-2 and gfloor < 1e-6,
      "Laplace/Gaussian belief floor: min_q Gaussian KL[q || p(eta|b)] = %s nats for b = %s (irreducible excess "
      "free energy of a Gaussian-shaped internal ensemble under PB); Gaussian-posterior control %.1e"
      % (", ".join("%.3f" % f for f in floors), bs, gfloor))


# ================================================================ C4 tracking: KL form via LSI
def bern(z):
    z = np.asarray(z, float); out = np.ones_like(z); m = np.abs(z) > 1e-8; out[m] = z[m] / np.expm1(z[m]); return out


def fp2d(Us, Ds, Fm, gamma, kT, Ls=3.0, Lm=4.0, n=161):
    s = np.linspace(-Ls, Ls, n); m = np.linspace(-Lm, Lm, n)
    hs, hm = s[1] - s[0], m[1] - m[0]
    S, M = np.meshgrid(s, m, indexing="ij")
    idx = np.arange(n * n).reshape(n, n)
    rows, cols, vals = [], [], []

    def add_faces(fface, D, h, iL, iR):
        Pe = fface * h / D
        a = D / h * bern(-Pe); c = -D / h * bern(Pe)
        for (r, cc, v) in ((iL, iL, -a / h), (iL, iR, -c / h), (iR, iL, a / h), (iR, iR, c / h)):
            rows.append(r.ravel()); cols.append(cc.ravel()); vals.append(v.ravel())
        return a, c
    sface = 0.5 * (s[1:] + s[:-1])
    add_faces(np.repeat(Us(sface)[:, None], n, axis=1), Ds, hs, idx[:-1, :], idx[1:, :])
    mface = 0.5 * (m[1:] + m[:-1])
    Sf, Mf = np.meshgrid(s, mface, indexing="ij")
    Ff = Fm(Sf, Mf)
    am, cm = add_faces(-gamma * Ff, gamma * kT, hm, idx[:, :-1], idx[:, 1:])
    A = sp.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(n * n, n * n)).tolil()
    A[0, :] = hs * hm; A = A.tocsr()
    rhs = np.zeros(n * n); rhs[0] = 1.0
    p = np.maximum(spla.spsolve(A, rhs).reshape(n, n), 1e-300)
    Jm = am * p[:, :-1] + cm * p[:, 1:]
    return dict(s=s, m=m, S=S, M=M, hs=hs, hm=hm, p=p, Jm=Jm, Ff=Ff)


def tracking(P, Emu, n=161):
    """Returns sigma_mu - l (from currents), gamma kT <I_rel>, <KL_cond>, kappa, rho."""
    Fm = lambda s, m: (Emu(s, m + 1e-5) - Emu(s, m - 1e-5)) / 2e-5
    G = fp2d(lambda s: s - s ** 3, P["Ds"], Fm, P["gm"], P["kT"], n=n)
    p, hs, hm, Jm, m, S, M = G["p"], G["hs"], G["hm"], G["Jm"], G["m"], G["S"], G["M"]
    pL, pR = p[:, :-1], p[:, 1:]
    with np.errstate(invalid="ignore", divide="ignore"):
        pf = np.where(np.abs(pR - pL) > 1e-12 * pL, (pR - pL) / (np.log(pR) - np.log(pL)), pL)
    local = np.sum(Jm ** 2 / (P["gm"] * P["kT"] * pf)) * hs * hm           # = q/kT - l (doc 64 N1b)
    # relative Fisher information from the density directly (independent of currents)
    Ef = Emu(S[:, :-1] * 0 + G["s"][:, None], 0.5 * (M[:, 1:] + M[:, :-1]))
    dlnp = (np.log(pR) - np.log(pL)) / hm
    dE = (Emu(S[:, 1:], M[:, 1:]) - Emu(S[:, :-1], M[:, :-1])) / hm
    Irel = np.sum(pf * (dlnp + dE / P["kT"]) ** 2) * hs * hm
    # conditional KL to p_eq(mu|s)
    Eg = Emu(S, M)
    peq = np.exp(-(Eg - Eg.min(axis=1, keepdims=True)) / P["kT"])
    peq /= peq.sum(axis=1, keepdims=True)
    ps = p.sum(axis=1)
    pc = p / ps[:, None]
    KLc = np.sum(pc * np.log(np.maximum(pc, 1e-300) / np.maximum(peq, 1e-300)), axis=1)
    KLav = np.sum(ps * KLc) / np.sum(ps)
    d2 = (Emu(S, M + 1e-4) - 2 * Eg + Emu(S, M - 1e-4)) / 1e-8
    kap = np.sum(p * d2) / np.sum(p)
    rho = d2.min()
    return local, P["gm"] * P["kT"] * Irel, KLav, kap, rho


base = dict(Ds=0.4, gm=1.5, k=2.0, g=1.5, kT=1.0, b=0.6)
Ebase = lambda P: (lambda s, m: 0.5 * P["k"] * (m - P["g"] * np.tanh(s)) ** 2 + 0.25 * P["b"] * m ** 4)
loc, gkI, KLav, kap, rho = tracking(base, Ebase(base))
lsi = 2 * base["gm"] * rho * KLav
check("C4a", abs(loc - gkI) / gkI < 2e-2 and loc >= lsi,
      "doc 64 model: q/kT - l from currents %.5f = gamma kT <I_rel> from the density %.5f (exact identity); KL form "
      "via log-Sobolev: >= 2 gamma rho <KL_cond> = %.5f (rho = min E'' = %.2f, kappa = <E''> = %.2f); efficiency %.2f"
      % (loc, gkI, lsi, rho, kap, lsi / loc))

nviol, effs, idmax = 0, [], 0.0
for it in range(30):
    P = dict(Ds=rng.uniform(0.2, 1.0), gm=rng.uniform(0.5, 2.5), k=rng.uniform(0.5, 3.0), g=rng.uniform(-2.5, 2.5),
             kT=rng.uniform(0.3, 1.5), b=rng.uniform(0.0, 1.5))
    loc, gkI, KLav, kap, rho = tracking(P, Ebase(P), n=121)
    idmax = max(idmax, abs(loc - gkI) / gkI)
    lsi = 2 * P["gm"] * rho * KLav
    nviol += loc < lsi * (1 - 1e-3)
    effs.append(lsi / loc)
check("C4b", nviol == 0 and idmax < 3e-2,
      "30 random convex sets: q/kT - l >= 2 gamma rho <KL_cond> in 30/30 (identity err max %.1e); efficiency "
      "(KL bound / exact) %.2f-%.2f, median %.2f" % (idmax, min(effs), max(effs), np.median(effs)))

# ---- control: non-convex internal energy (double well in mu), rho < 0; test naive rho -> kappa
nv_naive, tot = 0, 0
rows = []
for it in range(20):
    P = dict(Ds=rng.uniform(0.2, 1.0), gm=rng.uniform(0.5, 2.5), k=rng.uniform(0.3, 1.5), g=rng.uniform(-1.0, 1.0),
             kT=rng.uniform(0.2, 0.6), b=rng.uniform(0.5, 1.5), a=rng.uniform(1.0, 3.0))
    Edw = lambda s, m, P=P: 0.5 * P["k"] * (m - P["g"] * np.tanh(s)) ** 2 + 0.25 * P["b"] * m ** 4 - 0.5 * P["a"] * m ** 2
    loc, gkI, KLav, kap, rho = tracking(P, Edw, n=121)
    naive = 2 * P["gm"] * kap * KLav
    nv_naive += loc < naive * (1 - 1e-3)
    tot += 1
    rows.append((rho, kap, loc, naive))
log("    non-convex control: rho = min E'' in [%.2f, %.2f] (< 0: Bakry-Emery bound unavailable); naive bound "
    "2 gamma kappa <KL> violated in %d/%d" % (min(r[0] for r in rows), max(r[0] for r in rows), nv_naive, tot))
check("C4c", all(r[0] < 0 for r in rows),
      "CONTROL non-convex internal energy: rho < 0 in all %d sets, so the KL form has no Bakry-Emery constant; the naive "
      "transplant rho -> kappa fails in %d/%d (recorded)" % (tot, nv_naive, tot))

log("ALL CHECKS PASSED (%.1f s)" % (time.time() - t0))
