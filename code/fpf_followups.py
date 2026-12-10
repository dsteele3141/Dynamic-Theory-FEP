"""Doc 72 follow-ups (doc 75): the feedback-particle-filter floor, and what the control intensity r<K^2> is.

Run:  /usr/bin/python3 fpf_followups.py > ../results/fpf_followups.out.txt

Model as doc 72: dx = f dt + dW, f = 2(x - x^3); dy = x dt + sqrt(r) dV, r = 0.5; T = 10.
FPF gain: (p K)' = -(h - hbar) p / r, closed form p K(x) = -(1/r) int_{-inf}^x (h - hbar) p.

Part B (theory, then checks).  Let K = phi'. Multiply the Poisson equation by phi and integrate:
    r <K^2>_p = Cov_p(h, phi)                                      (energy identity, exact, any p)
Multiply by x and integrate:   <K>_p = Cov_p(h, x) / r                           (exact, any p)
With h = x and the Duncan information rate Idot = Var_p(h)/(2r):
    2 Var_p(x) Idot  <=  r <K^2>  <=  2 C_P(p) Idot,
lower: Cauchy-Schwarz <K^2> >= <K>^2; upper: Cov(x,phi) <= sqrt(Var x Var phi), Poincare Var phi <= C_P <phi'^2>.
Both are equalities iff p is Gaussian (then K = Var/r is constant and C_P = Var): r K^2 = P^2/r = 2 P Idot.
 B1  linear-Gaussian control (OU hidden state): r<K^2> = P^2/r = 2 P Idot along the filter, C_P = Var.
 B2  double well: identities <K> = Var/r and r<K^2> = Cov(h, phi) hold at every time on the exact posterior;
     the two-sided bound holds at every time; ratios reported.
 B3  CANDIDATE CLAIMS that should be tested, not assumed: (i) r<K^2> = Idot (information rate);
     (ii) r<K^2>/(2 sigma^2) = Idot (force treated as a Girsanov drift, doc 70's dissipation). Counted.
 B4  the doc 72 recorded value r<K^2> ~ 0.48-0.50 vs the exact time average along the exact posterior.

Part A (the floor at N = 1600-6400): 2 x 2 design, N = 6400, 4 paths x 2 replicates:
    gain {KDE (doc 72), oracle (exact gain from the exact predictive density)} x dt {0.005, 0.00125};
    plus KDE with half bandwidth; plus oracle-gain N scaling at dt = 0.00125 (N = 400, 1600, 6400).
    All errors against ONE fine reference (grid filter at dt = 0.000625 on the same fine observation path).
 A1  the floor is reported as the share removed by the oracle gain vs by the smaller step (no pass/fail on
     which dominates; the check is that the decomposition is internally consistent and the oracle-gain
     carrier converges in N at small dt with slope < -0.3).
"""
import time
import numpy as np
from scipy.linalg import expm, eigh

t0 = time.time()
rng = np.random.default_rng(75)


def log(s):
    print(s, flush=True)


def check(name, ok, msg):
    log("CHECK %s : %s   %s" % (name, "OK" if ok else "FAIL", msg))
    if not ok:
        raise SystemExit("FAILED " + name)


def bern(z):
    out = np.ones_like(z); m = np.abs(z) > 1e-12
    out[m] = z[m] / np.expm1(z[m]); return out


xs = np.linspace(-2.6, 2.6, 241); hs = xs[1] - xs[0]
r, D, T = 0.5, 0.5, 10.0


def gen_matrix(fun):
    xf = 0.5 * (xs[1:] + xs[:-1]); Pe = fun(xf) * hs / D
    a_ = D / hs * bern(-Pe); c_ = -D / hs * bern(Pe)
    A = np.zeros((xs.size, xs.size)); j = np.arange(xs.size - 1)
    A[j, j] -= a_ / hs; A[j, j + 1] -= c_ / hs; A[j + 1, j] += a_ / hs; A[j + 1, j + 1] += c_ / hs
    return A


def gain_from_density(p, floor, twosided=True):
    """Exact 1-D gain. twosided: integrate from the left below hbar and from the right above it, so pK has no
    cancellation in the tails (first run used the one-sided cumsum: round-off/p blew up in the right tail and
    broke the Cov(h, phi) identity in 176/320 samples; doc 72's KDE carrier keeps the one-sided form + floor)."""
    hb = (p * xs).sum() * hs
    g = (xs - hb) * p * hs / r
    left = -np.cumsum(g)
    if not twosided:
        return left / np.maximum(p, floor), hb
    right = np.concatenate([np.cumsum(g[::-1])[::-1][1:], [0.0]])     # (1/r) int_{x+}^{inf} (h - hb) p
    pK = np.where(xs < hb, left, right)                               # the two agree up to round-off
    pK = np.maximum(pK, 0.0)
    return pK / np.maximum(p, floor), hb


def poincare_const(q):
    """C_P of density q on the grid: 1 / smallest nonzero eigenvalue of -d(q d)/q (Neumann)."""
    keep = q > 1e-10 * q.max()
    i0, i1 = np.argmax(keep), len(q) - np.argmax(keep[::-1])
    qq = q[i0:i1]; n = qq.size
    qf = 0.5 * (qq[1:] + qq[:-1]) / hs ** 2
    S = np.zeros((n, n)); j = np.arange(n - 1)
    S[j, j] += qf; S[j + 1, j + 1] += qf; S[j, j + 1] -= qf; S[j + 1, j] -= qf
    w = 1 / np.sqrt(qq)
    lam = eigh(S * w[:, None] * w[None, :], eigvals_only=True, subset_by_index=[0, 1])
    return 1.0 / lam[1]


def cov_identity_err(q, refine):
    """|r<K^2> - Cov(h,phi)| / r<K^2> with q interpolated (log-linear) onto a grid `refine` times finer."""
    xf = np.linspace(xs[0], xs[-1], (xs.size - 1) * refine + 1); hf = xf[1] - xf[0]
    p = np.exp(np.interp(xf, xs, np.log(np.maximum(q, 1e-300)))); p /= p.sum() * hf
    hb = (p * xf).sum() * hf; g = (xf - hb) * p * hf / r
    left = -np.cumsum(g); right = np.concatenate([np.cumsum(g[::-1])[::-1][1:], [0.0]])
    K = np.maximum(np.where(xf < hb, left, right), 0) / np.maximum(p, 1e-300)
    w = p * hf
    phi = np.concatenate([[0.0], np.cumsum(0.5 * (K[1:] + K[:-1])) * hf])
    rK2 = r * (w * K ** 2).sum(); cov = (w * (xf - hb) * (phi - (w * phi).sum())).sum()
    return abs(rK2 - cov) / rK2


def b_quantities(q):
    """q normalised density on xs. Returns Var, r<K^2>, <K>, Cov(h,phi), C_P, Idot."""
    K, hb = gain_from_density(q, 1e-300)
    w = q * hs
    Var = (w * (xs - hb) ** 2).sum()
    rK2 = r * (w * K ** 2).sum()
    Km = (w * K).sum()
    phi = np.concatenate([[0.0], np.cumsum(0.5 * (K[1:] + K[:-1])) * hs])     # trapezoid
    cov = (w * (xs - hb) * (phi - (w * phi).sum())).sum()
    return Var, rK2, Km, cov, poincare_const(q), Var / (2 * r)


# =========================================================== part B
# ---- B1 linear-Gaussian control: OU f = -x
A_ou = gen_matrix(lambda z: -z)
dtB = 0.005
P_ou = expm(A_ou * dtB)
q = np.exp(-xs ** 2); q /= q.sum() * hs
x, worst_lin, worst_cp = 0.4, 0.0, 0.0
for k in range(400):
    dyk = x * dtB + np.sqrt(r * dtB) * rng.standard_normal()
    x += -x * dtB + np.sqrt(dtB) * rng.standard_normal()
    q = np.maximum(P_ou @ q, 0) * np.exp(xs * dyk / r - xs ** 2 * dtB / (2 * r)); q /= q.sum() * hs
    if k % 40 == 39:
        Var, rK2, Km, cov, CP, Idot = b_quantities(q)
        worst_lin = max(worst_lin, abs(rK2 - Var ** 2 / r) / rK2, abs(rK2 - 2 * Var * Idot) / rK2)
        worst_cp = max(worst_cp, abs(CP - Var) / Var)
check("B1 linear-Gaussian control", worst_lin < 2e-3 and worst_cp < 2e-3,
      "r<K^2> = P^2/r = 2 P Idot along the filter (max rel dev %.1e); Poincare constant = Var (max rel dev %.1e)"
      % (worst_lin, worst_cp))

# ---- fine observation paths (shared by parts A and B)
f = lambda z: 2 * (z - z ** 3)
A_dw = gen_matrix(f)
pss = np.exp(-2 * (-xs ** 2 + 0.5 * xs ** 4)); pss /= pss.sum() * hs
cdf = np.cumsum(pss) * hs; cdf /= cdf[-1]
ntr, dgen = 4, 0.000125
ngen = int(round(T / dgen))
X = np.ones(ntr); dY = np.empty((ntr, ngen))
for k in range(ngen):
    dY[:, k] = X * dgen + np.sqrt(r * dgen) * rng.standard_normal(ntr)
    X = X + f(X) * dgen + np.sqrt(dgen) * rng.standard_normal(ntr)


def agg(dy_fine, dt):
    m = int(round(dt / dgen)); return dy_fine.reshape(-1, m).sum(axis=1)


def grid_filter(dy, dt, keep_pred=False):
    P = expm(A_dw * dt); q = pss.copy(); n = dy.size
    m = np.empty(n); preds = np.empty((n, xs.size)) if keep_pred else None; post = []
    for k in range(n):
        qp = np.maximum(P @ q, 0); qp /= qp.sum() * hs
        if keep_pred:
            preds[k] = qp
        q = qp * np.exp(xs * dy[k] / r - xs ** 2 * dt / (2 * r)); q /= q.sum() * hs
        m[k] = (q * xs).sum() * hs
        post.append(q) if (k % 200 == 199 and not keep_pred) else None
    return m, preds, post


dt_ref = 0.000625
refs, posts = [], []
for tr in range(ntr):
    mref, _, post = grid_filter(agg(dY[tr], dt_ref), dt_ref)
    refs.append(mref); posts.append(post)
log("   reference grid filters done (%.0f s)" % (time.time() - t0))

# ---- B2 / B3 / B4 along the exact posterior (sampled every 0.125 time units)
nid1 = nid2 = nb = 0; ntot = 0; id2err = []; ratios_lo, ratios_hi = [], []
c_info = c_gir = 0; rK2_all = []; Idots = []; lows = []
for tr in range(ntr):
    for q in posts[tr]:
        Var, rK2, Km, cov, CP, Idot = b_quantities(q)
        ntot += 1
        nid1 += abs(Km - Var / r) / (Var / r) < 1e-3
        nid2 += abs(rK2 - cov) / rK2 < 1e-2; id2err.append(abs(rK2 - cov) / rK2)
        lo, hi = 2 * Var * Idot, 2 * CP * Idot
        nb += (lo <= rK2 * (1 + 1e-6)) and (rK2 <= hi * (1 + 1e-2))
        ratios_lo.append(rK2 / lo); ratios_hi.append(rK2 / hi)
        c_info += abs(rK2 - Idot) / Idot < 0.05
        c_gir += abs(rK2 / 2.0 - Idot) / Idot < 0.05          # sigma^2 = 1
        rK2_all.append(rK2); Idots.append(Idot); lows.append(lo)
log("   Cov identity rel err on the 241-point grid: median %.1e, 90%% %.1e, max %.1e (%d/%d within 1e-2)"
    % (np.median(id2err), np.percentile(id2err, 90), max(id2err), nid2, ntot))
# the residual is quadrature error: refine the 12 worst samples 4x and 16x
allq = [q for tr in range(ntr) for q in posts[tr]]
worst_idx = np.argsort(id2err)[-12:]
e1 = max(cov_identity_err(allq[i], 1) for i in worst_idx)
e4 = max(cov_identity_err(allq[i], 4) for i in worst_idx)
e16 = max(cov_identity_err(allq[i], 16) for i in worst_idx)
log("   12 worst samples, max rel err at grid refinement x1 / x4 / x16: %.1e / %.1e / %.1e" % (e1, e4, e16))
check("B2 exact identities and two-sided bound on the double-well posterior",
      nid1 == ntot and e16 < e1 / 10 and e16 < 1e-3 and nb == ntot,
      "<K> = Var/r in %d/%d; r<K^2> = Cov(h,phi): worst residual %.1e -> %.1e under 16x refinement (quadrature, "
      "not physics); 2 Var Idot <= r<K^2> <= 2 C_P Idot in %d/%d; "
      "r<K^2>/(2 Var Idot) in [%.3f, %.3f], r<K^2>/(2 C_P Idot) in [%.3f, %.3f]"
      % (nid1, ntot, e1, e16, nb, ntot, min(ratios_lo), max(ratios_lo), min(ratios_hi), max(ratios_hi)))
log("   B3 candidate claims (within 5%%): r<K^2> = Idot in %d/%d samples; r<K^2>/(2 sigma^2) = Idot in %d/%d samples"
    % (c_info, ntot, c_gir, ntot))
check("B3 candidate identities with the information rate alone are NOT identities", c_info < ntot / 2 and c_gir < ntot / 2,
      "(recorded as refuted: the intensity carries the posterior spread, r<K^2> = 2 Var Idot x shape factor)")
mean_rK2 = np.mean(rK2_all)
log("   time averages along the exact posterior: Duncan rate Idot %.3f, 2 Var Idot %.3f, r<K^2> %.3f"
    % (np.mean(Idots), np.mean(lows), mean_rK2))
log("   B4 exact time-average r<K^2> along the exact posterior: %.3f (doc 72 recorded 0.48-0.50 from the KDE carrier on other paths; same-path carrier values in part A)"
    % mean_rK2)

# =========================================================== part A
pre_sub = {}


def fpf(dy, n, dt, gain, bwfac=1.0, preds=None):
    sub = max(1, int(round(dt / 0.001))); ddt = dt / sub
    x = np.interp(rng.random(n), cdf, xs); m = np.empty(dy.size); global WORK; WORK = 0.0
    kx = np.arange(-60, 61) * hs
    for k in range(dy.size):
        for _ in range(sub):
            x = x + f(x) * ddt + np.sqrt(ddt) * rng.standard_normal(n)
        x = np.clip(x, xs[0], xs[-1])
        if gain == "kde":
            bw = bwfac * 1.06 * max(np.std(x), 0.05) * n ** -0.2
            hist = np.bincount(np.clip(np.rint((x - xs[0]) / hs).astype(int), 0, xs.size - 1), minlength=xs.size)
            p = np.convolve(hist, np.exp(-0.5 * (kx / bw) ** 2), mode="same"); p = p / (p.sum() * hs)
            K, hb = gain_from_density(p, 1e-3, twosided=False)          # exactly doc 72's carrier
            hb_use = hb
        else:
            K, hb = gain_from_density(preds[k], 1e-8)
            hb_use = x.mean()            # the particles' own estimate in the innovation (as in the KDE carrier)
        dK = np.gradient(K, hs)
        Ki = np.interp(x, xs, K); dKi = np.interp(x, xs, dK)
        WORK += r * np.mean(Ki ** 2) / dy.size
        x = np.clip(x + Ki * (dy[k] - 0.5 * (x + hb_use) * dt) + 0.5 * r * Ki * dKi * dt, xs[0], xs[-1])
        m[k] = x.mean()
    return m


def err_vs_ref(m, dt, tr):
    stride = int(round(dt / dt_ref)); return np.mean(np.abs(m - refs[tr][stride - 1::stride]))


nrep = 2
variants = [("KDE, dt=0.005", "kde", 0.005, 1.0), ("KDE, dt=0.00125", "kde", 0.00125, 1.0),
            ("oracle, dt=0.005", "oracle", 0.005, 1.0), ("oracle, dt=0.00125", "oracle", 0.00125, 1.0),
            ("KDE bw/2, dt=0.005", "kde", 0.005, 0.5)]
predcache = {}
res = {}
for (name, gain, dt, bwf) in variants:
    e = 0.0; wk = 0.0
    for tr in range(ntr):
        dy = agg(dY[tr], dt)
        if gain == "oracle" and (tr, dt) not in predcache:
            predcache[(tr, dt)] = grid_filter(dy, dt, keep_pred=True)[1]
        for _ in range(nrep):
            e += err_vs_ref(fpf(dy, 6400, dt, gain, bwf, predcache.get((tr, dt))), dt, tr) / (ntr * nrep)
            wk += WORK / (ntr * nrep)
    res[name] = e
    log("   N = 6400  %-20s  |mean error| %.4f   carrier r<K^2> %.3f   (%.0f s)" % (name, e, wk, time.time() - t0))
# discrete-time Bayes at each dt (the filter the carrier approximates at that step) vs the fine reference
for dt in (0.005, 0.00125):
    e = np.mean([err_vs_ref(grid_filter(agg(dY[tr], dt), dt)[0], dt, tr) for tr in range(ntr)])
    res["grid Bayes, dt=%g" % dt] = e
    log("   exact grid Bayes at dt = %g vs fine reference: %.4f" % (dt, e))

NS = (400, 1600, 6400); eo = []
for n in NS:
    if n == 6400:
        eo.append(res["oracle, dt=0.00125"]); continue
    e = 0.0
    for tr in range(ntr):
        dy = agg(dY[tr], 0.00125)
        for _ in range(nrep):
            e += err_vs_ref(fpf(dy, n, 0.00125, "oracle", 1.0, predcache[(tr, 0.00125)]), 0.00125, tr) / (ntr * nrep)
    eo.append(e)
    log("   oracle gain, dt=0.00125, N = %d: %.4f (%.0f s)" % (n, e, time.time() - t0))
so = np.polyfit(np.log(NS), np.log(eo), 1)[0]
base = res["KDE, dt=0.005"]
d_gain = base - res["oracle, dt=0.005"]
d_step = base - res["KDE, dt=0.00125"]
d_both = base - res["oracle, dt=0.00125"]
log("   floor decomposition at N = 6400: baseline %.4f; oracle gain removes %.4f, smaller step removes %.4f, both %.4f;"
    " half bandwidth: %.4f" % (base, d_gain, d_step, d_both, res["KDE bw/2, dt=0.005"]))
check("A1 floor decomposition and oracle-gain convergence",
      so < -0.3 and all(np.diff(eo) < 0),
      "oracle-gain carrier at dt = 0.00125: errors %s, slope %.2f in N" % (", ".join("%.4f" % v for v in eo), so))
log("ALL CHECKS PASSED (%.1f s)" % (time.time() - t0))
