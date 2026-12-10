"""Kushner-Stratonovich as the Ito limit of the Fisher-Rao F-flow (doc 71; spine row 4, doc 65 condition 3).

Continuous observation dy = h(x) dt + sqrt(r) dV.  Kushner-Stratonovich (Ito):
    dq = L*q dt + q (h - E_q h)(dy - E_q h dt)/r .
Log form (Ito's lemma):  d ln q = (L*q/q) dt + (h - m)(dy - m dt)/r - (h - m)^2 dt/(2r),   m = E_q h.
Claim: the correction part differs from the log-likelihood increment  dl = h dy/r - h^2 dt/(2r)  by a constant in x,
so KS correction = exp-tilt by dl = the Fisher-Rao replicator flow of dl for unit pseudo-time (doc 65 Thm 3),
exactly; the Ito term -(h-m)^2 dt/(2r) is what makes it so.  The F-flow for pseudo-time tau (doc 65 Thm 2)
tempers dl by beta = 1 - exp(-tau); in the limit that is KS with sensor noise r/beta.

K1  Algebra: [KS log-increment] - dl is x-independent (any q, dy, dt).
K2  Static hidden state, closed-form posterior q0 exp(h Y/r - h^2 T/(2r)): the tilt is exact at every step size;
    the Ito-Euler KS scheme converges to it; dropping the Ito term converges to the wrong density.
K3  Double-well diffusion (doc 64/65): the discrete Bayes filter and the Ito-Euler KS filter converge to one
    continuum filter as dt -> 0 (common observation path); the no-Ito scheme does not.
K4  Finite relaxation: the tempered F-flow filter (tau = 1, beta = 0.632) has a continuum limit, but it is NOT
    the Ito KS equation with noise r/beta (control; the data's quadratic variation is r, not r/beta).  Ito's lemma
    on the normalised tilt gives
        dq/q = (beta/r)(h - m)(dy - beta m dt) + (beta^2 - beta)(h^2 - E h^2) dt/(2r)
             = [KS with r/beta] - beta(1 - beta)/(2r) [(h - m)^2 - Var_q h] dt,
    and the Ito-Euler scheme of that equation converges to it.  Its distance from the exact filter is the
    departure of under-confidence.  (First run tested "KS with r/beta" and failed: that claim was wrong.)
"""
import time
import numpy as np
from scipy.linalg import expm

t0 = time.time()
rng = np.random.default_rng(71)


def log(s):
    print(s, flush=True)


def check(name, ok, msg):
    log("CHECK %s : %s   %s" % (name, "OK" if ok else "FAIL", msg))
    if not ok:
        raise SystemExit("FAILED " + name)


xs = np.linspace(-2.6, 2.6, 241); hs = xs[1] - xs[0]
H = xs.copy()                      # sensor h(x) = x
r = 0.5


def nrm(q):
    return q / (q.sum() * hs)


def E(q, g):
    return (q * g).sum() * hs


def L1(p, q):
    return np.abs(p - q).sum() * hs


def bern(z):
    out = np.ones_like(z); m = np.abs(z) > 1e-12
    out[m] = z[m] / np.expm1(z[m]); return out


# ---------------------------------------------------------------- K1 algebra
errs = []
for _ in range(200):
    q = nrm(np.exp(rng.normal(size=xs.size).cumsum() * 0.2 - xs ** 2))
    dt = 10 ** rng.uniform(-4, -1); dy = rng.normal() * np.sqrt(r * dt) + rng.normal() * dt
    m = E(q, H)
    ks = (H - m) * (dy - m * dt) / r - (H - m) ** 2 * dt / (2 * r)
    dl = H * dy / r - H ** 2 * dt / (2 * r)
    d = ks - dl
    errs.append(np.std(d) / (np.abs(ks).max() + 1e-300))
    const = -m * dy / r + m ** 2 * dt / (2 * r)
    errs.append(np.abs(d - const).max() / (np.abs(ks).max() + 1e-300))
check("K1 KS log-increment = log-likelihood increment + x-independent constant", max(errs) < 1e-12,
      "max relative x-dependence %.1e over 200 random (q, dy, dt); constant = -m dy/r + m^2 dt/(2r)" % max(errs))

# ---------------------------------------------------------------- K2 static hidden state
q0 = nrm(np.exp(-2 * (-xs ** 2 + 0.5 * xs ** 4)))
T, xstar, nf, npath = 1.0, 0.7, 2 ** 15, 8
NS = (64, 256, 1024, 4096, 8192)
acc = {n: np.zeros(3) for n in NS}
for _ in range(npath):
    dyf = xstar * T / nf + np.sqrt(r * T / nf) * rng.standard_normal(nf)
    post = nrm(q0 * np.exp(H * dyf.sum() / r - H ** 2 * T / (2 * r)))
    for n in NS:
        dy = dyf.reshape(n, -1).sum(1); dt = T / n
        qt = q0.copy(); qk = q0.copy(); qn = q0.copy()
        for k in range(n):
            qt = nrm(qt * np.exp(H * dy[k] / r - H ** 2 * dt / (2 * r)))
            m = E(qk, H); qk = nrm(np.maximum(qk * (1 + (H - m) * (dy[k] - m * dt) / r), 0))
            m = E(qn, H); qn = nrm(qn * np.exp((H - m) * (dy[k] - m * dt) / r))
        acc[n] += np.array([L1(qt, post), L1(qk, post), L1(qn, post)]) / npath
rows = [(n,) + tuple(acc[n]) for n in NS]
for n, et, ek, en in rows:
    log("   n = %5d steps: tilt %.1e   Ito-Euler KS %.2e   no-Ito %.3f" % (n, et, ek, en))
ok_order = np.polyfit(np.log([r_[0] for r_ in rows]), np.log([r_[2] for r_ in rows]), 1)[0]
check("K2 static: tilt exact, Ito-Euler KS converges, no-Ito converges to the wrong posterior",
      max(r_[1] for r_ in rows) < 1e-10 and all(np.diff([r_[2] for r_ in rows]) < 0)
      and 0.3 < -ok_order < 0.8 and min(r_[3] for r_ in rows) > 0.1
      and abs(rows[-1][3] - rows[-2][3]) < 0.1 * rows[-1][3],
      "tilt <= %.0e; KS strong order %.2f (Euler-Maruyama: 1/2), mean of 8 paths; no-Ito L1 plateau %.3f" % (max(r_[1] for r_ in rows), -ok_order, rows[-1][3]))

# ---------------------------------------------------------------- K3/K4 double-well filter
f = lambda z: 2 * (z - z ** 3)
D = 0.5
xf = 0.5 * (xs[1:] + xs[:-1]); Pe = f(xf) * hs / D
a_ = D / hs * bern(-Pe); c_ = -D / hs * bern(Pe)
A = np.zeros((xs.size, xs.size)); j = np.arange(xs.size - 1)
A[j, j] -= a_ / hs; A[j, j + 1] -= c_ / hs; A[j + 1, j] += a_ / hs; A[j + 1, j + 1] += c_ / hs
pss = nrm(np.exp(-2 * (-xs ** 2 + 0.5 * xs ** 4)))

Tt, dref, ntr = 10.0, 0.04 / 64, 4
DTS = [0.04, 0.02, 0.01, 0.005, 0.0025]
beta = 1 - np.exp(-1.0)
nref = int(round(Tt / dref))
Pm = {d: expm(A * d) for d in DTS + [dref]}


def run(dy, d, kind, b=1.0, rr=r):
    q = pss.copy(); out = []; P = Pm[d]; every = int(round(0.04 / d))
    for k in range(dy.size):
        q = np.maximum(P @ q, 0)
        if kind == "bayes":
            q = q * np.exp(b * (H * dy[k] / rr - H ** 2 * d / (2 * rr)))
        elif kind == "ks":
            m = E(nrm(q), H); q = np.maximum(q * (1 + (H - m) * (dy[k] - m * d) / rr), 0)
        elif kind == "ksb":
            qq = nrm(q); m = E(qq, H); m2 = E(qq, H ** 2)
            q = np.maximum(q * (1 + (b / r) * (H - m) * (dy[k] - b * m * d)
                                + (b * b - b) * (H ** 2 - m2) * d / (2 * r)), 0)
        else:
            m = E(nrm(q), H); q = q * np.exp((H - m) * (dy[k] - m * d) / rr)
        q = nrm(q)
        if (k + 1) % every == 0:
            out.append(q)
    return np.array(out)


res = {}
mse = {"ref": 0.0, "temp": 0.0}
for tr in range(ntr):
    x = 1.0; xp = []; dyf = np.empty(nref)
    for k in range(nref):
        dyf[k] = x * dref + np.sqrt(r * dref) * rng.standard_normal()
        x = x + f(x) * dref + np.sqrt(dref) * rng.standard_normal()
        if (k + 1) % 64 == 0:
            xp.append(x)
    xp = np.array(xp)
    ref = run(dyf, dref, "bayes")
    ref_t = run(dyf, dref, "bayes", b=beta)
    for d in DTS:
        dy = dyf.reshape(-1, int(round(d / dref))).sum(1)
        for kind, args, cmp in (("bayes", {}, ref), ("ks", {}, ref), ("noito", {}, ref),
                                ("bayes", {"b": beta}, ref_t), ("ks", {"rr": r / beta}, ref_t),
                                ("ksb", {"b": beta}, ref_t)):
            key = (kind, "temp" if args else "", d)
            q = run(dy, d, kind, **args)
            e = np.mean([L1(q[i], cmp[i]) for i in range(len(q))])
            res[key] = res.get(key, 0) + e / ntr
            if kind == "bayes" and args:
                res[("temp_vs_r", "", d)] = res.get(("temp_vs_r", "", d), 0) + np.mean(
                    [L1(q[i], ref[i]) for i in range(len(q))]) / ntr
                if d == DTS[-1]:
                    mse["temp"] += np.mean(((q * xs).sum(1) * hs - xp) ** 2) / ntr
    mse["ref"] += np.mean(((ref * xs).sum(1) * hs - xp) ** 2) / ntr

log("   double well, %d trajectories, T = %.0f, reference dt = %.6f; mean L1 distance to the reference:" % (ntr, Tt, dref))
log("   dt       Bayes   Ito-KS  no-Ito | tempered: Bayes_beta  Ito-KS(r/beta)  corrected Ito | Bayes_beta vs exact")
for d in DTS:
    log("   %.4f   %.4f  %.4f  %.4f |           %.4f      %.4f          %.4f        | %.4f" % (
        d, res[("bayes", "", d)], res[("ks", "", d)], res[("noito", "", d)], res[("bayes", "temp", d)],
        res[("ks", "temp", d)], res[("ksb", "temp", d)], res[("temp_vs_r", "", d)]))
seq = lambda k: [res[(k[0], k[1], d)] for d in DTS]
order = lambda v: np.polyfit(np.log(DTS), np.log(v), 1)[0]
b_, k_, n_, t_, tr_ = seq(("bayes", "")), seq(("ks", "")), seq(("noito", "")), seq(("bayes", "temp")), seq(("temp_vs_r", ""))
kn_, kb_ = seq(("ks", "temp")), seq(("ksb", "temp"))
mono = lambda v: all(np.diff(v) < 0)
check("K3 discrete Bayes and Ito-Euler KS converge to one continuum filter; no-Ito does not",
      mono(b_) and mono(k_) and b_[-1] < b_[0] / 2.5 and k_[-1] < k_[0] / 2.5 and n_[-1] > 0.5 * n_[0] and n_[-1] > 5 * k_[-1],
      "orders: Bayes %.2f, KS %.2f; no-Ito L1 %.3f -> %.3f (no convergence)" % (order(b_), order(k_), n_[0], n_[-1]))
check("K4 tempered F-flow has the corrected Ito limit, not KS(r/beta); it departs from the exact filter",
      mono(t_) and t_[-1] < t_[0] / 2.5 and mono(kb_) and kb_[-1] < kb_[0] / 2.5
      and kn_[-1] > 0.5 * kn_[0] and kn_[-1] > 3 * kb_[-1] and tr_[-1] > 10 * t_[-1],
      "beta %.3f: Bayes_beta order %.2f, corrected Ito order %.2f (L1 %.4f); naive KS(r/beta) plateau %.4f; "
      "distance from exact filter %.3f; posterior-mean MSE %.4f vs exact %.4f (4 paths, T = 10)"
      % (beta, order(t_), order(kb_), kb_[-1], kn_[-1], tr_[-1], mse["temp"], mse["ref"]))
log("ALL CHECKS PASSED  (%.1f s)" % (time.time() - t0))
