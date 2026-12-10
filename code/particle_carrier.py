"""A physical carrier for the density of row 4 (doc 72; doc 65 sec 7, doc 71).

Docs 65/71: inference is exact (Bayes = Fisher-Rao F-flow; Kushner-Stratonovich = its Ito limit) only if the
internal state mu IS the whole density q.  Here q is carried by N physical subsystems, each obeying the same
Langevin dynamics dx = f dt + sigma dW as the hidden state, and the question is whether their empirical density
follows the exact filter, with what error, and how the data must couple to them.

Two couplings:
  (a) birth-death (replicator): each particle is reweighted by exp(dl) and the population resampled
      (selection: the discrete-time Fisher-Rao F-flow acting on a population);
  (b) feedback particle filter (Yang, Mehta & Meyn 2013): no weights, no births or deaths; every particle feels
      a force  K(x) o (dy - (h(x) + h_bar) dt/2),  with  (p K)' = -(h - h_bar) p / r  (1-D Poisson equation),
      i.e. a mean-field interacting particle system whose density obeys Kushner-Stratonovich exactly as N -> inf.

Reference: exact grid filter (doc 65/71 generator exponential + Bayes tilt), dt = 0.005.
P1  birth-death carrier converges to the exact filter at the Monte Carlo rate N^(-1/2).
P2  feedback (force-only) carrier converges to the exact filter.
P3  both beat the Gaussian (EKF / Laplace-type) closure above a modest N.
P4  control: an uncoupled population (the same N Langevin particles, no data coupling) does not converge.
"""
import time
import numpy as np
from scipy.linalg import expm

t0 = time.time()
rng = np.random.default_rng(72)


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
f = lambda z: 2 * (z - z ** 3)
fp = lambda z: 2 * (1 - 3 * z ** 2)
r, D, dt, sub, T = 0.5, 0.5, 0.005, 5, 10.0
nobs = int(round(T / dt)); ddt = dt / sub
xf = 0.5 * (xs[1:] + xs[:-1]); Pe = f(xf) * hs / D
a_ = D / hs * bern(-Pe); c_ = -D / hs * bern(Pe)
A = np.zeros((xs.size, xs.size)); j = np.arange(xs.size - 1)
A[j, j] -= a_ / hs; A[j, j + 1] -= c_ / hs; A[j + 1, j] += a_ / hs; A[j + 1, j + 1] += c_ / hs
P = expm(A * dt)
pss = np.exp(-2 * (-xs ** 2 + 0.5 * xs ** 4)); pss /= pss.sum() * hs
cdf = np.cumsum(pss) * hs; cdf /= cdf[-1]


def sample_prior(n):
    return np.interp(rng.random(n), cdf, xs)


def langevin(x):
    for _ in range(sub):
        x = x + f(x) * ddt + np.sqrt(ddt) * rng.standard_normal(x.size)
    return np.clip(x, xs[0], xs[-1])


def grid_filter(dy):
    q = pss.copy(); m = np.empty(nobs)
    for k in range(nobs):
        q = np.maximum(P @ q, 0) * np.exp(xs * dy[k] / r - xs ** 2 * dt / (2 * r)); q /= q.sum() * hs
        m[k] = (q * xs).sum() * hs
    return m


def bootstrap(dy, n):
    x = sample_prior(n); m = np.empty(nobs)
    for k in range(nobs):
        x = langevin(x)
        lw = x * dy[k] / r - x ** 2 * dt / (2 * r); w = np.exp(lw - lw.max()); w /= w.sum()
        m[k] = (w * x).sum()
        u = (rng.random() + np.arange(n)) / n                         # systematic resampling
        x = x[np.minimum(np.searchsorted(np.cumsum(w), u), n - 1)]
    return m


ker = None


def kde(x, n):
    bw = 1.06 * max(np.std(x), 0.05) * n ** -0.2
    hist = np.bincount(np.clip(np.rint((x - xs[0]) / hs).astype(int), 0, xs.size - 1), minlength=xs.size)
    kx = np.arange(-60, 61) * hs; g = np.exp(-0.5 * (kx / bw) ** 2)
    p = np.convolve(hist, g, mode="same"); return p / (p.sum() * hs)


def fpf(dy, n):
    x = sample_prior(n); m = np.empty(nobs); work = 0.0
    for k in range(nobs):
        x = langevin(x)
        p = kde(x, n); hb = (p * xs).sum() * hs
        pK = -np.cumsum((xs - hb) * p) * hs / r
        K = pK / np.maximum(p, 1e-3); dK = np.gradient(K, hs)
        Ki = np.interp(x, xs, K); dKi = np.interp(x, xs, dK)
        # Stratonovich gain term written in Ito form: + (1/2) r K K' dt
        dx = Ki * (dy[k] - 0.5 * (x + hb) * dt) + 0.5 * r * Ki * dKi * dt
        work += np.mean(Ki ** 2) * r * dt / T
        x = np.clip(x + dx, xs[0], xs[-1])
        m[k] = x.mean()
    return m, work


def ekf(dy):
    mu, V = (pss * xs).sum() * hs, (pss * xs ** 2).sum() * hs; m = np.empty(nobs)
    for k in range(nobs):
        for _ in range(sub):
            mu, V = mu + f(mu) * ddt, V + (2 * fp(mu) * V + 1.0) * ddt
        G = V / (V + r / dt); mu, V = mu + G * (dy[k] / dt - mu), (1 - G) * V
        m[k] = mu
    return m


def uncoupled(n):
    x = sample_prior(n); m = np.empty(nobs)
    for k in range(nobs):
        x = langevin(x); m[k] = x.mean()
    return m


NS = (100, 400, 1600, 6400)
ntr, nrep = 4, 2
err = {key: np.zeros(len(NS)) for key in ("boot", "fpf", "unc")}
e_ekf, work_n = 0.0, np.zeros(len(NS))
for tr in range(ntr):
    x, dy = 1.0, np.empty(nobs)
    for k in range(nobs):
        s = 0.0
        for _ in range(sub):
            s += x * ddt + np.sqrt(r * ddt) * rng.standard_normal()
            x = x + f(x) * ddt + np.sqrt(ddt) * rng.standard_normal()
        dy[k] = s
    ref = grid_filter(dy)
    e_ekf += np.mean(np.abs(ekf(dy) - ref)) / ntr
    for i, n in enumerate(NS):
        for _ in range(nrep):
            err["boot"][i] += np.mean(np.abs(bootstrap(dy, n) - ref)) / (ntr * nrep)
            mf, w = fpf(dy, n)
            err["fpf"][i] += np.mean(np.abs(mf - ref)) / (ntr * nrep); work_n[i] += w / (ntr * nrep)
            err["unc"][i] += np.mean(np.abs(uncoupled(n) - ref)) / (ntr * nrep)
    log("   trajectory %d done (%.0f s)" % (tr + 1, time.time() - t0))

log("   time-averaged |posterior-mean error| vs the exact grid filter (%d paths x %d replicates, T = %.0f):" % (ntr, nrep, T))
log("   N        birth-death   feedback force   uncoupled   (EKF/Gaussian closure: %.4f)" % e_ekf)
for i, n in enumerate(NS):
    log("   %5d    %.4f        %.4f           %.4f      FPF mean control intensity r<K^2> = %.3f" % (
        n, err["boot"][i], err["fpf"][i], err["unc"][i], work_n[i]))
slope = lambda v: np.polyfit(np.log(NS), np.log(v), 1)[0]
sb, sf, su = slope(err["boot"]), slope(err["fpf"]), slope(err["unc"])
mono = lambda v: all(np.diff(v) < 0)
check("P1 birth-death (replicator) carrier converges to the exact filter at the Monte Carlo rate",
      mono(err["boot"]) and -0.65 < sb < -0.35, "slope %.2f in N (Monte Carlo: -1/2); error %.4f -> %.4f"
      % (sb, err["boot"][0], err["boot"][-1]))
check("P2 feedback-force carrier (no weights, no births) converges to the exact filter",
      mono(err["fpf"]) and sf < -0.25 and err["fpf"][-1] < err["fpf"][0] / 2.5,
      "slope %.2f in N; error %.4f -> %.4f" % (sf, err["fpf"][0], err["fpf"][-1]))
nb = next((n for n, e in zip(NS, err["boot"]) if e < e_ekf), None)
nf = next((n for n, e in zip(NS, err["fpf"]) if e < e_ekf), None)
check("P3 both carriers beat the Gaussian closure above a modest N", nb is not None and nf is not None,
      "EKF error %.4f; birth-death below it from N = %s, feedback from N = %s" % (e_ekf, nb, nf))
check("P4 control: an uncoupled population does not converge", abs(su) < 0.1 and err["unc"][-1] > 5 * err["boot"][-1],
      "slope %.2f; error %.4f at N = %d" % (su, err["unc"][-1], NS[-1]))
log("ALL CHECKS PASSED  (%.1f s)" % (time.time() - t0))
