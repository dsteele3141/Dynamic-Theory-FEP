"""calibration_selection.py -- does selection on growth produce synchronisation and calibration? (doc 85)

Setting (Kelly / bet hedging, applied to the thermal ensemble of the internal states).
World and blanket as in docs 58, 82-84 (scalar, linear-Gaussian, fixed-blanket mean g b):
    E[eta | b] = beta b,  Var(eta | b) = s_post.
Map the internal state into external units, x = (beta/g) mu. At commitment (e.g. a fate decision)
the internal state is a thermal sample, x ~ N(alpha b, V), V = (beta/g)^2 kT/k, so
    kappa = k g^2 s_post / (beta^2 kT) = s_post / V.
A clonal population shares the cue b (common blanket signal) and faces one environment eta per
generation. Each individual reproduces with f(x, eta) = exp(-(x - eta)^2 / (2 w^2)): w is the width
of the selection window. A genotype's long-run growth rate (Kelly) is
    Lam(alpha, V) = E ln Int N(x; alpha b, V) f dx
                  = const - 1/2 ln(V + w^2) - (s_post + (beta - alpha)^2 Var b) / (2 (V + w^2)).
Hence alpha* = beta (synchronisation) and V* = s_post - w^2, i.e.
    kappa* = s_post / (s_post - w^2)  ->  1  as  w -> 0     (calibration as a LIMIT).

 S1  Analytic optimum: in 200 random worlds (Lyapunov s_post, beta), direct numerical maximisation
     of the exact Lam gives alpha* = beta and kappa* = s_post/(s_post - w^2) for w^2/s_post in
     {0.01, 0.05, 0.25, 0.5}; kappa* - 1 = w^2/(s_post - w^2); Lam is concave in ln V at V*.
 S2  Infinite population with mutation, fluctuating environment (one draw per generation):
     the genotype distribution over ln V settles at the predicted kappa* (within 5 %) for
     w^2/s_post = 0.05, 0.25, 0.5, starting either side.
 S3  Individual-based population (N individuals, each draws its own thermal x; multinomial
     reproduction; mutation of ln V): median kappa settles at kappa* (within 10 %), from 0.3 kappa*
     and 3 kappa*.
 S4  Negative control: independent environments per individual (no common environment).
     Selection then acts on arithmetic mean fitness and drives V -> 0 (kappa -> its upper bound):
     no calibration.
 S5  Synchronisation is selected too: an infinite population over the gain alpha (V fixed) settles
     at alpha = beta (within 2 %), concentrated; control: with Var b = 0 there is no selection on alpha
     and the genotype distribution only spreads by mutation (> 4x wider).  [Premise fix: the first
     control tested the mean, which a boundary at alpha = 0 shifts; the width is the right test.]
"""
import time
import numpy as np
from scipy.linalg import solve_continuous_lyapunov as lyap
from scipy.optimize import minimize

t0 = time.time()
rng = np.random.default_rng(85)
out = []
OUT = "../results/calibration_selection.out.txt"


def check(name, ok, msg):
    line = "CHECK %s : %s   %s" % (name, "OK" if ok else "FAIL", msg)
    print(line, flush=True); out.append(line)
    if not ok:
        open(OUT, "w").write("\n".join(out) + "\nFAILED %s\n" % name)
        raise SystemExit("FAILED " + name)


def world_stats():
    th, lam, c, De, Ds = rng.uniform(0.3, 2), rng.uniform(0.3, 2), rng.uniform(0.5, 2), rng.uniform(0.2, 1), rng.uniform(0.05, 0.5)
    B = np.array([[th, 0], [-c, lam]]); X = lyap(B, 2 * np.diag([De, Ds]))
    Vb = X[1, 1]; beta = X[0, 1] / Vb; spost = X[0, 0] - X[0, 1]**2 / Vb
    return spost, beta, Vb


def Lam(alpha, V, w2, spost, beta, Vb):
    return -0.5 * np.log(V + w2) - (spost + (beta - alpha)**2 * Vb) / (2 * (V + w2)) + 0.5 * np.log(w2)


# ---------------- S1 ----------------
emax, amax, conc = 0.0, 0.0, True
for _ in range(200):
    spost, beta, Vb = world_stats()
    for r in (0.01, 0.05, 0.25, 0.5):
        w2 = r * spost
        res = minimize(lambda p: -Lam(p[0], np.exp(p[1]), w2, spost, beta, Vb), [0.5 * beta, np.log(spost)],
                       method="Nelder-Mead", options=dict(xatol=1e-12, fatol=1e-15, maxiter=20000))
        a, V = res.x[0], np.exp(res.x[1])
        emax = max(emax, abs((spost / V) / (1 / (1 - r)) - 1)); amax = max(amax, abs(a / beta - 1))
        h = 1e-3; f = lambda lv: Lam(beta, np.exp(lv), w2, spost, beta, Vb)
        lv = np.log(spost - w2); conc &= (f(lv + h) - 2 * f(lv) + f(lv - h)) / h**2 < 0
check("S1", emax < 1e-5 and amax < 1e-5 and conc,
      "exact Kelly optimum, 200 worlds x 4 widths: alpha* = beta (max dev %.1e), kappa* = s_post/(s_post - w^2) "
      "(max rel dev %.1e), concave in ln V; kappa* = 1.010, 1.053, 1.333, 2.000 for w^2/s_post = 0.01, 0.05, 0.25, 0.5"
      % (amax, emax))

# ---------------- S2 ----------------
spost, beta, Vb = 1.0, 1.0, 1.0          # mapped units: only s_post matters for V; set s_post = 1
lv = np.linspace(np.log(1e-3), np.log(10.0), 401); V = np.exp(lv); dl = lv[1] - lv[0]
ker = np.exp(-0.5 * (np.arange(-6, 7) * dl / 0.02)**2); ker /= ker.sum()


def inf_pop(w2, start, gens=40000, indep=False):
    p = np.exp(-0.5 * ((lv - start) / 0.1)**2); p /= p.sum(); acc = []
    for t in range(gens):
        if indep:                                        # arithmetic mean fitness over independent draws
            wt = np.sqrt(w2 / (V + w2 + spost))
        else:
            d = rng.normal() * np.sqrt(spost)
            wt = np.sqrt(w2 / (V + w2)) * np.exp(-d**2 / (2 * (V + w2)))
        p = p * wt; p /= p.sum()
        p = np.convolve(p, ker, mode="same"); p /= p.sum()
        if t > gens // 2:
            acc.append(p @ lv)
    return spost / np.exp(np.mean(acc))


worst, rows = 0.0, []
for r in (0.05, 0.25, 0.5):
    ks = 1 / (1 - r)
    for start in (np.log(spost / (0.3 * ks)), np.log(min(spost / (3 * ks), 9.0))):
        k = inf_pop(r * spost, start); worst = max(worst, abs(k / ks - 1)); rows.append("%.3f" % k)
check("S2", worst < 0.05,
      "infinite population, fluctuating common environment: kappa -> %s vs predicted 1.053, 1.053, 1.333, 1.333, 2.000, 2.000 "
      "(max rel dev %.3f)" % (", ".join(rows), worst))

# ---------------- S3 ----------------
def agents(w2, k0, N=4000, gens=4000, indep=False, sm=0.02):
    lV = np.full(N, np.log(spost / k0)) + rng.normal(scale=0.05, size=N); med = []
    for t in range(gens):
        x = rng.normal(size=N) * np.exp(0.5 * lV)
        d = rng.normal(size=N if indep else 1) * np.sqrt(spost)
        f = np.exp(-(x - d)**2 / (2 * w2)) + 1e-300
        idx = rng.choice(N, size=N, p=f / f.sum())
        lV = np.clip(lV[idx] + rng.normal(scale=sm, size=N), np.log(1e-4), np.log(10.0))
        if t > gens // 2 and t % 10 == 0:
            med.append(np.median(lV))
    return spost / np.exp(np.mean(med))


r = 0.25; ks = 1 / (1 - r)
kA, kB = agents(r * spost, 0.3 * ks), agents(r * spost, 3 * ks)
check("S3", abs(kA / ks - 1) < 0.10 and abs(kB / ks - 1) < 0.10,
      "individual-based (N = 4000, w^2 = 0.25 s_post): kappa from 0.3 kappa* -> %.3f, from 3 kappa* -> %.3f (kappa* = %.3f)"
      % (kA, kB, ks))

# ---------------- S4 ----------------
kI = inf_pop(r * spost, np.log(spost / ks), gens=20000, indep=True)
kIa = agents(r * spost, ks, gens=3000, indep=True)
check("S4", kI > 50 * ks and kIa > 10 * ks,
      "control, independent environments per individual: kappa -> %.0f (infinite pop.) and %.0f (individual-based) "
      "vs kappa* = %.3f with a common environment: selection then favours the narrowest internal spread" % (kI, kIa, ks))

# ---------------- S5 ----------------
ag = np.linspace(0.0, 2.0, 401); dA = ag[1] - ag[0]
kerA = np.exp(-0.5 * (np.arange(-6, 7) * dA / 0.004)**2); kerA /= kerA.sum()


def inf_alpha(Vbv, gens=20000, start=0.4, Vfix=0.75):
    p = np.exp(-0.5 * ((ag - start) / 0.05)**2); p /= p.sum(); acc = []
    for t in range(gens):
        d = rng.normal() * np.sqrt(spost); b = rng.normal() * np.sqrt(Vbv)
        e = d + (beta - ag) * b                                    # eta - alpha b
        wt = np.exp(-e**2 / (2 * (Vfix + 0.25)))
        p = p * wt; p /= p.sum(); p = np.convolve(p, kerA, mode="same"); p /= p.sum()
        if t > gens // 2:
            acc.append(p @ ag)
    sd = np.sqrt(p @ ag**2 - (p @ ag)**2)
    return np.mean(acc), sd


aS, sS = inf_alpha(1.0); a0, s0 = inf_alpha(0.0)
check("S5", abs(aS / beta - 1) < 0.02 and sS < 0.1 and s0 > 4 * sS,
      "synchronisation selected: alpha -> %.4f (beta = 1) from 0.4, genotype spread %.3f; control Var b = 0: no selection, spread %.3f (mutation only)"
      % (aS, sS, s0))

line = "ALL CHECKS PASSED (%.0f s)" % (time.time() - t0); print(line); out.append(line)
open(OUT, "w").write("\n".join(out) + "\n")
