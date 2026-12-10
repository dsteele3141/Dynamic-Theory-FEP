"""Nonlinear chemical drive (doc 77): Schlogl network, bistable, one temperature.

Channels (mass action, volume Om, count n; chemostats absorbed in rates):
  c1: A + 2X <-> 3X   w+ = k1a n(n-1)/Om,      w- = k2 n(n-1)(n-2)/Om^2
  c2: B <-> X         w+ = k3b Om,             w- = k4 n
Deterministic: dx/dt = k1a x^2 - k2 x^3 - k4 x + k3b. Cycle affinity A = ln(k1a k4 / (k2 k3b)) (kT = 1).
Base: k1a = 6, k2 = 1, k4 = 11, k3b = 6 -> fixed points x = 1, 2, 3 (bistable), A = ln 11.

Checks:
  S1  Control A = 0 (k3b = 66): exact NESS Poisson, per-channel detailed balance, sigma = 0.
  S2  Bistable, driven: exact density bimodal; channel current J != 0; sigma = J*A exactly. The 1-D Langevin
      layer has Q = 0 and zero stationary current, so it registers no dissipation at all.
  S3  Coexistence point (equal well weights), exact vs chemical Fokker-Planck: report only (they converge).
  S3b Switching time, exact MFPT vs FP MFPT: ln ratio = -Om*dPhi, dPhi = int [ln r - 2(r-1)/(r+1)] across the
      barrier; negligible for near-balanced wells, ~2.6 nats at Om = 100 for wells (1,10,40).
  S4  Fluctuation-response: perturb both X-producing channels by e^h (shifts mu_X). R = (d<n>/dh) / Var(n).
      Holds (R = 1) at every A: a 1-D birth-death identity, so the static FDT cannot witness the drive.
  S5  Relaxation at the bistable point: KL(p_t || p_ss) decreases monotonically.
"""
import time, numpy as np
from scipy.linalg import expm
from scipy.stats import poisson

t0 = time.time()
def log(*a): print(*a, flush=True)
def check(name, ok, msg):
    log(("PASS " if ok else "FAIL ") + name + ": " + msg)
    if not ok: raise SystemExit("FAILED " + name)

K1A, K2, K4 = 6.0, 1.0, 11.0
def rates(n, Om, k3b, h=0.0):
    n = np.asarray(n, float)
    u1 = np.exp(h)*K1A*n*(n - 1)/Om
    d1 = K2*n*(n - 1)*(n - 2)/Om**2
    u2 = np.exp(h)*k3b*Om*np.ones_like(n)
    d2 = K4*n
    return u1, d1, u2, d2
def affinity(k3b): return np.log(K1A*K4/(K2*k3b))
def nmax(Om, k3b): return int(Om*max(4.0, 1.5*k3b/K4 + 2) + 15*np.sqrt(Om) + 30)

def exact(Om, k3b, h=0.0):
    N = nmax(Om, k3b); n = np.arange(N)
    u1, d1, u2, d2 = rates(n, Om, k3b, h)
    up, dn = u1 + u2, d1 + d2
    lp = np.zeros(N)
    lp[1:] = np.cumsum(np.log(up[:-1]) - np.log(dn[1:]))
    p = np.exp(lp - lp.max()); return n, p/p.sum()

def fp(Om, k3b):
    """Chemical Fokker-Planck: p ∝ exp(∫ 2v/D)/D, v = w+ - w-, D = w+ + w-, on the same integer grid."""
    N = nmax(Om, k3b); x = np.arange(1, N, dtype=float) + 0.5
    u1, d1, u2, d2 = rates(x, Om, k3b)
    v, D = u1 + u2 - d1 - d2, u1 + u2 + d1 + d2
    phi = np.concatenate([[0.0], np.cumsum(2*v/D)[:-1]])
    lp = phi - np.log(D); p = np.exp(lp - lp.max()); return x, p/p.sum()

def unstable_point(k3b):
    r = np.roots([-K2, K1A, -K4, k3b]); r = np.sort(r[np.isreal(r)].real)
    return r[1] if len(r) == 3 else None

def well_logratio(x, p, Om, k3b):
    xs = unstable_point(k3b); cut = xs*Om
    return np.log(p[x > cut].sum()/p[x <= cut].sum())

# ---- S1 control --------------------------------------------------------------------
Om = 100
k3b0 = K1A*K4/K2
n, p = exact(Om, k3b0)
u1, d1, u2, d2 = rates(n, Om, k3b0)
fmax = max((p[:-1]*u1[:-1]).max(), (p[:-1]*u2[:-1]).max())   # imbalance relative to the largest channel flux
db1 = np.abs(p[:-1]*u1[:-1] - p[1:]*d1[1:]).max()/fmax
db2 = np.abs(p[:-1]*u2[:-1] - p[1:]*d2[1:]).max()/fmax
lam = k3b0/K4
tv = 0.5*np.abs(p - poisson.pmf(n, lam*Om)).sum()
check("S1", abs(affinity(k3b0)) < 1e-12 and tv < 1e-9 and max(db1, db2) < 1e-12,
      f"A=0: Poisson(mean {lam*Om:.0f}) TV={tv:.1e}; per-channel imbalance {max(db1, db2):.1e}")

# ---- S2 bistable, driven ---------------------------------------------------------------
k3b = 6.0; A = affinity(k3b)
n, p = exact(Om, k3b)
u1, d1, u2, d2 = rates(n, Om, k3b)
J1 = (p[:-1]*u1[:-1] - p[1:]*d1[1:]); J2 = (p[:-1]*u2[:-1] - p[1:]*d2[1:])
sig = 0.0
for J_, f_, b_ in [(J1, p[:-1]*u1[:-1], p[1:]*d1[1:]), (J2, p[:-1]*u2[:-1], p[1:]*d2[1:])]:
    m = (f_ > 1e-300) & (b_ > 1e-300); sig += (J_[m]*np.log(f_[m]/b_[m])).sum()
Jtot = J1.sum()
peaks = [i for i in range(1, len(p) - 1) if p[i] > p[i-1] and p[i] > p[i+1] and p[i] > 1e-12]
log(f"S2 A=ln11={A:.4f}: peaks at n={peaks}; channel current sum J1={Jtot:.4f} (net J1+J2 per edge max "
    f"{np.abs(J1 + J2).max():.1e}); sigma={sig:.4f}; J*A={Jtot*A:.4f}")
check("S2", len(peaks) == 2 and Jtot > 1 and abs(sig/(Jtot*A) - 1) < 1e-9 and np.abs(J1 + J2).max() < 1e-9*Jtot,
      "bimodal; driven (sigma = J*A > 0) while the 1-D Langevin layer has Q = 0 and zero current")

# ---- S3 dominant well: exact vs Fokker-Planck ----------------------------------------------------
def coexist(fun, Om):
    lo, hi = 5.63, 6.37   # inside the bistable window (5.615, 6.385)
    g = lambda k: well_logratio(*fun(Om, k), Om, k)
    assert g(lo)*g(hi) < 0
    for _ in range(60):
        mid = 0.5*(lo + hi)
        if g(lo)*g(mid) <= 0: hi = mid
        else: lo = mid
    return 0.5*(lo + hi)
res = {}
for Omx in [50, 100, 200]:
    ke, kf = coexist(exact, Omx), coexist(fp, Omx)
    km = 0.5*(ke + kf)
    le = well_logratio(*exact(Omx, km), Omx, km); lf = well_logratio(*fp(Omx, km), Omx, km)
    res[Omx] = (ke, kf, le, lf)
    log(f"S3 Om={Omx:3d}: coexistence k3b exact={ke:.4f} FP={kf:.4f}; at k3b={km:.4f}: "
        f"ln(P_high/P_low) exact={le:+.3f} FP={lf:+.3f}")
log("S3 (report only): first-run hypothesis 'exact and FP favour opposite wells' REFUTED - coexistence points converge")

# ---- S3b switching time: exact birth-death MFPT vs chemical Fokker-Planck MFPT --------------------
# First S3b version (base set 1,2,3 only, slope test) FAILED: there the exponent error is ~3.5e-7 per Om (max |ln r|
# = 0.022), invisible. Scoping run then showed it is set by |ln r| across the barrier: ~(ln r)^3/12 per unit x.
# Pre-specified for this version: wells at (1,a,b), slope of Delta = ln tau_exact - ln tau_FP between Om = 50 and 100
# equals -dPhi = -int_1^a [ln r - 2(r-1)/(r+1)] dx within 15% for (1,5,10) and (1,10,40); control (1,2,3): |Delta| < 0.01.
from scipy.special import logsumexp
def gen_rates(n, Om, pr):
    k1a, k4, k3b = pr; n = np.asarray(n, float)
    up = k1a*n*(n - 1)/Om + k3b*Om; dn = n*(n - 1)*(n - 2)/Om**2 + k4*n
    return up, dn
def params(a, b): return (1 + a + b, a + b + a*b, a*b)
def ln_tau_exact(Om, pr, x1, x2, b):
    N = int((b + 6)*Om) + 50; n = np.arange(N); up, dn = gen_rates(n, Om, pr)
    lp = np.zeros(N); lp[1:] = np.cumsum(np.log(up[:-1]) - np.log(dn[1:]))
    lcp = np.logaddexp.accumulate(lp); k = np.arange(int(round(x1*Om)), int(round(x2*Om)))
    return logsumexp(lcp[k] - np.log(up[k]) - lp[k])
def ln_tau_fp(Om, pr, x1, x2, m=40):
    y = np.linspace(0.5, x2*Om, int(m*x2*Om) + 1); dy = y[1] - y[0]
    up, dn = gen_rates(y, Om, pr); g = 2*(up - dn)/(up + dn); D = up + dn
    phi = np.concatenate([[0.0], np.cumsum(0.5*(g[1:] + g[:-1])*dy)])
    lps = phi - np.log(D)
    lcum = np.logaddexp.accumulate(np.concatenate([[-np.inf], np.logaddexp(lps[1:], lps[:-1]) + np.log(0.5*dy)]))
    li = np.log(2) + lcum - np.log(D) - lps; msk = y >= x1*Om; li = li[msk]
    return logsumexp(np.logaddexp(li[1:], li[:-1]) + np.log(0.5*dy))
def dphi(a, b):
    pr = params(a, b); xq = np.linspace(1, a, 40001)
    wp = pr[0]*xq**2 + pr[2]; wm = xq**3 + pr[1]*xq; r = wp/wm
    f = np.log(r) - 2*(r - 1)/(r + 1); return (0.5*(f[1:] + f[:-1])*np.diff(xq)).sum()
s3 = {}
for (a_, b_) in [(2, 3), (5, 10), (10, 40)]:
    pr = params(a_, b_); dP = dphi(a_, b_); Ds = {}
    for Omx in [25, 50, 100]:
        Ds[Omx] = ln_tau_exact(Omx, pr, 1, b_, b_) - ln_tau_fp(Omx, pr, 1, b_)
    slope = (Ds[100] - Ds[50])/50; s3[(a_, b_)] = (Ds, slope, -dP)
    log(f"S3b wells (1,{a_},{b_}) A={np.log(pr[0]*pr[1]/pr[2]):.3f}: Delta(25,50,100) = "
        f"{Ds[25]:+.4f} {Ds[50]:+.4f} {Ds[100]:+.4f}; slope={slope:+.3e} vs -dPhi={-dP:+.3e}")
ok = abs(s3[(2, 3)][0][100]) < 0.01 and all(abs(s3[k][1]/s3[k][2] - 1) < 0.15 for k in [(5, 10), (10, 40)])
check("S3b", ok, "Langevin-layer switching-time error = exp(-Om dPhi): negligible for near-balanced wells (control), "
      f"{s3[(10, 40)][0][100]:+.2f} nats at Om=100 for wells (1,10,40)")

# ---- S4 fluctuation-response ------------------------------------------------------------------------
def R_of(k3b, Om=100, h=1e-5):
    n, p0 = exact(Om, k3b); m0 = (n*p0).sum(); var = ((n - m0)**2*p0).sum()
    _, pp = exact(Om, k3b, h); _, pm = exact(Om, k3b, -h)
    return ((n*pp).sum() - (n*pm).sum())/(2*h)/var
Rs = {}
for k in [66.0, 30.0, 12.0, 8.0, 6.0]:
    Rs[k] = R_of(k); log(f"S4 k3b={k:5.1f} A={affinity(k):.3f}: R = response/variance = {Rs[k]:.5f}")
# First-run hypothesis (R != 1 when driven) FAILED: R = 1 at every A. Reason (structural): in a 1-D birth-death
# chain, multiplying every birth rate by e^h gives p_n(h) = e^{hn} p_n(0)/Z exactly, so d<n>/dh = Var(n) identically.
check("S4", all(abs(Rs[k] - 1) < 1e-6 for k in Rs),
      "static FDT for a uniform mu_X shift holds at EVERY affinity (1-D identity): the coarse static response is blind to the drive")

# ---- S5 relaxation -------------------------------------------------------------------------------------
Om5 = 30; n, pss = exact(Om5, 6.0); N = len(n)
u1, d1, u2, d2 = rates(n, Om5, 6.0); up, dn = u1 + u2, d1 + d2
L = np.zeros((N, N))
for i in range(N):
    if i + 1 < N: L[i+1, i] += up[i]; L[i, i] -= up[i]
    if i > 0: L[i-1, i] += dn[i]; L[i, i] -= dn[i]
p0 = np.zeros(N); p0[int(0.5*Om5)] = 1.0
ts = np.concatenate([np.linspace(0, 2, 41), np.geomspace(2.5, 2e4, 40)])
kl = []
for t in ts:
    pt = np.maximum(expm(L*t) @ p0, 0); m = pt > 1e-300
    kl.append(float((pt[m]*np.log(pt[m]/pss[m])).sum()))
kl = np.array(kl)
log(f"S5 Om={Om5}: KL at t=0, 1, 10, 1e3, 2e4: {kl[0]:.3f} {kl[20]:.4f} "
    f"{kl[np.argmin(abs(ts-10))]:.4f} {kl[np.argmin(abs(ts-1e3))]:.2e} {kl[-1]:.2e}")
# First run: diff test tripped only at t > 5000 where |KL| ~ 1e-9 (roundoff, KL < 0); test monotonicity above 1e-8.
above = kl > 1e-8; nab = int(above.sum())
check("S5", (np.diff(kl[:nab + 1]) < 1e-12).all() and above[:nab].all() and abs(kl[-1]) < 1e-6, "KL to NESS decreases monotonically through well-to-well relaxation")

log("ALL CHECKS PASSED (%.1f s)" % (time.time() - t0))
