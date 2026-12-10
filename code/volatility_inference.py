"""Volatility (HGF-type) inference as a controlled limit of the exact Bayes filter (doc 88).

Model class: the learning rules S2-S4 (local labels) of a standard Kalman model of learning under volatility, in which every
noise variance is proportional to one scale lambda = sigma_w^2 (sensor variance lambda, state
diffusion d*lambda). This is a scale-mixture model. In DT terms (FDT): diffusion 2*Gamma*kT*dt and an
equilibrium sensor variance kT/k_s share one temperature, so d = 2*Gamma*k_s*dt does not depend on T,
and learning lambda is learning the temperature of the bath.

Checks:
 V1  Exactness. With prior x0|lambda ~ N(m0, s0*lambda), lambda ~ IG(a0, b0), the normal-inverse-gamma
     (NIG) filter (Kalman filter on normalised variances s = s_c^2/lambda, plus a <- a + 1/2,
     b <- b + delta^2/(2(1+s))) equals the exact posterior: compared with a grid over lambda with an
     exact Kalman filter at each grid value (log evidence and posterior mean of lambda).
     Negative control: diffusion NOT proportional to lambda (sensor and environment at different
     temperatures): the NIG filter is no longer exact.
 V2  S2 as a limit. With forgetting at rate eta, the steady-state exact scale update is
     lambda_hat <- (1-eta) lambda_hat + eta * delta^2/(1+s). S2 (no 1/(1+s)) is its limit s -> 0:
     its mean is lambda*(1+s_pred) (simulation with a real Kalman filter). Control: exact rule mean = lambda.
 V3  S3 update order. S3 computes the gain with the already-updated sigma_w^2; the exact gain is
     s/(1+s) with s normalised by the old scale. The difference is O(eta) (log-log slope ~ 1).
 V4  Gaussian law on m. The marginal posterior of x is Student-t with nu = 2a = 1/eta (steady state);
     excess kurtosis 6/(nu-4); KL(t || moment-matched Gaussian) = O(eta^2) (slope ~ 2), so the linear
     restriction (Eq. 16) on m holds with a correction O(eta^2) in F_v. Control: at eta = 0.2 the KL is
     not small.
"""
import numpy as np, os
from scipy.special import gammaln
from scipy import integrate, stats

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'volatility_inference.out.txt')
lines = []


def say(s):
    print(s)
    lines.append(s)


def lognorm(x, v):
    return -0.5*np.log(2*np.pi*v) - 0.5*x*x/v


def simulate(T, lam, d, rng, q_abs=None):
    x = 0.0
    ys = []
    for _ in range(T):
        x += np.sqrt(q_abs if q_abs is not None else d*lam)*rng.standard_normal()
        ys.append(x + np.sqrt(lam)*rng.standard_normal())
    return np.array(ys)


def nig_filter(ys, d, m0, s0, a0, b0):
    m, s, a, b, le = m0, s0, a0, b0, 0.0
    for y in ys:
        s += d
        delta = y - m
        nu = 2*a
        v = (b/a)*(1+s)
        le += gammaln((nu+1)/2) - gammaln(nu/2) - 0.5*np.log(nu*np.pi*v) - (nu+1)/2*np.log1p(delta**2/(nu*v))
        K = s/(1+s)
        m += K*delta
        b += 0.5*delta**2/(1+s)
        a += 0.5
        s *= (1-K)
    return le, b/(a-1)


def grid_exact(ys, d, m0, s0, a0, b0, q_abs=None):
    lg = np.linspace(np.log(1e-3), np.log(1e3), 4001)
    lam = np.exp(lg)
    # IG(a0, b0) prior density in log-lambda coordinates
    lp = a0*np.log(b0) - gammaln(a0) - a0*lg - b0/lam
    m = np.full_like(lam, m0)
    P = s0*lam
    for y in ys:
        P = P + (q_abs if q_abs is not None else d*lam)
        S = P + lam
        lp = lp + lognorm(y-m, S)
        K = P/S
        m = m + K*(y-m)
        P = (1-K)*P
    mx = lp.max()
    w = np.exp(lp-mx)
    dl = lg[1]-lg[0]
    Z = np.trapezoid(w, dx=dl)
    return mx + np.log(Z), np.trapezoid(w*lam, dx=dl)/Z


rng = np.random.default_rng(7)
# ---------------- V1
d, m0, s0, a0, b0 = 0.3, 0.0, 1.0, 2.0, 1.0
errs = []
for k in range(5):
    ys = simulate(60, np.exp(rng.normal(0, 0.7)), d, rng)
    le_n, lm_n = nig_filter(ys, d, m0, s0, a0, b0)
    le_g, lm_g = grid_exact(ys, d, m0, s0, a0, b0)
    errs.append((abs(le_n-le_g), abs(lm_n/lm_g-1)))
e = np.max(errs, axis=0)
say(f"V1 NIG vs exact grid: max |dlogZ| = {e[0]:.2e}, max rel err E[lambda] = {e[1]:.2e}")
assert e[0] < 1e-4 and e[1] < 1e-4
cerr = []
for k in range(5):
    lam = np.exp(rng.normal(0, 0.7))
    q = 0.3   # absolute diffusion, not d*lambda (environment and sensor at different temperatures)
    ys = simulate(60, lam, None, rng, q_abs=q)
    le_n, lm_n = nig_filter(ys, d, m0, s0, a0, b0)
    le_g, lm_g = grid_exact(ys, d, m0, s0, a0, b0, q_abs=q)
    cerr.append(abs(lm_n/lm_g-1))
say(f"V1 control (diffusion not prop. to lambda): max rel err E[lambda] = {max(cerr):.3f}")
assert max(cerr) > 0.02
say("CHECK V1 (scale mixture -> exact NIG filter; control fails) : OK")

# ---------------- V2
eta = 0.02
a = 1/(2*eta)
b = a*1.3
s = 0.4
dl = 0.9
new = ((1-eta)*b + 0.5*dl**2/(1+s))/((1-eta)*a + 0.5)
ew = (1-eta)*(b/a) + eta*dl**2/(1+s)
say(f"V2 algebra: forgetting-NIG point update {new:.12f} vs EWMA rule {ew:.12f}")
assert abs(new-ew) < 1e-12


def run_rules(d, eta, T, lam=1.0, seed=0):
    r = np.random.default_rng(seed)
    x = 0.0; m = 0.0; s = 1.0; Lx = lam; LS2 = lam
    ex = []; s2 = []; sp = []
    for t in range(T):
        x += np.sqrt(d*lam)*r.standard_normal()
        y = x + np.sqrt(lam)*r.standard_normal()
        s += d
        delta = y - m
        Lx = (1-eta)*Lx + eta*delta**2/(1+s)      # exact (steady-state NIG with forgetting)
        LS2 = (1-eta)*LS2 + eta*delta**2          # S2
        K = s/(1+s)
        m += K*delta
        if t > 2000:
            ex.append(Lx); s2.append(LS2); sp.append(s)
        s *= (1-K)
    return np.mean(ex), np.mean(s2), np.mean(sp)


for dd in [0.02, 0.1, 0.3, 1.0]:
    ex, s2, spred = run_rules(dd, 0.01, 60000, seed=int(dd*100))
    say(f"V2 d={dd}: steady s_pred={spred:.3f}; exact mean/lambda={ex:.3f}; S2 mean/lambda={s2:.3f}; 1+s_pred={1+spred:.3f}")
    assert abs(ex-1) < 0.04 and abs(s2/(1+spred)-1) < 0.04
    if dd >= 0.3:
        assert s2 - 1 > 0.2      # control: S2 is not the exact rule away from the limit
say("CHECK V2 (S2 = exact rule in the limit s -> 0; correction factor 1+s_pred) : OK")


# ---------------- V3
def gain_gap(eta, T=4000, seed=3, d=0.3):
    r = np.random.default_rng(seed)
    x = 0.; m = 0.; s_c2 = 1.; L = 1.; g = []
    for t in range(T):
        x += np.sqrt(d)*r.standard_normal()
        y = x + r.standard_normal()
        s_c2 += d*L
        delta = y - m
        sn = s_c2/L
        K_ex = sn/(1+sn)                  # exact: normalised by the old scale
        L = (1-eta)*L + eta*delta**2      # S2 first
        K_s3 = s_c2/(s_c2+L)              # S3 with the updated scale
        g.append(abs(K_s3-K_ex))
        m += K_s3*delta
        s_c2 *= (1-K_s3)
    return np.mean(g[500:])


etas = np.array([0.0025, 0.005, 0.01, 0.02])
gg = np.array([gain_gap(e) for e in etas])
sl = np.polyfit(np.log(etas), np.log(gg), 1)[0]
say(f"V3 mean |K_S3 - K_exact| = {np.array2string(gg, precision=5)} ; log-log slope in eta = {sl:.3f}")
assert abs(sl-1) < 0.1 and gain_gap(0.0) < 1e-12
say("CHECK V3 (S3 gain with the updated scale is an O(eta) correction) : OK")


# ---------------- V4
def t_vs_gauss(eta):
    nu = 1/eta
    sc = np.sqrt((nu-2)/nu)  # unit-variance Student t
    t = stats.t(df=nu, scale=sc)
    g = stats.norm()
    kl = integrate.quad(lambda z: t.pdf(z)*(t.logpdf(z)-g.logpdf(z)), -np.inf, np.inf, limit=200)[0]
    k4 = integrate.quad(lambda z: z**4*t.pdf(z), -np.inf, np.inf, limit=200)[0] - 3
    return kl, k4, 6/(nu-4)


ek = [0.005, 0.01, 0.02, 0.04]
res = [t_vs_gauss(e) for e in ek]
for e, (kl, k4, k4th) in zip(ek, res):
    say(f"V4 eta={e}: nu={1/e:.0f}, excess kurtosis {k4:.5f} (6/(nu-4) = {k4th:.5f}), KL(t||Gauss) = {kl:.3e}")
    assert abs(k4/k4th-1) < 1e-3
sl4 = np.polyfit(np.log(ek), np.log([r[0] for r in res]), 1)[0]
say(f"V4 log-log slope of KL in eta = {sl4:.3f}")
assert abs(sl4-2) < 0.1
klc = t_vs_gauss(0.2)[0]
say(f"V4 control eta=0.2: KL = {klc:.3e} (vs {res[0][0]:.1e} at eta=0.005)")
assert klc > 100*res[0][0]
say("CHECK V4 (Gaussian law on m holds with KL correction O(eta^2)) : OK")
say("ALL CHECKS PASSED")
open(OUT, 'w').write("\n".join(lines)+"\n")
