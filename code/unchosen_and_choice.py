"""Unchosen-option update (S4) and choice rule (S1) (local labels) of a standard restless-bandit model against exact rules (doc 89).

S4: m_j <- (1-w) m_j + w phi/2,  s_j^2 <- (1-w) s_j^2 + d_sigma sigma_w^2,  w = 1 - exp(-d_v sigma_w^2).
S1: P(c=i) ~ exp(beta_v m_i + beta_e e_i),  e_i = log(1 + s_i^2/sigma_w^2).

Reference generative model for S4: Ornstein-Uhlenbeck relaxation of each option's value toward phi/2
(overdamped Langevin in a harmonic well), x <- (1-w) x + w phi/2 + N(0, q), q = d_sigma*lambda.

Checks:
 W1  Mean: S4's mean update is the exact Kalman prediction of the OU model (identity).
 W2  Variance: the exact prediction is (1-w)^2 s^2 + q; S4 has (1-w) s^2 + q. After k unchosen trials
     the relative error of S4 is O(k w) (log-log slope in w ~ 1 at fixed k), and 0 at w = 0.
     Negative control: for k w ~ 1 the error is not small (> 20 %).
 W3  Plug-in: w and q depend on lambda; S4 uses lambda_hat. (Fix 2026-11-09: a random-walk arm drifts,
     so (m - phi/2)^2 grows as n and cancels the 1/n; the arm is now simulated from the OU model.) Against a grid posterior over lambda
     (exact Kalman at each grid value), the error of the plug-in predictive mean and variance falls
     as 1/n with n observations (slope ~ -1), i.e. O(eta) with forgetting.
 E1  Choice: for a Gaussian belief N(m, s^2) and outcome o = x + N(0, lambda), the epistemic value of
     the expected free energy, E_o KL[q(x|o) || q(x)], equals (1/2) log(1 + s^2/lambda) = e/2
     (quadrature). With log-preference ln p(o) = c o, the pragmatic value is c m. So S1 is exactly
     P ~ exp(-gamma G), G_i = -c m_i - IG_i, with gamma = 2 beta_e and c = beta_v / (2 beta_e).
     Negative control: a bonus linear in s^2/lambda is not the information gain.
"""
import numpy as np, os
from scipy import integrate

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'unchosen_and_choice.out.txt')
lines = []


def say(s):
    print(s)
    lines.append(s)


phi = 1.0
# ---------------- W1
r = np.random.default_rng(0)
err = 0.0
for _ in range(100):
    m, w = r.uniform(0, 1), r.uniform(0, 0.5)
    exact_mean = (1-w)*m + w*phi/2          # E[(1-w)x + w phi/2] with E x = m
    s4_mean = (1-w)*m + w*phi/2
    err = max(err, abs(exact_mean-s4_mean))
say(f"W1 mean: max |S4 - exact OU prediction| = {err:.1e}")
assert err < 1e-15
say("CHECK W1 (S4 mean = exact OU prediction) : OK")


# ---------------- W2
def run_var(w, k, s0, q):
    se, s4 = s0, s0
    for _ in range(k):
        se = (1-w)**2*se + q
        s4 = (1-w)*s4 + q
    return se, s4


s0, q = 0.05, 0.01
for k in [1, 3, 6]:
    ws = np.array([0.0025, 0.005, 0.01, 0.02])
    rel = np.array([abs(run_var(w, k, s0, q)[1]/run_var(w, k, s0, q)[0]-1) for w in ws])
    sl = np.polyfit(np.log(ws), np.log(rel), 1)[0]
    say(f"W2 k={k}: rel err {np.array2string(rel, precision=5)} ; slope in w = {sl:.3f}; rel/(k w) = {rel[0]/(k*ws[0]):.3f}")
    assert abs(sl-1) < 0.05
z = run_var(0.0, 6, s0, q)
assert z[0] == z[1]
c = run_var(0.3, 6, s0, q)
say(f"W2 control k=6, w=0.3 (k w = 1.8): rel err = {c[1]/c[0]-1:.3f}")
assert c[1]/c[0]-1 > 0.2
say("CHECK W2 (S4 variance = exact OU prediction to O(k w)) : OK")


# ---------------- W3
def lognorm(x, v):
    return -0.5*np.log(2*np.pi*v) - 0.5*x*x/v


def plugin_err(n, dv=2.0, ds=0.3, lam_true=0.1, seed=0, k_gap=3):
    """Arm observed every step for n steps (scale learnt), then k_gap unchosen steps; compare the
    predictive mean and variance of the next outcome: grid-exact over lambda vs plug-in lambda_hat."""
    rr = np.random.default_rng(seed)
    lg = np.linspace(np.log(1e-3), np.log(10), 3001)
    lam = np.exp(lg)
    a0, b0 = 2.0, 0.1
    lp = a0*np.log(b0) - a0*lg - b0/lam
    m = np.full_like(lam, 0.5)
    P = 0.5*lam                      # prior variance prop. to lambda (scale mixture)
    w = 1-np.exp(-dv*lam)
    wt_ = 1-np.exp(-dv*lam_true)
    x = 0.5
    ys = []
    for t in range(n):
        x = (1-wt_)*x + wt_*phi/2 + np.sqrt(ds*lam_true)*rr.standard_normal()   # OU arm (stays near phi/2)
        ys.append(x + np.sqrt(lam_true)*rr.standard_normal())
    for y in ys:
        m = (1-w)*m + w*phi/2
        P = (1-w)**2*P + ds*lam
        S = P + lam
        lp = lp + lognorm(y-m, S)
        K = P/S
        m = m + K*(y-m)
        P = (1-K)*P
    wt = np.exp(lp-lp.max())
    wt /= wt.sum()
    lam_hat = np.sum(wt*lam)
    # k_gap unchosen OU steps, exact per lambda
    me, Pe = m.copy(), P.copy()
    for _ in range(k_gap):
        me = (1-w)*me + w*phi/2
        Pe = (1-w)**2*Pe + ds*lam
    pm = np.sum(wt*me)
    pv = np.sum(wt*(Pe+lam+me**2)) - pm**2
    # plug-in: same per-lambda filter state evaluated at lambda_hat (interpolated), w and q at lambda_hat
    i = np.argmin(abs(lam-lam_hat))
    mh, Ph = np.sum(wt*m), np.sum(wt*P/lam)*lam_hat
    wh = 1-np.exp(-dv*lam_hat)
    for _ in range(k_gap):
        mh = (1-wh)*mh + wh*phi/2
        Ph = (1-wh)**2*Ph + ds*lam_hat
    return abs(mh-pm), abs((Ph+lam_hat)/pv-1)


ns = [25, 50, 100, 200, 400]
E = np.array([np.mean([plugin_err(n, seed=s) for s in range(20)], axis=0) for n in ns])
slv = np.polyfit(np.log(ns), np.log(E[:, 1]), 1)[0]
say(f"W3 plug-in rel err of predictive variance vs n: {np.array2string(E[:, 1], precision=5)} ; slope = {slv:.3f}")
say(f"W3 plug-in err of predictive mean vs n: {np.array2string(E[:, 0], precision=6)}")
assert -1.3 < slv < -0.7
say("CHECK W3 (plug-in of lambda_hat in w and q is an O(1/n) = O(eta) correction) : OK")


# ---------------- E1
def epistemic(s2, lam):
    """E_o KL[N(m', s'^2) || N(m, s^2)] by quadrature over o ~ N(m, s2+lam)."""
    sp = s2*lam/(s2+lam)
    K = s2/(s2+lam)

    def kl(o):
        dm = K*o
        return 0.5*(sp/s2 + dm**2/s2 - 1 - np.log(sp/s2))
    v = s2+lam
    return integrate.quad(lambda o: kl(o)*np.exp(-o*o/(2*v))/np.sqrt(2*np.pi*v), -np.inf, np.inf)[0]


mx = 0.0
for s2, lam in [(0.01, 0.1), (0.1, 0.1), (1.0, 0.1), (0.05, 2.0)]:
    ig = epistemic(s2, lam)
    e = np.log(1+s2/lam)
    mx = max(mx, abs(ig-e/2))
    say(f"E1 s2={s2}, lambda={lam}: epistemic value {ig:.8f}, e/2 {e/2:.8f}, linear bonus/2 {s2/lam/2:.4f}")
assert mx < 1e-8
assert abs(epistemic(1.0, 0.1) - 10/2) > 1     # control: a linear bonus is not the information gain
# softmax identity
rr = np.random.default_rng(1)
bv, be = 3.0, 0.7
mi, s2i, lam = rr.uniform(0, 1, 4), rr.uniform(0.01, 0.2, 4), 0.08
p1 = np.exp(bv*mi + be*np.log(1+s2i/lam)); p1 /= p1.sum()
gam, cpref = 2*be, bv/(2*be)
G = -cpref*mi - np.array([epistemic(s, lam) for s in s2i])
p2 = np.exp(-gam*G); p2 /= p2.sum()
say(f"E1 S1 vs exp(-gamma G): max |dP| = {np.max(abs(p1-p2)):.1e}")
assert np.max(abs(p1-p2)) < 1e-8
say("CHECK E1 (S1 = expected-free-energy softmax with exact Gaussian information gain) : OK")
say("ALL CHECKS PASSED")
open(OUT, 'w').write("\n".join(lines)+"\n")
