"""The FEP's KL[q_mu || p(eta|b)] as the internal states' own dissipation (doc 58; closes doc 57 s5).

Run:  /usr/bin/python3 internal_dissipation_kl.py > ../results/internal_dissipation_kl.out.txt

The gap (doc 57 s5): in the FEP, q_mu(eta) is a density over EXTERNAL states, encoded by internal
states mu through the synchronisation map eta_hat(mu). Its thermodynamic content must come from the
internal states themselves. Scalar eta (external), b (blanket/sensory), mu (internal).
Internal states have a physical energy E_mu = 1/2 k (mu - g b)^2 and thermal noise at temperature T:
    d mu = -gamma k (mu - g b) dt + sqrt(2 gamma kT) dW         (they see only mu and b: blanket)
FEP quantities (Laplace form, q variance = posterior variance s_post):
    posterior p(eta|b) = N(beta b, s_post);   internal conditional mode E[mu|b] = alpha b;
    sync map eta_hat(mu) = (beta/alpha) mu  [eta_hat(E[mu|b]) = E[eta|b]];
    KL_FEP(mu, b) = KL[N(eta_hat(mu), s_post) || N(beta b, s_post)].
Precision-matching number:  kappa = k s_post alpha^2 / (beta^2 kT)
    = posterior variance / (thermal variance of mu mapped through eta_hat).

PART R1: relaxation at a fixed blanket, Boltzmann steady state (Q = 0, and doc 57 case (ii)).
  Joint energy E = 1/2(a_eta eta^2 - 2 c eta b + a_b b^2) + 1/2 k (mu - g b)^2.
  R1a  Push-forward: eta_hat maps the internal states' conditional equilibrium N(g b, kT/k) onto
       the posterior p(eta|b) EXACTLY (whole density) iff kappa = 1 (k g^2 = c^2 / a_eta, the
       'mirror' condition); kappa = 0.5, 2 fail (negative controls).
  R1b  At kappa = 1, for any Gaussian ensemble of internal states p_mu = N(m0, v0):
       KL[eta_hat_* p_mu || p(eta|b)] = KL[p_mu || p_eq(mu|b)] = total entropy produced as the
       internal states relax at fixed b, computed independently by integrating the Fokker-Planck
       entropy-production rate. Two temperatures.
  R1c  The FEP's own Laplace density q_mu0 = N(eta_hat(mu0), s_post) is the push-forward of a
       thermally broadened internal state N(mu0, kT/k); the entropy it produces on relaxation is
       kappa * KL_FEP(mu0, b): equality iff kappa = 1 (kappa = 0.5, 2: negative controls).
  R1d  Same results with Boltzmann-preserving circulation in the (eta, b) block (Q != 0, entropy
       production > 0): density blanket holds, posterior and sync map unchanged.
PART R2: steady tracking of a driven blanket (Q != 0, non-reciprocal; Still et al. setting).
  eta: OU; b relaxes to eta (driven by the world, not by mu); mu as above.
  R2a  Exact decomposition of the internal heat rate (Sekimoto):
         qdot = (kT/tau)(2 kappa <KL_FEP> - 1) + (k/tau)(alpha - g)^2 Var(b),   tau = 1/(gamma k),
       hence qdot >= (2 kappa kT/tau) (<KL_FEP> - <KL_FEP>_eq), <KL_FEP>_eq = 1/(2 kappa)
       (the thermal floor), and <KL_FEP> >= floor.
  R2b  Monte Carlo (Stratonovich heat) matches the analytic qdot and <KL_FEP>.
  R2c  Information bound on the same heat (Still et al. / Horowitz-Esposito): qdot >= kT * l,
       l = nostalgia rate = -d/dtau I(mu_t; b_{t+tau}) at 0+. Both lower bounds reported.
  R2d  Negative control: the reciprocal equilibrium model (R1) has qdot = 0, <KL_FEP> = floor.
  R2e  Sweep, 2000 random parameter sets (log-normal): both bounds hold everywhere, and the FEP
       bound is the tighter in every case (numerical finding, not proved; printed medians).
"""
import numpy as np
from scipy.linalg import solve_continuous_lyapunov
from scipy.integrate import quad
import os

rng = np.random.default_rng(20261108)
OUT = []


def log(s):
    print(s)
    OUT.append(s)


def kl1(m1, v1, m2, v2):  # KL(N(m1,v1) || N(m2,v2))
    return 0.5 * (v1 / v2 + (m1 - m2) ** 2 / v2 - 1 + np.log(v2 / v1))


# ============================ PART R1 ============================
a_eta, a_b, c, g, gamma = 2.0, 3.0, 1.2, 0.7, 1.5
beta, s_post_over_kT = c / a_eta, 1.0 / a_eta          # p(eta|b) = N(beta b, kT/a_eta)
k_mirror = c ** 2 / (g ** 2 * a_eta)                     # kappa = 1


def kappa_R1(k):
    return k * g ** 2 * a_eta / c ** 2


def joint_H(k):
    return np.array([[a_eta, -c, 0], [-c, a_b + k * g ** 2, -k * g], [0, -k * g, k]])


# R1a
r1a = {}
for k in (k_mirror, 0.5 * k_mirror, 2 * k_mirror):
    kT = 1.0
    errs = []
    for _ in range(50):
        b = rng.normal() * 2
        # push-forward of N(g b, kT/k) through eta_hat(mu) = (beta/g) mu   (alpha = g at Q = 0)
        pm, pv = (beta / g) * g * b, (beta / g) ** 2 * kT / k
        errs.append(abs(pm - beta * b) + abs(pv - kT * s_post_over_kT))
    r1a[round(kappa_R1(k), 6)] = max(errs)
assert r1a[1.0] < 1e-12 and r1a[0.5] > 1e-2 and r1a[2.0] > 1e-2
log("CHECK R1a push-forward of internal equilibrium = posterior p(eta|b): kappa=1 err %.1e; "
    "kappa=0.5 err %.3f, kappa=2 err %.3f (fail, negative controls): OK" % (r1a[1.0], r1a[0.5], r1a[2.0]))


def ep_relax(m0, v0, mstar, k, kT):
    """Total entropy produced (units k_B) as N(m0, v0) relaxes under d mu = -gamma k (mu - mstar) dt
    + sqrt(2 gamma kT) dW, by integrating the Fokker-Planck EP rate
    sigma = (gamma/kT) [k^2 (m - mstar)^2 + (kT/v - k)^2 v]."""
    tau = 1.0 / (gamma * k)
    veq = kT / k
    m = lambda t: mstar + (m0 - mstar) * np.exp(-t / tau)
    v = lambda t: veq + (v0 - veq) * np.exp(-2 * t / tau)
    rate = lambda t: (gamma / kT) * (k ** 2 * (m(t) - mstar) ** 2 + (kT / v(t) - k) ** 2 * v(t))
    return quad(rate, 0, 60 * tau, limit=400, epsabs=1e-13, epsrel=1e-11)[0]


# R1b
worst = 0.0
for kT in (1.0, 3.1):
    k = k_mirror
    s_post = kT * s_post_over_kT
    for _ in range(40):
        b = rng.normal() * 2
        m0, v0 = g * b + rng.normal() * 2, kT / k * np.exp(rng.normal())
        kl_eta = kl1((beta / g) * m0, (beta / g) ** 2 * v0, beta * b, s_post)   # eta space
        kl_mu = kl1(m0, v0, g * b, kT / k)                                      # internal space
        ep = ep_relax(m0, v0, g * b, k, kT)
        worst = max(worst, abs(kl_eta - kl_mu), abs(kl_eta - ep))
assert worst < 1e-8
log("CHECK R1b kappa=1: KL[eta_hat_* p_mu || p(eta|b)] = KL[p_mu || p_eq(mu|b)] = entropy produced on "
    "relaxation (Fokker-Planck integral), 80 ensembles at kT = 1, 3.1, max err %.1e: OK" % worst)

# R1c
r1c = {}
kT = 1.0
s_post = kT * s_post_over_kT
for k in (k_mirror, 0.5 * k_mirror, 2 * k_mirror):
    kap = kappa_R1(k)
    ratios = []
    for _ in range(30):
        b, mu0 = rng.normal() * 2, rng.normal() * 2
        klf = kl1((beta / g) * mu0, s_post, beta * b, s_post)       # FEP Laplace q_mu0
        ep = ep_relax(mu0, kT / k, g * b, k, kT)                   # thermally broadened state
        ratios.append(ep / klf)
    r1c[round(kap, 6)] = (np.mean(ratios), np.ptp(ratios))
    assert abs(np.mean(ratios) - kap) < 1e-7 and np.ptp(ratios) < 1e-7
assert abs(r1c[1.0][0] - 1) < 1e-7 and abs(r1c[0.5][0] - 1) > 0.1 and abs(r1c[2.0][0] - 1) > 0.1
log("CHECK R1c entropy produced by thermally broadened internal state / KL_FEP(mu0, b) = kappa: "
    "kappa=1 -> %.8f; kappa=0.5 -> %.6f; kappa=2 -> %.6f (equality only at kappa = 1): OK"
    % (r1c[1.0][0], r1c[0.5][0], r1c[2.0][0]))

# R1d: Boltzmann-preserving circulation in the (eta, b) block
kT = 1.0
H = joint_H(k_mirror)
Gam = np.diag([1.0, 0.8, gamma])
Q0 = np.zeros((3, 3)); Q0[0, 1], Q0[1, 0] = 0.9, -0.9
A = (Gam - Q0) @ H / 1.0
Sig = solve_continuous_lyapunov(A, 2 * kT * Gam)
Lam = np.linalg.inv(Sig)
Qh = kT * Gam - A @ Sig
sig_ep = np.trace(Qh.T @ np.linalg.inv(kT * Gam) @ Qh @ Lam)
post_mean = Sig[0, 1] / Sig[1, 1]   # E[eta|b] slope
post_var = Sig[0, 0] - Sig[0, 1] ** 2 / Sig[1, 1]
alpha_d = Sig[2, 1] / Sig[1, 1]
assert abs(Lam[0, 2]) < 1e-12 and sig_ep > 1e-2
assert abs(post_mean - beta) < 1e-12 and abs(post_var - kT * s_post_over_kT) < 1e-12 and abs(alpha_d - g) < 1e-12
log("CHECK R1d Boltzmann-preserving circulation: sigma = %.3f > 0, Lambda_eta,mu = %.1e (density blanket "
    "holds), posterior slope/variance and alpha unchanged (err %.1e): R1a-c carry over: OK"
    % (sig_ep, abs(Lam[0, 2]), max(abs(post_mean - beta), abs(post_var - kT * s_post_over_kT), abs(alpha_d - g))))

# ============================ PART R2 ============================
theta, v_eta, lam, v_n = 0.5, 1.0, 4.0, 0.3
kT, k, g2 = 1.0, 2.0, 1.0
tau = 1.0 / (gamma * k)
A2 = np.array([[theta, 0, 0], [-lam, lam, 0], [0, -gamma * k * g2, gamma * k]])
D2 = 2 * np.diag([theta * v_eta, lam * v_n, gamma * kT])
Sig2 = solve_continuous_lyapunov(A2, D2)
Vb = Sig2[1, 1]
beta2 = Sig2[0, 1] / Vb
s_post2 = Sig2[0, 0] - Sig2[0, 1] ** 2 / Vb
alpha2 = Sig2[2, 1] / Vb
var_mu_b = Sig2[2, 2] - Sig2[2, 1] ** 2 / Vb
kappa2 = k * s_post2 * alpha2 ** 2 / (beta2 ** 2 * kT)
KL_mean = (beta2 / alpha2) ** 2 * var_mu_b / (2 * s_post2)
floor = 1 / (2 * kappa2)
qdot = gamma * k ** 2 * (var_mu_b + (alpha2 - g2) ** 2 * Vb) - gamma * k * kT   # gamma k^2 <(mu-gb)^2> - gamma k kT
decomp = (kT / tau) * (2 * kappa2 * KL_mean - 1) + (k / tau) * (alpha2 - g2) ** 2 * Vb
lag = (k / tau) * (alpha2 - g2) ** 2 * Vb
fep_bound = (2 * kappa2 * kT / tau) * (KL_mean - floor)
Qh2 = 0.5 * D2 - A2 @ Sig2
assert abs(qdot - decomp) < 1e-12 and KL_mean > floor and qdot >= fep_bound - 1e-12 and lag > 0
assert np.abs(Qh2 + Qh2.T).max() < 1e-12 and np.abs(Qh2).max() > 1e-2
log("CHECK R2a driven blanket (|Q| = %.2f): qdot = %.4f = (kT/tau)(2 kappa <KL> - 1) + lag (err %.1e); "
    "kappa = %.3f, <KL_FEP> = %.4f > floor %.4f; FEP bound %.4f + lag %.4f = qdot: OK"
    % (np.abs(Qh2).max(), qdot, abs(qdot - decomp), kappa2, KL_mean, floor, fep_bound, lag))

# R2b Monte Carlo
N, dt, nsteps, burn = 4000, 2e-3, 30000, 2000
x = rng.multivariate_normal(np.zeros(3), Sig2, size=N)
heat, kls, cnt = 0.0, 0.0, 0
sq = np.sqrt(np.diag(D2) * dt)
for it in range(nsteps):
    dW = rng.normal(size=(N, 3)) * sq
    xn = x - (x @ A2.T) * dt + dW
    if it >= burn:
        mid = 0.5 * (x + xn)
        force = k * (mid[:, 2] - g2 * mid[:, 1])          # dE/dmu at midpoint (Stratonovich)
        heat += -np.sum(force * (xn[:, 2] - x[:, 2]))      # heat released to the bath = -(dE/dmu o dmu)
        if it % 50 == 0:
            kls += np.mean((beta2 / alpha2) ** 2 * (x[:, 2] - alpha2 * x[:, 1]) ** 2 / (2 * s_post2)); cnt += 1
    x = xn
qdot_mc = heat / (N * (nsteps - burn) * dt)
kl_mc = kls / cnt
assert abs(qdot_mc - qdot) / qdot < 0.05 and abs(kl_mc - KL_mean) / KL_mean < 0.03, (qdot_mc, kl_mc)
log("CHECK R2b Monte Carlo (%d trajectories): qdot %.4f vs analytic %.4f; <KL_FEP> %.4f vs %.4f: OK"
    % (N, qdot_mc, qdot, kl_mc, KL_mean))

# R2c information bound (nostalgia rate)
rho2 = Sig2[2, 1] ** 2 / (Sig2[2, 2] * Vb)
dcov = -(Sig2 @ A2.T)[2, 1]             # d/dtau Cov(mu_t, b_{t+tau}) at 0+
drho2 = 2 * Sig2[2, 1] * dcov / (Sig2[2, 2] * Vb)
nost = -0.5 * drho2 / (1 - rho2)         # -dI/dtau
assert nost > 0 and qdot >= kT * nost - 1e-12
log("CHECK R2c information bound: nostalgia rate l = %.4f, qdot = %.4f >= kT l (Still / Horowitz-Esposito); "
    "FEP bound %.4f; tighter: %s: OK" % (nost, qdot, fep_bound, "FEP" if fep_bound > kT * nost else "information"))

# R2d negative control: reciprocal equilibrium model
H = joint_H(2.0)
Gam = np.diag([1.0, 0.8, gamma])
A = Gam @ H
Sig = solve_continuous_lyapunov(A, 2 * kT * Gam)
Vb0 = Sig[1, 1]; al0 = Sig[2, 1] / Vb0; vmb0 = Sig[2, 2] - Sig[2, 1] ** 2 / Vb0
be0 = Sig[0, 1] / Vb0; sp0 = Sig[0, 0] - Sig[0, 1] ** 2 / Vb0
kap0 = 2.0 * sp0 * al0 ** 2 / (be0 ** 2 * kT)
kl0 = (be0 / al0) ** 2 * vmb0 / (2 * sp0)
q0 = gamma * 2.0 ** 2 * (vmb0 + (al0 - g) ** 2 * Vb0) - gamma * 2.0 * kT
assert abs(q0) < 1e-12 and abs(kl0 - 1 / (2 * kap0)) < 1e-12
log("CHECK R2d reciprocal equilibrium control: qdot = %.1e, <KL_FEP> = floor (err %.1e): OK"
    % (q0, abs(kl0 - 1 / (2 * kap0))))

# R2e sweep
fr, fq, iq = [], [], []
for _ in range(2000):
    th, ve, la, vn, gm, kk, gg = np.exp(rng.normal(size=7))
    A = np.array([[th, 0, 0], [-la, la, 0], [0, -gm * kk * gg, gm * kk]]); D = 2 * np.diag([th * ve, la * vn, gm * kT])
    S = solve_continuous_lyapunov(A, D); V = S[1, 1]; vmb = S[2, 2] - S[2, 1] ** 2 / V; al = S[2, 1] / V
    q = gm * kk ** 2 * (vmb + (al - gg) ** 2 * V) - gm * kk * kT
    fb = gm * kk * (kk * vmb - kT)                      # = (2 kappa kT / tau)(<KL> - floor)
    r2 = S[2, 1] ** 2 / (S[2, 2] * V); dc = -(S @ A.T)[2, 1]
    nos = -0.5 * (2 * S[2, 1] * dc / (S[2, 2] * V)) / (1 - r2)
    assert q >= fb - 1e-9 and q >= kT * nos - 1e-9 and fb >= -1e-12
    fr.append(fb >= kT * nos); fq.append(fb / q); iq.append(kT * nos / q)
assert all(fr)
log("CHECK R2e sweep 2000 sets: qdot >= FEP bound and >= kT l everywhere; FEP bound tighter in %.0f%%; "
    "median fraction of qdot captured: FEP %.2f, information %.2f: OK" % (100 * np.mean(fr), np.median(fq), np.median(iq)))

log("ALL CHECKS PASSED")
res = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "internal_dissipation_kl.out.txt")
with open(res, "w") as fh:
    fh.write("\n".join(OUT) + "\n")
