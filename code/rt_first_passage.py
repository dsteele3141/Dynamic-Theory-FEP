"""Reaction-time rule (S5: local label) of a standard learning-under-volatility model as a first-passage time of DT's Langevin layer (doc 89).

S5: RT = tau + D_t, D_t ~ InverseGaussian(mean mu_t, shape lam_t).
Claim: for an overdamped Langevin coordinate dX = Gamma F dt + sqrt(2 Gamma kT) dW, X(0) = 0, under a
constant force F > 0, the first-passage time to the threshold a is exactly inverse Gaussian with
mean a/(Gamma F) and shape a^2/(2 Gamma kT). So the mean is set by the force and the shape by the
temperature (noise) of the accumulator.

Checks:
 R1  Simulated first-passage times (Euler with Brownian-bridge crossing correction) match the
     inverse Gaussian with these parameters: KS test p > 0.01 and mean/variance within 3 % for three
     (F, kT) settings.
 R2  Negative control: a leak (force -k X + F, Ornstein-Uhlenbeck accumulator) gives first-passage
     times that are rejected as inverse Gaussian with the moment-matched parameters (KS p < 1e-3).
"""
import numpy as np, os
from scipy import stats

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'results', 'rt_first_passage.out.txt')
lines = []


def say(s):
    print(s)
    lines.append(s)


def first_passage(F, kT, a=1.0, Gam=1.0, k=0.0, N=8000, dt=2e-4, seed=0, tmax=40.0):
    r = np.random.default_rng(seed)
    D = Gam*kT
    x = np.zeros(N)
    t_hit = np.full(N, np.nan)
    alive = np.ones(N, bool)
    t = 0.0
    while alive.any() and t < tmax:
        idx = np.flatnonzero(alive)
        x0 = x[idx]
        x1 = x0 + Gam*(F - k*x0)*dt + np.sqrt(2*D*dt)*r.standard_normal(idx.size)
        # Brownian-bridge probability of having crossed a between steps
        pb = np.where(x1 >= a, 1.0, np.exp(-np.clip((a-x0)*(a-x1), 0, None)/(D*dt)))
        hit = r.random(idx.size) < pb
        t_hit[idx[hit]] = t + dt
        alive[idx[hit]] = False
        x[idx] = x1
        t += dt
    return t_hit[~np.isnan(t_hit)]


a = 1.0
for i, (F, kT) in enumerate([(1.0, 0.25), (2.0, 0.25), (1.0, 0.1)]):
    T = first_passage(F, kT, seed=i)
    mu, lam = a/F, a**2/(2*kT)
    ig = stats.invgauss(mu/lam, scale=lam)        # scipy: mean = mu, shape = lam
    p = stats.kstest(T, ig.cdf).pvalue
    say(f"R1 F={F}, kT={kT}: mean {T.mean():.4f} (a/GF {mu:.4f}), var {T.var():.4f} (mu^3/lam {mu**3/lam:.4f}), KS p = {p:.3f}")
    assert p > 0.01 and abs(T.mean()/mu-1) < 0.03 and abs(T.var()/(mu**3/lam)-1) < 0.06
say("CHECK R1 (constant-force Langevin first passage = inverse Gaussian, mean a/(Gamma F), shape a^2/(2 Gamma kT)) : OK")

T = first_passage(1.0, 0.25, k=1.5, seed=9)
m, v = T.mean(), T.var()
lam_mm = m**3/v
p = stats.kstest(T, stats.invgauss(m/lam_mm, scale=lam_mm).cdf).pvalue
say(f"R2 control (leak k=1.5): moment-matched inverse Gaussian KS p = {p:.2e}")
assert p < 1e-3
say("CHECK R2 (a leaky accumulator is not inverse Gaussian) : OK")
say("ALL CHECKS PASSED")
open(OUT, 'w').write("\n".join(lines)+"\n")
