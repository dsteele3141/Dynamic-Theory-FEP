"""Thermodynamics of prediction: dissipation >= nostalgia (doc 27; roadmap P6).

Run:  /usr/bin/python3 thermodynamics_of_prediction.py > ../results/thermodynamics_of_prediction.out.txt

Model (units beta = 1). Signal: stationary AR(1), x' = a x + sqrt(1 - a^2) n  (var 1).
System s in energy E(s, x) = (s - x)^2 / (2 sig2), so p_eq(s | x) = N(x, sig2).
Each step: (1) the signal jumps x -> x' with s fixed (work W = E(s, x') - E(s, x));
(2) s relaxes towards x' with retention r:  s' = (1 - r) x' + r s + sqrt((1 - r^2) sig2) xi.
r = 0: full relaxation each step; r > 0: the system keeps memory of past signals.

Derived identity (Still, Sivak, Bell & Crooks 2012 structure):
    <W_diss> = [I(s; x) - I(s; x')] + KL_after - KL_before
with I_mem = I(s; x), I_pred = I(s; x'), KL_after = E KL(p(s|x') || p_eq(s|x')),
KL_before = E KL(p(s|x) || p_eq(s|x)).  With full relaxation KL_before = 0, so
    <W_diss> >= I_mem - I_pred  ("nostalgia"): the Still et al. bound.

TP1  Closed form <W_diss> = C (1 - a) / sig2, C = Cov(s, x) = (1 - r)/(1 - r a), matches a direct
     Monte Carlo average of the jump work.
TP2  The identity holds exactly (analytic, 200 random parameter sets).
TP3  Full relaxation (r = 0): <W_diss> >= nostalgia, with KL_after > 0 the slack.
TP4  Monte Carlo mutual informations match the analytic I_mem, I_pred.
N1   Static signal (a -> 1): dissipation -> 0 and nostalgia -> 0.
E1   (exploratory, printed) a Kalman-form memory s' = (1-K) a s + K y' of a noisy signal: nostalgia
     and predictive fraction I_pred / I_mem as functions of the gain K, vs the steady-state Kalman
     gain K*.
"""
import numpy as np

rng = np.random.default_rng(20261003)
MI = lambda rho2: -0.5 * np.log(1 - rho2)


def analytic(a, r, sig2):
    C = (1 - r) / (1 - r * a)
    Vs = ((1 - r) ** 2 + 2 * r * (1 - r) * a * C + (1 - r**2) * sig2) / (1 - r**2) if r < 1 else np.nan
    W = C * (1 - a) / sig2
    Imem, Ipred = MI(C**2 / Vs), MI((a * C) ** 2 / Vs)

    def ekl(slope, v):
        # E_x KL( N(slope x, v) || N(x, sig2) ),  E x^2 = 1
        return 0.5 * (v / sig2 + (slope - 1) ** 2 / sig2 - 1 - np.log(v / sig2))

    KL_before = ekl(C, Vs - C**2)
    KL_after = ekl(a * C, Vs - (a * C) ** 2)
    return dict(C=C, Vs=Vs, W=W, Imem=Imem, Ipred=Ipred, KLb=KL_before, KLa=KL_after)


def simulate(a, r, sig2, T=400000):
    x = rng.normal(); s = x + np.sqrt(sig2) * rng.normal()
    W = np.empty(T); S = np.empty(T); X = np.empty(T); Xn = np.empty(T)
    na, nr = np.sqrt(1 - a**2), np.sqrt((1 - r**2) * sig2)
    for t in range(T):
        xn = a * x + na * rng.normal()
        W[t] = ((s - xn) ** 2 - (s - x) ** 2) / (2 * sig2)
        S[t], X[t], Xn[t] = s, x, xn
        s = (1 - r) * xn + r * s + nr * rng.normal()
        x = xn
    burn = 1000
    return W[burn:], S[burn:], X[burn:], Xn[burn:]


# TP1, TP4
for a, r, sig2 in [(0.8, 0.0, 0.3), (0.8, 0.5, 0.3), (0.5, 0.7, 0.6)]:
    A = analytic(a, r, sig2)
    W, S, X, Xn = simulate(a, r, sig2)
    se = W.std() / np.sqrt(len(W)) * 10                       # generous (autocorrelated samples)
    assert abs(W.mean() - A["W"]) < max(se, 0.01 * A["W"]), f"TP1 failed: MC {W.mean()} vs {A['W']}"
    Im = MI(np.corrcoef(S, X)[0, 1] ** 2); Ip = MI(np.corrcoef(S, Xn)[0, 1] ** 2)
    assert abs(Im - A["Imem"]) < 0.01 and abs(Ip - A["Ipred"]) < 0.01, "TP4 failed"
    print(f"      a={a}, r={r}, sig2={sig2}: <W_diss> MC {W.mean():.4f} vs exact {A['W']:.4f}; "
          f"I_mem {Im:.4f}/{A['Imem']:.4f}, I_pred {Ip:.4f}/{A['Ipred']:.4f}")
print("CHECK TP1 closed-form dissipation matches Monte Carlo jump work: OK")
print("CHECK TP4 Monte Carlo mutual informations match analytic values: OK")

# TP2
for _ in range(200):
    a, r, sig2 = rng.uniform(0.05, 0.95), rng.uniform(0, 0.9), rng.uniform(0.1, 2.0)
    A = analytic(a, r, sig2)
    rhs = A["Imem"] - A["Ipred"] + A["KLa"] - A["KLb"]
    assert abs(A["W"] - rhs) < 1e-10, f"TP2 failed: {A['W']} vs {rhs}"
print("CHECK TP2 exact identity <W_diss> = (I_mem - I_pred) + KL_after - KL_before (200 random cases): OK")

# TP3
for _ in range(100):
    a, sig2 = rng.uniform(0.05, 0.95), rng.uniform(0.1, 2.0)
    A = analytic(a, 0.0, sig2)
    assert abs(A["KLb"]) < 1e-12, "TP3 setup: not relaxed"
    nost = A["Imem"] - A["Ipred"]
    assert A["W"] >= nost - 1e-12 and A["KLa"] > 0, "TP3 failed: bound violated"
A = analytic(0.8, 0.0, 0.3)
print(f"CHECK TP3 full relaxation: <W_diss> = {A['W']:.4f} >= nostalgia {A['Imem'] - A['Ipred']:.4f} "
      f"(slack KL_after = {A['KLa']:.4f}); bound holds in 100 random cases: OK")

# N1
for a in (0.999, 0.9999):
    A = analytic(a, 0.0, 0.3)
    assert A["W"] < 0.01 and (A["Imem"] - A["Ipred"]) < 0.01, "N1 failed"
print("CHECK N1 near-static signal: dissipation and nostalgia -> 0: OK")

# E1: Kalman-style memory of a noisy signal (exploratory)
a, obs = 0.95, 0.5                                            # signal persistence, observation noise var
q = 1 - a**2                                                  # process noise var (stationary var 1)
P = q
for _ in range(10000):                                        # steady-state Riccati for x' = a x + w, y = x + v
    Pm = a**2 * P + q
    P = Pm * obs / (Pm + obs)
Kstar = Pm / (Pm + obs)
print(f"      E1 Kalman-form memory s' = (1-K) a s + K y', y = x + noise (var {obs}), a = {a}; Kalman K* = {Kstar:.3f}")
print("         K      I_mem    I_pred   nostalgia  I_pred/I_mem")
for K in (0.05, 0.1, 0.2, round(Kstar, 3), 0.5, 0.8):
    T = 300000
    x = rng.normal(); s = 0.0
    S = np.empty(T); X = np.empty(T); Xn = np.empty(T)
    for t in range(T):
        S[t], X[t] = s, x
        xn = a * x + np.sqrt(q) * rng.normal()
        Xn[t] = xn
        s = (1 - K) * a * s + K * (xn + np.sqrt(obs) * rng.normal())   # Kalman form (prediction step a*s)
        x = xn
    S, X, Xn = S[1000:], X[1000:], Xn[1000:]
    Im = MI(np.corrcoef(S, X)[0, 1] ** 2); Ip = MI(np.corrcoef(S, Xn)[0, 1] ** 2)
    print(f"        {K:5.3f}  {Im:7.4f}  {Ip:7.4f}  {Im - Ip:8.4f}   {Ip/Im:7.4f}")
print("ALL CHECKS PASSED")
