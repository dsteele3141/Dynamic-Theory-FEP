"""Thermodynamic cost of precise decisions (doc 35; roadmap A11.7, links A11.8).

Run:  /usr/bin/python3 decision_cost_tur.py > ../results/decision_cost_tur.out.txt

Thermodynamic uncertainty relation (TUR; Barato & Seifert 2015; first-passage form Garrahan
2017, Gingrich & Horowitz 2017):  CV^2 * Sigma >= 2  (k = 1), precision costs entropy.

Both FEP papers model RT as a shifted inverse Gaussian IG(mu, lambda) = first passage of
drift-diffusion (drift nu, diffusion D, boundary a): mu = a/nu, lambda = a^2/(2D).

E1  Simulated drift-diffusion first-passage times match IG(mu, lambda) (mean, variance).
E2  Entropy produced per decision (Stratonovich, Delta S = (nu/D) Delta x) equals a nu / D on
    EVERY trajectory; with CV^2 = mu/lambda = 2D/(a nu): Sigma * CV^2 = 2 -- drift-diffusion
    SATURATES the TUR.
E3  A discrete biased random walk accumulator (rates k+, k-) has Sigma * CV^2 =
    (k+ + k-) ln(k+/k-) / (k+ - k-) > 2, -> 2 only near equilibrium: discrete accumulators cost
    MORE than the bound far from equilibrium (analytic + simulation).
E4  Minimal cost per decision from the RT parameters: Sigma_min = 2 lambda / mu; cost rate
    2 lambda / mu^2. Precision (lambda up) raises cost; caution (mu up) lowers cost per decision.
E5  Prediction form for Paper B: a group is costlier PER DECISION iff dln(lambda) > dln(mu), and
    costlier PER UNIT TIME iff dln(lambda) > 2 dln(mu). (Depression: gamma_lambda and gamma_mu
    both increased; which dominates needs the fitted values.)
"""
import numpy as np

rng = np.random.default_rng(20261003)

# E1, E2
for nu, D, a in ((1.0, 0.1, 1.0), (0.5, 0.2, 1.5), (2.0, 0.5, 0.8)):
    M, dt = 20000, 2e-4
    x = np.zeros(M); t_hit = np.full(M, np.nan); S = np.zeros(M); active = np.ones(M, bool)
    t = 0.0
    while active.any():
        dx = nu * dt + np.sqrt(2 * D * dt) * rng.normal(size=M)
        x_new = x + dx
        # exact crossing detection for a continuous path: Brownian-bridge probability of having
        # touched a within the step even if both endpoints are below it (removes the
        # discrete-monitoring bias that overestimates first-passage times)
        p_bridge = np.exp(-np.clip((a - x) * (a - x_new), 0, None) / (D * dt))
        bridge = active & (x_new < a) & (rng.random(M) < p_bridge)
        crossed = active & ((x_new >= a) | bridge)
        frac = np.where(crossed & ~bridge, (a - x) / np.where(dx > 0, dx, 1), 0.5)
        S = S + np.where(active, (nu / D) * np.where(crossed, a - x, dx), 0.0)
        t_hit[crossed] = t + frac[crossed] * dt
        x = np.where(active, x_new, x)
        active &= ~crossed
        t += dt
    mu, lam = a / nu, a**2 / (2 * D)
    m_, v_ = t_hit.mean(), t_hit.var()
    se_m = t_hit.std() / np.sqrt(M)
    se_v = np.sqrt((np.mean((t_hit - m_) ** 4) - v_**2) / M)          # SE of the variance (heavy IG tails)
    assert abs(m_ - mu) < 4 * se_m and abs(v_ - mu**3 / lam) < 4 * se_v, f"E1 failed: {m_}+-{se_m}, {v_}+-{se_v}"
    assert np.allclose(S, a * nu / D, rtol=1e-9), "E2 failed: EP per decision not a nu / D"
    cv2 = v_ / m_**2
    prod = S.mean() * cv2
    se_prod = S.mean() * np.sqrt((se_v / m_**2) ** 2 + (2 * v_ * se_m / m_**3) ** 2)
    assert abs(prod - 2) < 4 * se_prod, f"E2 failed: Sigma*CV^2 = {prod} +- {se_prod}"
    print(f"      nu={nu}, D={D}, a={a}: mean FPT {m_:.4f} (IG {mu:.4f}), var {v_:.4f} (IG {mu**3/lam:.4f}); "
          f"Sigma = {S.mean():.3f} on every trajectory; Sigma*CV^2 = {prod:.3f} +- {se_prod:.3f}")
print("CHECK E1 drift-diffusion first-passage times are inverse Gaussian IG(a/nu, a^2/2D): OK")
print("CHECK E2 entropy per decision = a nu / D exactly; Sigma*CV^2 = 2: drift-diffusion saturates the TUR: OK")

# E3: discrete biased random walk, distance N
for kp, km in ((1.2, 1.0), (2.0, 1.0), (5.0, 1.0), (20.0, 1.0)):
    r = kp / km
    analytic = (kp + km) * np.log(r) / (kp - km)
    assert analytic > 2, "E3 failed: analytic product not above 2"
    N, M = 20, 4000
    pos = np.zeros(M, int); T = np.zeros(M); act = np.ones(M, bool)
    while act.any():
        tot = kp + km
        T[act] += rng.exponential(1 / tot, size=act.sum())
        step = np.where(rng.random(act.sum()) < kp / tot, 1, -1)
        pos[act] += step
        act[act] = pos[act] < N
    Sigma = N * np.log(r)                                  # net displacement N, each net step costs ln(r)
    cv2 = T.var() / T.mean()**2
    sim = Sigma * cv2
    assert abs(sim - analytic) / analytic < 0.08, f"E3 failed: sim {sim} vs analytic {analytic}"
    print(f"      k+/k- = {r:5.1f}: Sigma*CV^2 = {sim:.3f} (analytic {analytic:.3f}) >= 2")
near_eq = (1.001 + 1) * np.log(1.001) / 0.001
assert abs(near_eq - 2) < 1e-3, "E3 failed: near-equilibrium limit"
print("CHECK E3 discrete accumulator: Sigma*CV^2 = (k+ + k-) ln(k+/k-)/(k+ - k-) > 2 far from equilibrium, -> 2 near it: OK")

# E4
mu_, lam_ = 0.8, 6.0
cost = lambda mu, lam: 2 * lam / mu
assert cost(mu_, lam_ * 1.2) > cost(mu_, lam_) and cost(mu_ * 1.2, lam_) < cost(mu_, lam_), "E4 failed"
print(f"CHECK E4 minimal cost per decision = 2 lambda/mu (e.g. {cost(mu_, lam_):.1f} k at mu={mu_}, lambda={lam_}); "
      "rises with precision lambda, falls with caution mu: OK")

# E5
def costlier(dlnlam, dlnmu):
    return dlnlam > dlnmu, dlnlam > 2 * dlnmu
for dl, dm in ((0.5, 0.2), (0.3, 0.2), (0.2, 0.3)):
    pd, pt = costlier(dl, dm)
    exact_pd = cost(1 * np.exp(dm), 1 * np.exp(dl)) > cost(1, 1)
    exact_pt = 2 * np.exp(dl) / np.exp(dm)**2 > 2
    assert pd == exact_pd and pt == exact_pt, "E5 failed"
print("CHECK E5 a group is costlier per decision iff dln(lambda) > dln(mu); per unit time iff dln(lambda) > 2 dln(mu): OK")
print("ALL CHECKS PASSED")
