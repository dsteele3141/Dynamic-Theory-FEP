"""Prediction L2 in simulation: maintenance cost vs predictability of the disturbance (doc 54; SI S8.6).

Run:  /usr/bin/python3 l2_maintenance_cost.py > ../results/l2_maintenance_cost.out.txt   (about 30 s)

L2 (manuscript Sec. VI): at fixed disturbance size, the free-energy cost of holding the wall steady falls
as the disturbance's correlation time tau rises; passive walls pay no such cost.

"Fixed disturbance size" = fixed passive damage d = Var(s)_passive - D_s/lam (the excess of the wall
variance over its noise floor, without action). Fixing the force variance instead is a confound: a fast
disturbance is averaged out by the wall and does little damage (doc 54 section 3).
Cost measures (the model has no explicit pump chemistry):
  pump power  W = <a o ds/dt> / D_s  (work rate the action delivers to the wall, in units of the wall
                temperature; a lower bound on the free energy the action must consume)
  excess wall dissipation  sigma_s(living) - sigma_s(oracle)  (doc 53: the cost of acting on inferred states)
  effort <a^2> (control-theory quadratic cost; reported, not a thermodynamic quantity)

Part A, linear model (doc 45; OU environment, Kalman-Bucy internal states, action a -> -c m), exact
(Lyapunov):
  L2a nominal (lam 1, D_s 0.2, tau_a 0.05, c 1, d 0.5), tau = 0.03 ... 30: W and the excess dissipation
      fall monotonically; the repaired fraction of the damage does not fall.
  L2b mechanism: the relative posterior uncertainty P/Var(eta) falls monotonically with tau.
  L2c robustness: 500 random parameter sets (lam, d in [0.1, 10]; D_s, tau_a in [0.005, 0.5];
      c in [0.2, 20]), 13 values of tau in [0.03, 30]: W and the excess dissipation fall monotonically
      and the repaired fraction does not fall, in 100% of sets.
  L2d negative controls: passive (no action) W = 0 at every tau (exact); at fixed FORCE variance (the
      confound) W is not monotone in tau (nominal set) - the prediction must be stated at fixed damage.
  Reported: effort <a^2> is monotone in only part of the sets: it is not the cost measure L2 concerns.
Part B, nonlinear model (doc 47; bistable environment, variational internal states), simulated:
  L2e clock change gamma = 3, 1, 0.3 (k, D_eta x gamma: same stationary distribution, correlation time
      x 1/gamma), c set per gamma so that the passive damage is fixed (passive damage is exactly
      proportional to c^2 in expectation): W falls as the correlation time rises (> 3 SE per step),
      repaired fraction >= 0.8 at every gamma.
"""
import numpy as np
from scipy.linalg import solve_continuous_lyapunov as lyap
from multiprocessing import Pool

TAUS = np.array([0.03, 0.1, 0.3, 1.0, 3.0, 10.0, 30.0])
NOM = dict(lam=1.0, Ds=0.2, ta=0.05, c=1.0, d=0.5)


# ---------------------------------------------------------------------------------------- Part A
def linear(tau, lam, Ds, ta, c, d, fixed="damage", V=None):
    R = 2 * Ds; al = 1 / tau
    if V is None:
        V = d * lam * (lam + al) / c**2 if fixed == "damage" else d * lam * (lam + 1.0) / c**2
    De = V * al
    A_ = c**2 / R; P = (-2 * al + np.sqrt(4 * al**2 + 8 * A_ * De)) / (2 * A_); K = c * P / R

    def cov(g, oracle=False):                                  # x = (eta, s, a, m)
        J = np.array([[-al, 0, 0, 0], [c, -lam, 1, 0],
                      [-g * c / ta if oracle else 0, 0, -1 / ta, 0 if oracle else -g * c / ta],
                      [K * c, 0, 0, -al - K * c]])
        B = np.zeros((4, 2)); B[0, 0] = np.sqrt(2 * De); B[1, 1] = np.sqrt(R); B[3, 1] = K * np.sqrt(R)
        return lyap(J, -B @ B.T)
    F = np.array([c, 0, 1, 0])
    sig = lambda S: (F @ S @ F - lam * F @ S[:, 1]) / Ds
    S, S0, So = cov(1.0), cov(0.0), cov(1.0, True)
    W = lambda S: (S[2, 2] + c * S[2, 0] - lam * S[2, 1]) / Ds  # <a (-lam s + c eta + a)> / D_s
    dmg = S0[1, 1] - Ds / lam
    return dict(W=W(S), W0=W(S0), ex=sig(S) - sig(So), pv=P / V, eff=S[2, 2],
                rep=(dmg - (S[1, 1] - Ds / lam)) / dmg, dmg=dmg)


def part_a():
    r = [linear(t, **NOM) for t in TAUS]
    W, ex, rep, pv = (np.array([x[k] for x in r]) for k in ("W", "ex", "rep", "pv"))
    assert np.allclose([x["dmg"] for x in r], NOM["d"]), "damage not fixed"
    assert np.all(np.diff(W) < 0) and np.all(np.diff(ex) < 0) and np.all(np.diff(rep) >= -1e-12), f"L2a {W} {ex} {rep}"
    print("CHECK L2a nominal, fixed passive damage 0.5, tau = " + ", ".join(f"{t:g}" for t in TAUS)
          + f": pump power W {', '.join(f'{x:.2f}' for x in W)} (falls x{W[0] / W[-1]:.1f}); excess dissipation "
          + f"{', '.join(f'{x:.2f}' for x in ex)}; repaired fraction {rep[0]:.3f} -> {rep[-1]:.3f} (does not fall): OK")
    assert np.all(np.diff(pv) < 0), "L2b"
    print(f"CHECK L2b mechanism: relative posterior uncertainty P/Var(eta) {pv[0]:.3f} -> {pv[-1]:.3f}, monotone: OK")

    rng = np.random.default_rng(0); taus = np.logspace(-1.5, 1.5, 13); n = 500
    okW = okE = okR = okF = 0
    for _ in range(n):
        p = dict(lam=10**rng.uniform(-1, 1), Ds=10**rng.uniform(np.log10(0.005), np.log10(0.5)),
                 ta=10**rng.uniform(np.log10(0.005), np.log10(0.5)), c=10**rng.uniform(np.log10(0.2), np.log10(20)),
                 d=10**rng.uniform(-1, 1))
        rr = [linear(t, **p) for t in taus]
        W_, ex_, rep_, eff_ = (np.array([x[k] for x in rr]) for k in ("W", "ex", "rep", "eff"))
        okW += np.all(np.diff(W_) < 0); okE += np.all(np.diff(ex_) < 0)
        okR += np.all(np.diff(rep_) >= -1e-9); okF += np.all(np.diff(eff_) < 0)
    assert okW == okE == okR == n, f"L2c {okW} {okE} {okR}"
    print(f"CHECK L2c robustness, {n} random parameter sets x 13 tau in [0.03, 30]: W falls monotonically in "
          f"{100 * okW / n:.0f}%, excess dissipation in {100 * okE / n:.0f}%, repaired fraction does not fall in "
          f"{100 * okR / n:.0f}% (effort <a^2> monotone in only {100 * okF / n:.0f}%: not the L2 cost measure): OK")

    W0 = [x["W0"] for x in r]
    Wf = np.array([linear(t, **NOM, fixed="force")["W"] for t in TAUS])
    assert np.all(np.array(W0) == 0) and not np.all(np.diff(Wf) < 0), f"L2d {W0} {Wf}"
    print(f"CHECK L2d negative controls: passive W = 0 at every tau (exact); at fixed force variance W is not "
          f"monotone ({', '.join(f'{x:.2f}' for x in Wf)}): the prediction holds at fixed damage: OK")


# ---------------------------------------------------------------------------------------- Part B
lam, D_s, tau_a = 1.0, 0.2, 0.05
R = 2 * D_s
dt, N, T, burn = 2e-3, 64, 150.0, 10.0


def sim(args):
    gam, c, mode, seed = args
    k, D_eta = gam, 0.25 * gam
    rng = np.random.default_rng(seed)
    n, nb = int(T / gam / dt) if gam < 1 else int(T / dt), int(burn / min(gam, 1) / dt)
    g = {"var": 1.0, "oracle": 1.0, "none": 0.0}[mode]
    eta = rng.choice([-1.0, 1.0], N) + 0.1 * rng.standard_normal(N)
    s, a, m = np.zeros(N), np.zeros(N), np.zeros(N); v = np.full(N, 0.8)
    W = np.zeros(N); sv = []; cnt = 0
    for step in range(n):
        dWe, dWs = rng.standard_normal(N) * np.sqrt(dt), rng.standard_normal(N) * np.sqrt(dt)
        dy = c * eta * dt + np.sqrt(R) * dWs
        tgt = eta if mode == "oracle" else m
        if step >= nb:
            W += a * (-lam * s + c * eta + a); cnt += 1
            if step % 10 == 0:
                sv.append(s.copy())
        s = s + (-lam * s + c * eta + a) * dt + np.sqrt(R) * dWs
        a = a - (a + g * c * tgt) / tau_a * dt
        m_new = m - k * (m**3 + 3 * m * v - m) * dt + (c * v / R) * (dy - c * m * dt)
        v = np.maximum(v + (-2 * k * (3 * m**2 + 3 * v - 1) * v + 2 * D_eta - c**2 * v**2 / R) * dt, 1e-6)
        m = m_new
        eta = eta - k * (eta**3 - eta) * dt + np.sqrt(2 * D_eta) * dWe
    sv = np.array(sv)
    return dict(W=W / cnt / D_s, vs=sv.var(0))                  # per trajectory


def ms(x):
    return x.mean(), x.std(ddof=1) / np.sqrt(x.size)


def part_b():
    gams = (3.0, 1.0, 0.3)
    with Pool(9) as pool:
        pas = pool.map(sim, [(gm, 1.0, "none", 10 + i) for i, gm in enumerate(gams)])
        h = [r["vs"].mean() - D_s / lam for r in pas]          # passive damage at c = 1
        cs = [np.sqrt(h[1] / hh) for hh in h]                   # fixes the damage at its gamma = 1 value
        liv = pool.map(sim, [(gm, c, "var", 20 + i) for i, (gm, c) in enumerate(zip(gams, cs))]
                       + [(gm, c, "none", 30 + i) for i, (gm, c) in enumerate(zip(gams, cs))])
    Ws = [ms(r["W"]) for r in liv[:3]]
    rep = [(ms(p_["vs"])[0] - ms(l_["vs"])[0]) / (ms(p_["vs"])[0] - D_s / lam) for l_, p_ in zip(liv[:3], liv[3:])]
    dmg = [ms(p_["vs"])[0] - D_s / lam for p_ in liv[3:]]
    steps_ok = all(Ws[i][0] - Ws[i + 1][0] > 3 * np.hypot(Ws[i][1], Ws[i + 1][1]) for i in range(2))
    assert steps_ok and min(rep) >= 0.8, f"L2e {Ws} {rep} {dmg}"
    print("CHECK L2e nonlinear (bistable, variational), correlation time x 1/3, 1, 3.3 at fixed passive damage "
          f"(c = {', '.join(f'{c:.2f}' for c in cs)}; damage {', '.join(f'{x:.3f}' for x in dmg)}): pump power W "
          + ", ".join(f"{w[0]:.3f} +/- {w[1]:.3f}" for w in Ws)
          + f" falls; repaired fraction {', '.join(f'{x:.2f}' for x in rep)}: OK")


if __name__ == "__main__":
    part_a()
    part_b()
    print("ALL CHECKS PASSED")
