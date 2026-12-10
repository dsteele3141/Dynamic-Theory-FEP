"""Stochastic dual control: unknown force gain, belief-space DP (doc 70; spine row 6, doc 67 limitation 1).

World:  dx = (a x + b u) dt + sigma dW,  b in {b1, b2} unknown (prior p0), x observed.
The belief (log-odds l of b = b1) evolves RANDOMLY with the data and its rate depends on u:
the dual effect is stochastic, so certainty equivalence fails and probing is possible.
Physical objective (path form, docs 60/62): E sum dt [ w x^2/2 + KL rate ],  KL rate = (b u)^2/(2 sigma^2)
(Girsanov: the drift the force actually produces is b u).  Full-information optimum (b known):
drift v* = -sigma^2 S x for EITHER b, u = v*/b, value S x0^2/2 + lambda T.
Solved by backward DP on an (x, l) grid, Gauss-Hermite expectation, horizon T, step D.

D0  DP accuracy: known-b edge of the grid vs the continuum full-information value; Monte Carlo of
    the optimal policy vs the DP value.
D1  Price of not knowing = expected path KL from the full-information optimum:
    J - (S x0^2/2 + lambda T) = E sum (b u + sigma^2 S x)^2 dt / (2 sigma^2)   (continuum identity).
D2  Probing: the cautious policy (plans with a frozen belief, no dual effect) vs the dual optimum.
    Sign-unknown case b = +-1: cautious u = 0 at p = 1/2, it never learns (turn-off); the optimum probes.
D3  FEP additive epistemic bonus (physical cost - beta * information gain about b): exact only at
    beta = 0; cost rises with beta.
D4  FEP replacement form (cautious planner + beta * information gain): best beta, residual excess,
    and the unit weight beta = 1.
D5  Information-dissipation inequality (run first): per unit time the information gained about b is
    Var(b) u^2/(2 sigma^2), the control dissipation is E[b^2] u^2/(2 sigma^2); so information <=
    dissipation, equality iff E b = 0, which makes beta = 1 the critical weight for the onset of probing.
"""
import time
import numpy as np
from numpy.polynomial.hermite_e import hermegauss
from scipy.optimize import minimize_scalar

t0 = time.time()
rng = np.random.default_rng(70)
OUT = []


def log(s):
    print(s, flush=True); OUT.append(s)


def check(name, ok, msg):
    log("CHECK %s : %s   %s" % (name, "OK" if ok else "FAIL", msg))
    if not ok:
        raise SystemExit("FAILED " + name)


a, sig2, w = -0.3, 1.0, 2.0
S = (a + np.sqrt(a ** 2 + w * sig2)) / sig2
lam = 0.5 * sig2 * S
T, D = 4.0, 0.05
NT = int(round(T / D))
XM, NX, LM, NL, UM, NU, NQ = 5.0, 121, 12.0, 49, 6.0, 49, 12
xs = np.linspace(-XM, XM, NX); ls = np.linspace(-LM, LM, NL); us = np.linspace(-UM, UM, NU)
zq, wq = hermegauss(NQ); wq = wq / wq.sum()
sd = np.sqrt(sig2 * D)
x0 = 2.0


def interp(V, xq, lq, quad=True):
    """bilinear interpolation on (xs, ls), clipped to the grid.  For value tables (quad=True) only the
    residual V - S x^2/2 is interpolated and the quadratic is added back exactly: linear interpolation
    of a convex function over-estimates it at every step, and that bias accumulates through the DP."""
    if quad:
        return interp(V - 0.5 * S * xs[:, None] ** 2, xq, lq, False) + 0.5 * S * xq ** 2
    fx = (np.clip(xq, -XM, XM) + XM) / (2 * XM) * (NX - 1)
    fl = (np.clip(lq, -LM, LM) + LM) / (2 * LM) * (NL - 1)
    i = np.minimum(fx.astype(int), NX - 2); j = np.minimum(fl.astype(int), NL - 2)
    tx = fx - i; tl = fl - j
    return ((1 - tx) * (1 - tl) * V[i, j] + tx * (1 - tl) * V[i + 1, j]
            + (1 - tx) * tl * V[i, j + 1] + tx * tl * V[i + 1, j + 1])


def stageQ(Vn, U, b, learn, beta, bonus_learn=True):
    """Q(x, l, u) = stage cost + E V' - beta * IG.  U broadcastable to (NX, NL, nu)."""
    X = xs[:, None, None]; L = ls[None, :, None]
    p1 = 1 / (1 + np.exp(-L)); ph = (p1, 1 - p1)
    Eb2 = p1 * b[0] ** 2 + (1 - p1) * b[1] ** 2
    Q = D * (0.5 * w * X ** 2 + Eb2 * U ** 2 / (2 * sig2))
    m = [X + (a * X + bh * U) * D for bh in b]
    EV = 0; IG = 0
    for h in (0, 1):
        for zk, wk in zip(zq, wq):
            xn = m[h] + sd * zk
            ln_ = L + ((xn - m[1]) ** 2 - (xn - m[0]) ** 2) / (2 * sig2 * D)
            ln_ = np.clip(ln_, -60, 60)
            EV = EV + ph[h] * wk * interp(Vn, xn, ln_ if learn else L + 0 * xn)
            if beta:
                pn1 = 1 / (1 + np.exp(-ln_))
                post = pn1 if h == 0 else 1 - pn1
                IG = IG + ph[h] * wk * np.log(np.maximum(post, 1e-300) / ph[h])
    return Q + EV - beta * IG


def solve(b, learn=True, beta=0.0):
    V = np.broadcast_to(0.5 * S * xs[:, None] ** 2, (NX, NL)).copy(); pol = np.zeros((NT, NX, NL))
    U = us[None, None, :]
    for t in range(NT - 1, -1, -1):
        Q = stageQ(V, U, b, learn, beta)
        k = np.argmin(Q, axis=2)
        # parabolic refinement of the argmin on the u grid
        kk = np.clip(k, 1, NU - 2)
        q0 = np.take_along_axis(Q, (kk - 1)[..., None], 2)[..., 0]
        q1 = np.take_along_axis(Q, kk[..., None], 2)[..., 0]
        q2 = np.take_along_axis(Q, (kk + 1)[..., None], 2)[..., 0]
        den = q0 - 2 * q1 + q2
        off = np.where(den > 1e-14, 0.5 * (q0 - q2) / np.where(den > 1e-14, den, 1), 0)
        pol[t] = us[kk] + np.clip(off, -1, 1) * (us[1] - us[0])
        V = stageQ(V, pol[t][:, :, None], b, learn, beta)[..., 0]
    return V, pol


def evaluate(b, pol):
    """true physical cost of a policy table (belief updates with the data)."""
    V = np.broadcast_to(0.5 * S * xs[:, None] ** 2, (NX, NL)).copy()
    for t in range(NT - 1, -1, -1):
        V = stageQ(V, pol[t][:, :, None], b, True, 0.0)[..., 0]
    return V


def at0(V, l0=0.0):
    return float(interp(V, np.array([x0]), np.array([l0]))[0])


def montecarlo(b, pol, p0=0.5, n=20000):
    bt = np.where(rng.random(n) < p0, b[0], b[1])
    x = np.full(n, x0); l = np.full(n, np.log(p0 / (1 - p0)))
    cost = np.zeros(n); mis = np.zeros(n)
    for t in range(NT):
        u = interp(pol[t], x, l, False)
        cost += D * (0.5 * w * x ** 2 + (bt * u) ** 2 / (2 * sig2))
        mis += 0.5 * D * (1 / sig2 + sd_[t + 1] * D) * (bt * u - vd[t] * x) ** 2
        m1 = x + (a * x + b[0] * u) * D; m2 = x + (a * x + b[1] * u) * D
        xn = x + (a * x + bt * u) * D + sd * rng.standard_normal(n)
        l = np.clip(l + ((xn - m2) ** 2 - (xn - m1) ** 2) / (2 * sig2 * D), -60, 60); x = xn
    cost += 0.5 * S * x ** 2
    return cost.mean(), cost.std() / np.sqrt(n), mis.mean(), (bt, )


# exact discrete (Euler-step) full-information Riccati: V_t = s_t x^2/2 + c_t, optimal drift v = vd_t x
sd_ = np.zeros(NT + 1); cd_ = np.zeros(NT + 1); vd = np.zeros(NT); sd_[NT] = S
for t in range(NT - 1, -1, -1):
    sp = sd_[t + 1]
    sd_[t] = D * w + sp * (1 + a * D) ** 2 / (1 + sp * D * sig2)
    cd_[t] = cd_[t + 1] + 0.5 * sp * sig2 * D
    vd[t] = -sp * (1 + a * D) / (1 / sig2 + sp * D)
Vdisc = 0.5 * sd_[0] * x0 ** 2 + cd_[0]
Vfull = 0.5 * S * x0 ** 2 + lam * T
log("discrete full-information value %.5f (Euler step D = %.2f; continuum %.5f)" % (Vdisc, D, Vfull))
log("S %.6f, lambda %.6f, full-information value S x0^2/2 + lambda T = %.5f (x0 = %.1f, T = %.1f)"
    % (S, lam, Vfull, x0, T))

# D5: small-u information gain per step by quadrature vs Var(b) u^2 D/(2 sigma^2)
uu = 0.05; rows = []
for b in ((1.0, -1.0), (0.5, 1.5)):
    for p1 in (0.2, 0.5, 0.8):
        ph = (p1, 1 - p1); m = [bh * uu * D for bh in b]; ig = 0.0
        for h in (0, 1):
            for zk, wk in zip(zq, wq):
                xn = m[h] + sd * zk
                l1 = np.log(p1 / (1 - p1)) + ((xn - m[1]) ** 2 - (xn - m[0]) ** 2) / (2 * sig2 * D)
                pn = 1 / (1 + np.exp(-l1)); post = pn if h == 0 else 1 - pn
                ig += ph[h] * wk * np.log(post / ph[h])
        Eb = p1 * b[0] + (1 - p1) * b[1]; Eb2 = p1 * b[0] ** 2 + (1 - p1) * b[1] ** 2; Vb = Eb2 - Eb ** 2
        rows.append((b, p1, ig / (uu ** 2 * D / (2 * sig2)), Vb, Eb2))
check("D5 information rate = Var(b) u^2/(2 sigma^2) <= control dissipation E[b^2] u^2/(2 sigma^2)",
      all(abs(r - Vb) < 0.01 * Vb and Vb <= Eb2 + 1e-12 for _, _, r, Vb, Eb2 in rows)
      and abs(rows[1][3] - rows[1][4]) < 1e-12,
      "  ".join("b%s p %.1f: IG/(u^2 D/2s^2) %.4f vs Var b %.4f, E b^2 %.4f" % (str(b), p1, r, Vb, Eb2)
                for b, p1, r, Vb, Eb2 in rows) + "  (equality only for b = +-1 at p = 1/2)")

summary = {}
for name, b in (("sign-unknown", (1.0, -1.0)), ("gain-unknown", (0.5, 1.5))):
    log("=== case %s: b in %s, p0 = 1/2 ===" % (name, b))
    Vo, Po = solve(b)
    Jo = at0(Vo)
    # D0
    edge = abs(at0(Vo, LM) - Vdisc) / Vdisc
    mc, se, mis, _ = montecarlo(b, Po)
    check("D0 %s DP accuracy" % name, edge < 0.01 and abs(mc - Jo) < max(4 * se, 0.01 * Jo),
          "known-b edge %.5f vs %.5f (rel %.1e); MC of optimal policy %.4f +- %.4f vs DP %.4f"
          % (at0(Vo, LM), Vdisc, edge, mc, se, Jo))
    # D1
    pnk = mc - Vdisc
    check("D1 %s price of not knowing = expected path KL from the full-information optimum" % name,
          abs(pnk - mis) < max(0.03 * abs(pnk), 4 * se),
          "J - V_full = %.4f vs E sum (D/2)(1/sigma^2 + s' D)(b u - v*)^2 = %.4f  (discrete form of the path KL)" % (pnk, mis))
    # D2 cautious
    Vc, Pc = solve(b, learn=False)
    Jc = at0(evaluate(b, Pc))
    uo = float(interp(Po[0], np.array([x0]), np.array([0.0]), False)[0])
    uc = float(interp(Pc[0], np.array([x0]), np.array([0.0]), False)[0])
    log("   optimal J %.4f (price of not knowing %.4f); cautious J %.4f (+%.1f%%); "
        "u(t=0, x0, p=1/2): optimal %.3f, cautious %.3f" % (Jo, Jo - Vdisc, Jc, 100 * (Jc - Jo) / Jo, uo, uc))
    if name == "sign-unknown":
        ok = abs(uc) < 1e-9 and abs(uo) > 0.3 and Jc > Jo * 1.05
    else:
        ok = Jc > Jo and abs(uo) > abs(uc)
    check("D2 %s probing from the path-form objective" % name, ok,
          "cautious excess %.1f%%; |u_opt| %.3f vs |u_caut| %.3f at p = 1/2" % (100 * (Jc - Jo) / Jo, abs(uo), abs(uc)))
    # D3 additive bonus
    add = []
    for beta in (0.1, 0.3, 1.0):
        _, Pb = solve(b, learn=True, beta=beta); add.append((beta, at0(evaluate(b, Pb))))
    check("D3 %s additive epistemic bonus exact only at beta = 0" % name,
          all(j > Jo - 1e-9 for _, j in add) and all(np.diff([Jo] + [j for _, j in add]) > -1e-6),
          "  ".join("beta %.1f: +%.2f%%" % (bb, 100 * (j - Jo) / Jo) for bb, j in add))
    # D4 replacement form
    cache = {}
    def Jrep(beta):
        if beta not in cache:
            _, Pb = solve(b, learn=False, beta=beta); cache[beta] = (at0(evaluate(b, Pb)), Pb)
        return cache[beta][0]
    grid = [0.0, 0.25, 0.5, 1.0, 2.0, 4.0]
    gv = [Jrep(bb) for bb in grid]
    k = int(np.argmin(gv)); lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
    rb = minimize_scalar(Jrep, bounds=(lo, hi), method="bounded", options={"xatol": 2e-3})
    bstar, Jb = rb.x, rb.fun
    J1 = Jrep(1.0)
    ub = float(interp(cache[bstar][1][0], np.array([x0]), np.array([0.0]), False)[0]) if bstar in cache else np.nan
    log("   replacement form: " + "  ".join("beta %.2f: +%.2f%%" % (bb, 100 * (j - Jo) / Jo) for bb, j in zip(grid, gv)))
    log("   best beta %.3f: excess +%.3f%% (u(0, x0, 1/2) = %.3f vs optimal %.3f); unit weight beta = 1: +%.2f%%"
        % (bstar, 100 * (Jb - Jo) / Jo, ub, uo, 100 * (J1 - Jo) / Jo))
    check("D4 %s replacement form: epistemic bonus recovers most of the value of probing, not all" % name,
          Jb >= Jo - 1e-6 and (Jc - Jb) > 0.5 * (Jc - Jo),
          "recovered %.1f%% of the cautious excess at beta* %.3f; residual +%.3f%%"
          % (100 * (Jc - Jb) / (Jc - Jo), bstar, 100 * (Jb - Jo) / Jo))
    summary[name] = (Jo, Jc, bstar, Jb, J1)

log("ALL CHECKS PASSED  (%.1f s)" % (time.time() - t0))
