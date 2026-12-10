"""Dual control: policy-dependent sensor precision (doc 67; roadmap 0i item 4).

Doc 62's belief model plus an attention control v that sets the sensor precision:
  dx = (a x + u) dt + sigma dW1,   dy = c x dt + sqrt(rho(v)) dW2,   rho(v) = rho0/(1+v),
  u = -L mu (mu = Kalman-Bucy mean),  attention dissipation C(v) = kappa v (nats per unit time).
Physical objective (path-form EFE, doc 60/62): J(L, v) = E eps + KL rate + C(v).

X1  Certainty equivalence survives policy-dependent (deterministic) precision: the joint optimum
    over (L, v) has L* = sigma^2 S, and v* solves the 1-D problem min_v sigma^2 S^2 P(v)/2 + C(v).
    Control kappa = 0: v* at the upper bound (free attention is always taken).
X2  Information rate (Duncan): I = Pi P/2 = sigma^2/(2P) + a exactly (Pi = c^2/rho); checked against
    the per-sample information of a sampled Kalman filter, I_Delta/Delta -> I (observed order 2).
X3  Exact value of information: dJ*/dI = -S^2 P^2.
X4  Per-sample identity  -H[Q(o)] + E H[p(o|x)] = -I(x;o)  (outcomes form). The states-form
    ambiguity's policy-dependent part grows as 1/Delta; the outcomes-form combination converges.
X5  Attention optima: physical v* vs states-form EFE (J + ambiguity at sampling interval Delta) vs
    an added epistemic bonus beta*I. Both over-attend; excess physical cost reported.
X5c Replacing the price of not knowing by -beta*I (pragmatic part = full-information lambda):
    exact iff beta = S^2 P*^2; the FEP's unit weight beta = 1 is exact iff S P* = 1.
X6  Monte Carlo of the joint (x, mu) diffusion at (L*, v*).
"""
import time
import numpy as np
from scipy.linalg import solve_continuous_lyapunov
from scipy.optimize import minimize_scalar, minimize

t0 = time.time()
rng = np.random.default_rng(67)
OUT = []


def log(s):
    print(s, flush=True); OUT.append(s)


def check(name, ok, msg):
    log("CHECK %s : %s   %s" % (name, "OK" if ok else "FAIL", msg))
    if not ok:
        raise SystemExit("FAILED " + name)


a, sig2, c, w, rho0, VMAX = -0.3, 1.0, 1.0, 2.0, 1.0, 50.0
S = (a + np.sqrt(a ** 2 + w * sig2)) / sig2
lam = 0.5 * sig2 * S
Lstar = sig2 * S


def rho(v):
    return rho0 / (1 + v)


def P_of(r):
    return r * (a + np.sqrt(a ** 2 + c ** 2 * sig2 / r)) / c ** 2


def J_LQ(L, r):
    P = P_of(r); K = c * P / r
    A = np.array([[a, -L], [K * c, a - L - K * c]])
    Sg = solve_continuous_lyapunov(A, -np.diag([sig2, K ** 2 * r]))
    return 0.5 * w * Sg[0, 0] + L ** 2 * Sg[1, 1] / (2 * sig2)


def Jstar(v):                       # min over L (certainty equivalence, doc 62 B2)
    return lam + 0.5 * sig2 * S ** 2 * P_of(rho(v))


def Irate(v):
    r = rho(v); return c ** 2 * P_of(r) / (2 * r)


def argmin_v(f):
    grid = np.linspace(0, VMAX, 5001); k = int(np.argmin([f(x) for x in grid]))
    lo, hi = grid[max(k - 1, 0)], grid[min(k + 1, len(grid) - 1)]
    if k in (0, len(grid) - 1):
        return grid[k]
    return minimize_scalar(f, bounds=(lo, hi), method="bounded", options={"xatol": 1e-10}).x


# ---------------- X1 ----------------
rows = []
for kap in (0.01, 0.03, 0.1):
    v1 = argmin_v(lambda v: Jstar(v) + kap * v)
    res = minimize(lambda z: J_LQ(z[0], rho(max(z[1], 0))) + kap * max(z[1], 0), x0=[0.5 * Lstar, 1.0],
                   method="Nelder-Mead", options=dict(xatol=1e-9, fatol=1e-13, maxiter=20000))
    rows.append((kap, res.x[0], res.x[1], v1))
errL = max(abs(r[1] - Lstar) for r in rows); errv = max(abs(r[2] - r[3]) / (1 + r[3]) for r in rows)
v0 = argmin_v(lambda v: Jstar(v))
check("X1 certainty equivalence with policy-dependent precision", errL < 1e-4 and errv < 1e-4 and v0 == VMAX,
      "joint (L,v) optimum: max |L - sigma^2 S| %.1e, v vs 1-D %.1e; kappa = 0 -> v* = %.0f (bound)" % (errL, errv, v0))
for kap, L_, v_, v1 in rows:
    log("   kappa %.2f: L* %.6f (sigma^2 S %.6f), v* %.4f, P %.4f, I %.4f nats/time" % (kap, L_, Lstar, v1, P_of(rho(v1)), Irate(v1)))


# ---------------- X2 ----------------
def sampled(r, D):
    """stationary sampled Kalman filter, observation every D with noise variance r/D; returns P-, P+."""
    Pm = 1.0
    for _ in range(100000):
        Pp = 1 / (1 / Pm + c ** 2 * D / r)
        Pn = np.exp(2 * a * D) * Pp + sig2 * (np.exp(2 * a * D) - 1) / (2 * a)
        if abs(Pn - Pm) < 1e-15:
            break
        Pm = Pn
    return Pm, 1 / (1 / Pm + c ** 2 * D / r)

ident = max(abs(Irate(v) - (sig2 / (2 * P_of(rho(v))) + a)) for v in (0, 1, 5, 20))
errs = []
for D in (0.04, 0.02, 0.01):
    Pm, Pp = sampled(rho(2.0), D); errs.append(abs(0.5 * np.log(Pm / Pp) / D - Irate(2.0)))
order = np.log2(errs[0] / errs[1]), np.log2(errs[1] / errs[2])
check("X2 information rate I = Pi P/2 = sigma^2/(2P) + a", ident < 1e-13 and errs[-1] < 1e-2 and min(order) > 0.9,
      "identity err %.1e; sampled filter I_Delta/Delta err %.2e at Delta=0.01, order %.2f/%.2f" % (ident, errs[-1], *order))

# ---------------- X3 ----------------
vs = np.array([0.5, 2.0, 8.0]); hh = 1e-5
num = [(Jstar(v + hh) - Jstar(v - hh)) / (Irate(v + hh) - Irate(v - hh)) for v in vs]
ana = [-S ** 2 * P_of(rho(v)) ** 2 for v in vs]
check("X3 value of information dJ*/dI = -S^2 P^2", max(abs(n - x) / abs(x) for n, x in zip(num, ana)) < 1e-6,
      "  ".join("v=%.1f: %.5f vs %.5f" % (v, n, x) for v, n, x in zip(vs, num, ana)))

# ---------------- X4 ----------------
werr = 0; amb_d = []; out_d = []
for D in (0.1, 0.01, 0.001):
    vals = []
    for v in (1.0, 4.0):
        r = rho(v); Pm, Pp = sampled(r, D)
        HQ = 0.5 * np.log(2 * np.pi * np.e * (c ** 2 * Pm + r / D))
        Hamb = 0.5 * np.log(2 * np.pi * np.e * r / D)
        Ixo = 0.5 * np.log(Pm / Pp)
        werr = max(werr, abs(-HQ + Hamb + Ixo))
        vals.append((Hamb / D, (-HQ + Hamb) / D))
    amb_d.append(vals[0][0] - vals[1][0]); out_d.append(vals[0][1] - vals[1][1])
Ilim = -(Irate(1.0) - Irate(4.0))
check("X4 -H[Q(o)] + Amb = -I(x;o); states-form ambiguity diverges, outcomes form converges",
      werr < 1e-12 and amb_d[2] / amb_d[0] > 99 and abs(out_d[-1] - Ilim) < 2e-3,
      "identity err %.1e; ambiguity-rate difference (v=1 vs 4) %.2f, %.2f, %.2f at Delta 0.1/0.01/0.001; "
      "outcomes-form difference %.4f, %.4f, %.4f -> -(I1-I4) = %.4f" % (werr, *amb_d, *out_d, Ilim))

# ---------------- X5 ----------------
kap = 0.03
vstar = argmin_v(lambda v: Jstar(v) + kap * v); Jbest = Jstar(vstar) + kap * vstar
log("Attention optima at kappa = %.2f (physical v* = %.4f, P %.4f, J %.5f):" % (kap, vstar, P_of(rho(vstar)), Jbest))
alt = {}
for D in (1.0, 0.1, 0.01):
    alt["states-form EFE, Delta=%g" % D] = argmin_v(lambda v: Jstar(v) + kap * v + 0.5 * np.log(rho(v)) / D)
for beta in (0.1, 1.0):
    alt["epistemic bonus beta=%g" % beta] = argmin_v(lambda v: Jstar(v) + kap * v - beta * Irate(v))
over = True
for k, v in alt.items():
    ex = Jstar(v) + kap * v - Jbest
    over &= (v > vstar + 1e-6) and ex > 0
    log("   %-28s v %.4f  P %.4f  excess physical cost %.5f (%.1f%%)" % (k, v, P_of(rho(v)), ex, 100 * ex / Jbest))
check("X5 FEP epistemic terms over-attend relative to the physical optimum", over and alt["states-form EFE, Delta=0.01"] == VMAX,
      "all alternatives choose v > v*; states-form EFE at Delta=0.01 hits the bound v = %.0f" % VMAX)
# beta at which the bonus is exact: only beta = 0 (first-order condition)
betas = np.linspace(0, 0.05, 6)
vb = [argmin_v(lambda v, b=b: Jstar(v) + kap * v - b * Irate(v)) for b in betas]
check("X5b epistemic bonus exact only at beta = 0", abs(vb[0] - vstar) < 1e-8 and all(np.diff(vb) > 0),
      "v*(beta) = " + ", ".join("%.3f" % x for x in vb) + " for beta = 0..0.05")

# X5c: G = lambda + kappa v - beta I(v)  (no P in the pragmatic part)
bstar = S ** 2 * P_of(rho(vstar)) ** 2
vc = argmin_v(lambda v: lam + kap * v - bstar * Irate(v))
v1c = argmin_v(lambda v: lam + kap * v - 1.0 * Irate(v))
SP = [S * P_of(rho(v)) for v in (0.0, vstar, VMAX)]
check("X5c epistemic term replacing the uncertainty price: exact at beta = S^2 P*^2", abs(vc - vstar) < 1e-6,
      "beta* = %.4f -> v %.6f vs v* %.6f; beta = 1 -> v %.4f; S P ranges %.3f (v=0) .. %.3f (v*) .. %.3f (v=%.0f), so S P* = 1 is unreachable here"
      % (bstar, vc, vstar, v1c, SP[0], SP[1], SP[2], VMAX))

# ---------------- X6 ----------------
r = rho(vstar); P = P_of(r); K = c * P / r
Np, dt, Tb, Tm = 20000, 0.002, 10.0, 30.0
x = rng.normal(size=Np) * 0.5; mu = np.zeros(Np); ae = ak = 0.0; n = 0
for k in range(int((Tb + Tm) / dt)):
    u = -Lstar * mu
    dW1 = rng.normal(size=Np) * np.sqrt(dt); dW2 = rng.normal(size=Np) * np.sqrt(dt)
    dy = c * x * dt + np.sqrt(r) * dW2
    x, mu = x + (a * x + u) * dt + np.sqrt(sig2) * dW1, mu + (a * mu + u) * dt + K * (dy - c * mu * dt)
    if k * dt >= Tb and k % 5 == 0:
        ae += np.mean(0.5 * w * x ** 2); ak += np.mean(u ** 2) / (2 * sig2); n += 1
Jmc = ae / n + ak / n
check("X6 Monte Carlo at (L*, v*)", abs(Jmc - Jstar(vstar)) / Jstar(vstar) < 0.01,
      "J (without attention cost) closed form %.5f, Monte Carlo %.5f" % (Jstar(vstar), Jmc))

log("ALL CHECKS PASSED (%.0f s)" % (time.time() - t0))
open("../results/dual_control_precision.out.txt", "w", encoding="utf-8").write("\n".join(OUT) + "\n")
