"""Outcomes-form pragmatic term from the path action (doc 69; spine row 6, doc 67 condition 3).

Doc 62/67 model:  dx = (a x + u) dt + sigma dW1,  dy = c x dt + sqrt(rho) dW2,  u = -L mu,
mu = Kalman-Bucy mean (variance P).  Preferences eps = w x^2/2.  Physical objective (path form,
docs 60/62): J(L) = E eps + KL rate = (w/2) E x^2 + L^2 E mu^2 / (2 sigma^2);  lambda = sigma^2 S/2.
Preferred path measure Ptilde = full-information optimum: dx = at x dt + sigma dW, at = a - sigma^2 S.
Preferred OUTCOMES = the outcome-path law of Ptilde (the self-consistent preferences, pushed through
the same likelihood).  mut = the Ptilde-model filter of x from y (variance Pt).

O1  Joint-path Gibbs identity, any L and rho:  J - lambda = KL[Q_xy || Ptilde_xy] rate
    = E(L mu - sigma^2 S x)^2 / (2 sigma^2).  At L* = sigma^2 S it is 1/2 sigma^2 S^2 P:
    the price of not knowing IS a path KL.
O2  Outcome-path risk KL[Q_y || Ptilde_y] rate = (Pi/2) E(mu - mut)^2 (Girsanov on innovations),
    checked against sampled filters (per-sample KL / Delta).  Data processing: KL_y <= KL_xy; the
    remainder is the hidden (conditional) KL.
O3  Pragmatic term per sample  -E ln ptilde(o_n | o_<n) = 1/2 ln(2 pi e rho/Delta) + Delta*pi + o(Delta),
    pi = (Pi/2) E(x - mut)^2 = I + KL_y.  The divergent part equals the ambiguity, so at fixed rho the
    outcomes-form EFE has finite, policy-dependent part exactly KL_y.
O3b Control: marginal (time-stationary) preferences ptilde(o_n): finite part (Pi/w) E eps, no control
    cost, so the outcomes form is minimised by L -> infinity.
O4  Policy ranking: argmin_L of KL_y vs L* = sigma^2 S; excess physical cost; limits rho -> 0
    (KL_y -> KL_xy) and rho -> infinity (KL_y -> 0).
O5  Policy-dependent precision (doc 67): the pragmatic term's divergent part depends on v, so its
    rate diverges as 1/Delta; "pragmatic = lambda" (doc 67 X5c) cannot be derived.
O6  Monte Carlo of (x, mu, mut) at L*.
"""
import time
import numpy as np
from scipy.linalg import solve_continuous_lyapunov, solve_discrete_lyapunov
from scipy.optimize import minimize_scalar

t0 = time.time()
rng = np.random.default_rng(69)
OUT = []


def log(s):
    print(s, flush=True); OUT.append(s)


def check(name, ok, msg):
    log("CHECK %s : %s   %s" % (name, "OK" if ok else "FAIL", msg))
    if not ok:
        raise SystemExit("FAILED " + name)


a, sig2, c, w = -0.3, 1.0, 1.0, 2.0
S = (a + np.sqrt(a ** 2 + w * sig2)) / sig2
lam = 0.5 * sig2 * S
Lstar = sig2 * S
at = a - sig2 * S


def Pfil(A, r):                       # stationary Kalman-Bucy variance for drift A
    return r * (A + np.sqrt(A ** 2 + c ** 2 * sig2 / r)) / c ** 2


def cov(L, r):
    """stationary covariance of (x, mu, mut) under the closed loop Q."""
    P, Pt = Pfil(a, r), Pfil(at, r); K, Kt = c * P / r, c * Pt / r
    F = np.array([[a, -L, 0], [K * c, a - L - K * c, 0], [Kt * c, 0, at - Kt * c]])
    G = np.array([[np.sqrt(sig2), 0], [0, K * np.sqrt(r)], [0, Kt * np.sqrt(r)]])
    return solve_continuous_lyapunov(F, -G @ G.T), P, Pt


def parts(L, r):
    Sg, P, Pt = cov(L, r); Pi = c ** 2 / r
    J = 0.5 * w * Sg[0, 0] + L ** 2 * Sg[1, 1] / (2 * sig2)
    KLxy = (L ** 2 * Sg[1, 1] - 2 * L * sig2 * S * Sg[0, 1] + sig2 ** 2 * S ** 2 * Sg[0, 0]) / (2 * sig2)
    KLy = 0.5 * Pi * (Sg[1, 1] - 2 * Sg[1, 2] + Sg[2, 2])
    I = 0.5 * Pi * P
    prag = 0.5 * Pi * (Sg[0, 0] - 2 * Sg[0, 2] + Sg[2, 2])
    return dict(J=J, KLxy=KLxy, KLy=KLy, I=I, prag=prag, P=P, Pt=Pt, Sg=Sg)


# ---------------- O1 ----------------
err = 0; rows = []
for r in (0.1, 1.0, 10.0):
    for L in (0.3, Lstar, 3.0):
        d = parts(L, r); err = max(err, abs(d["J"] - lam - d["KLxy"]))
        rows.append((r, L, d["J"], d["KLxy"]))
dstar = parts(Lstar, 1.0)
ep = abs(dstar["KLxy"] - 0.5 * sig2 * S ** 2 * dstar["P"])
check("O1 joint-path Gibbs: J - lambda = KL[Q_xy||Ptilde_xy]; at L* = price of not knowing",
      err < 1e-12 and ep < 1e-12, "max identity err %.1e over 9 (L, rho); at L*, rho=1: KL_xy %.6f vs "
      "sigma^2 S^2 P/2 %.6f (err %.1e)" % (err, dstar["KLxy"], 0.5 * sig2 * S ** 2 * dstar["P"], ep))
log("   lambda = %.6f, L* = %.6f, at = %.6f" % (lam, Lstar, at))


# ---------------- discrete sampled model (independent check) ----------------
def dare(A, D, r):
    Pp = 1.0
    for _ in range(200000):
        Pn = A ** 2 * Pp + sig2 * D - (A * Pp * c) ** 2 / (c ** 2 * Pp + r / D)
        if abs(Pn - Pp) < 1e-16:
            break
        Pp = Pn
    return Pp


def sampled(L, r, D, rp=None):
    """Euler-sampled model, outcome o_n = c x_n + noise var r/D.  rp: sensor noise assumed by the
    preferred model (default r).  Returns per-sample KL[Q(o|past)||Pt(o|past)], pragmatic
    -E ln Pt(o|past), ambiguity, H[Q(o|past)]."""
    rp = r if rp is None else rp
    A, At = 1 + a * D, 1 + at * D
    Pp, Ptp = dare(A, D, r), dare(At, D, rp)
    K = A * Pp * c / (c ** 2 * Pp + r / D); Kt = At * Ptp * c / (c ** 2 * Ptp + rp / D)
    F = np.array([[A, -D * L, 0], [K * c, A - D * L - K * c, 0], [Kt * c, 0, At - Kt * c]])
    G = np.array([[1, 0], [0, K], [0, Kt]]); N = np.diag([sig2 * D, r / D])
    Sg = solve_discrete_lyapunov(F, G @ N @ G.T)
    sQ = c ** 2 * Pp + r / D; sP = c ** 2 * Ptp + rp / D
    dmm = Sg[1, 1] - 2 * Sg[1, 2] + Sg[2, 2]; dxm = Sg[0, 0] - 2 * Sg[0, 2] + Sg[2, 2]
    KL = 0.5 * (np.log(sP / sQ) + (sQ + c ** 2 * dmm) / sP - 1)
    prag = 0.5 * np.log(2 * np.pi * sP) + (c ** 2 * dxm + r / D) / (2 * sP)
    amb = 0.5 * np.log(2 * np.pi * np.e * r / D)
    HQ = 0.5 * np.log(2 * np.pi * np.e * sQ)
    return KL, prag, amb, HQ


# ---------------- O2 ----------------
errs = []; L0, r0 = 0.6, 1.0; d0 = parts(L0, r0)
for D in (0.02, 0.01, 0.005):
    KL, *_ = sampled(L0, r0, D); errs.append(abs(KL / D - d0["KLy"]))
order = np.log2(errs[0] / errs[1]), np.log2(errs[1] / errs[2])
dp = min(parts(L, r)["KLxy"] - parts(L, r)["KLy"] for r in (0.1, 1, 10) for L in (0.3, Lstar, 3.0))
check("O2 outcome-path risk KL_y = (Pi/2) E(mu - mut)^2; data processing KL_y <= KL_xy",
      errs[-1] < 5e-3 and min(order) > 0.8 and dp > 0,
      "L=0.6, rho=1: KL_y %.6f; sampled err %.2e at Delta=0.005, order %.2f/%.2f; min hidden KL %.2e > 0"
      % (d0["KLy"], errs[-1], *order, dp))
for r, L, J, KLxy in rows:
    d = parts(L, r)
    log("   rho %5.1f  L %.4f : J-lambda %.5f = KL_xy %.5f = KL_y %.5f + hidden %.5f"
        % (r, L, J - lam, KLxy, d["KLy"], KLxy - d["KLy"]))

# ---------------- O3 ----------------
errs = []; idt = 0
for r in (0.1, 1.0, 10.0):
    for L in (0.3, Lstar, 3.0):
        d = parts(L, r); idt = max(idt, abs(d["prag"] - d["I"] - d["KLy"]))
for D in (0.02, 0.01, 0.005):
    KL, prag, amb, HQ = sampled(L0, r0, D); errs.append(abs((prag - amb) / D - d0["prag"]))
order = np.log2(errs[0] / errs[1]), np.log2(errs[1] / errs[2])
KL, prag, amb, HQ = sampled(L0, r0, 0.005)
gid = abs((prag - HQ + amb) - (KL + amb))          # G = -E ln pt - H + Amb = KL + Amb, per sample
check("O3 pragmatic = Amb + Delta*(I + KL_y) + o(Delta); outcomes-form EFE finite part = KL_y",
      idt < 1e-12 and errs[-1] < 5e-3 and min(order) > 0.8 and gid < 1e-10,
      "identity pi = I + KL_y err %.1e; sampled finite part err %.2e at Delta=0.005, order %.2f/%.2f; "
      "per-sample G identity err %.1e" % (idt, errs[-1], *order, gid))
log("   L=0.6, rho=1: pi %.6f = I %.6f + KL_y %.6f; lambda %.6f (pi != lambda)"
    % (d0["prag"], d0["I"], d0["KLy"], lam))


# ---------------- O3b ----------------
Vt = sig2 / (2 * (-at))
def marg_finite(L, r):            # finite part of -E ln ptilde_marg(o_n), stationary preferred variance Vt
    return 0.5 * c ** 2 / r * (cov(L, r)[0][0, 0] - Vt)
Ls = np.array([0.5, 1, 2, 5, 20, 100]); mf = [marg_finite(L, 1.0) for L in Ls]
scal = max(abs(marg_finite(L, 1.0) + 0.5 * c ** 2 * Vt - (c ** 2 / w) * 0.5 * w * cov(L, 1.0)[0][0, 0])
           for L in Ls)
check("O3b control: marginal preferences give (Pi/w) E eps, no control cost; minimised as L -> inf",
      scal < 1e-12 and all(np.diff(mf) < 0),
      "scaling err %.1e; finite part at L = %s: %s (monotone decreasing)"
      % (scal, ", ".join("%g" % L for L in Ls), ", ".join("%.4f" % m for m in mf)))

# ---------------- O4 ----------------
log("   rho     P       argmin_L KL_y   L*        excess J (%)   KL_y/KL_xy at L=0.6")
res = []
for r in (1e-5, 1e-4, 1e-3, 0.01, 0.1, 1.0, 10.0, 100.0):
    Lo = minimize_scalar(lambda L: parts(L, r)["KLy"], bounds=(1e-3, 30), method="bounded",
                         options={"xatol": 1e-10}).x
    Jo, Js = parts(Lo, r)["J"], parts(Lstar, r)["J"]
    d = parts(0.6, r); ratio = d["KLy"] / d["KLxy"]
    res.append((r, Lo, 100 * (Jo - Js) / Js, ratio))
    log("   %8.0e  %.4f  %.6f      %.6f  %8.4f       %.4f" % (r, parts(Lo, r)["P"], Lo, Lstar,
                                                            100 * (Jo - Js) / Js, ratio))
check("O4 ranking: outcomes-form optimum vs physical L*; rho->0 and rho->inf limits",
      all(np.diff([q[3] for q in res]) < 0) and res[0][3] > 0.95 and res[-1][3] < 1e-3
      and abs(res[0][1] - Lstar) / Lstar < 0.05 and abs(res[5][1] - Lstar) / Lstar > 1,
      "KL_y/KL_xy monotone: %.4f at rho=1e-5 -> %.1e at rho=100; argmin_L KL_y %.4f at rho=1e-5 "
      "(L* %.4f), %.4f at rho=1 (over-controls)" % (res[0][3], res[-1][3], res[0][1], Lstar, res[5][1]))

# ---------------- O5 ----------------
rho0 = 1.0
def rho(v): return rho0 / (1 + v)
dself, dfix = [], []
for D in (0.1, 0.01, 0.001):
    ps, pf = [], []
    for v in (1.0, 4.0):
        _, p1, _, _ = sampled(Lstar, rho(v), D)                 # preferences use the same sensor
        _, p2, _, _ = sampled(Lstar, rho(v), D, rp=rho0)        # fixed preferences (sensor rho0)
        ps.append(p1 / D); pf.append(p2 / D)
    dself.append(ps[0] - ps[1]); dfix.append(pf[0] - pf[1])
check("O5 policy-dependent precision: pragmatic rate has no continuum limit",
      abs(dself[2] / dself[0]) > 50 and abs(dfix[2] / dfix[0]) > 50,
      "pragmatic-rate difference v=1 vs v=4: self-consistent %.2f, %.2f, %.2f; fixed %.2f, %.2f, %.2f "
      "at Delta 0.1/0.01/0.001 (both ~1/Delta)" % (*dself, *dfix))

# ---------------- O6 ----------------
r = 1.0; Sg, P, Pt = cov(Lstar, r); K, Kt = c * P / r, c * Pt / r
dt, nch, nst, burn = 0.002, 400, 30000, 5000
x = np.zeros(nch); m = np.zeros(nch); mt = np.zeros(nch); acc = np.zeros(3); n = 0
for k in range(nst):
    dW1 = rng.standard_normal(nch) * np.sqrt(dt); dW2 = rng.standard_normal(nch) * np.sqrt(dt)
    dy = c * x * dt + np.sqrt(r) * dW2
    x, m, mt = (x + (a * x - Lstar * m) * dt + np.sqrt(sig2) * dW1,
                m + (a - Lstar) * m * dt + K * (dy - c * m * dt),
                mt + at * mt * dt + Kt * (dy - c * mt * dt))
    if k >= burn:
        acc += [np.mean((m - mt) ** 2), np.mean((x - m) ** 2), np.mean(x ** 2)]; n += 1
acc /= n
cf = [Sg[1, 1] - 2 * Sg[1, 2] + Sg[2, 2], P, Sg[0, 0]]
rel = max(abs(acc[i] - cf[i]) / cf[i] for i in range(3))
check("O6 Monte Carlo of (x, mu, mut) at L*", rel < 0.03,
      "E(mu-mut)^2 %.5f vs %.5f; E(x-mu)^2 %.5f vs P %.5f; E x^2 %.5f vs %.5f (max rel %.3f)"
      % (acc[0], cf[0], acc[1], cf[1], acc[2], cf[2], rel))

log("ALL CHECKS PASSED  (%.1f s)" % (time.time() - t0))
