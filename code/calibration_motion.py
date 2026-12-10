"""calibration_motion.py -- calibration from DT slow dynamics with a reader of the blanket's motion (doc 84).

Doc 83: DT's mean force on the stiffness k of a passive reader cannot calibrate it; the missing
term is +1/2 g^2 R, R = s_post/beta^2, and the information is in the blanket's motion.

Candidate mechanism (blanket-only, one-sided DT forces, no learning rule):
  * world/blanket:  d eta = -theta eta dt + sqrt(2De) dW1,  ds = (-lam s + c eta) dt + sqrt(2Ds) dW2
  * motion reader:  dz = -gf z dt + ds      (a high-pass filter of s; gf z -> ds/dt as gf -> inf)
                    nu = g s + a gf (z - rho s),  rho = Cov(z,s)/Var s   (nu synchronised: E[nu|s] = g s)
  * internal state: d mu = -gam k (mu - g s) dt + sqrt(2 gam T) dW
  * coupling budget: the slow stiffness k is shared,  E = 1/2 k (mu - g s)^2 + 1/2 (C - k)(nu - g s)^2,
    so DT's mean force on k is  F_k = -1/2 <(mu - g s)^2> + 1/2 <(nu - g s)^2>   (C drops out).
  Smooth-blanket identity: with Ds = 0, Var(ds/dt | s) = Var(c eta | s) = lam^2 R, so the reader with
  a = g/lam supplies exactly the missing term g^2 R.  a/g = 1/lam is a constant of the BLANKET, not
  of the world.

 M1  Ds = 0, a = g/lam, fast mu: kappa at the zero of F_k -> 1 in 200/200 random worlds
     (theta, c, De, lam, g random); error ~ 1/gf (slope ~ -1 over gf = 1e2..1e4).
 M2  Residual tuning is world-independent: a = 1.3 g/lam gives kappa = 1/1.69 in every world
     (spread < 1e-3).  Negative control: a reader tuned to a FIXED lam_ref (not the blanket's own
     lam) gives kappa spread > 2 across worlds.
 M3  Blanket noise Ds > 0, fast reader (gf = 1e3): the blanket's own white noise passes the
     filter, to leading order kappa = 1/(1 + Ds gf/(lam^2 R)) (to 10 %), and kappa -> 1 as Ds -> 0
     (Ds scaled by 1e-6 gives |kappa - 1| < 0.02).  [Premises fixed: kappa is not < 1
     for every gf (a slow filter is not a velocity reader), and not strictly below its noise-free
     value (blanket noise also raises R).]
 M4  Stability (the decisive check).  With the reciprocal force (the coupling budget) the zero is
     right but UNSTABLE: dF_k/dk > 0 at k*, and Langevin runs started at 0.8 k* and 1.25 k* run
     away (below 0.3 k*, above 3 k*).  Reason: the internal free energy 1/2 T ln k is concave in
     the stiffness, so balancing it against any readout term linear in the stiffness gives a
     maximum, in any parametrisation (doc 84 sec. 3).
 M5  Non-reciprocal control (allowed only under a drive): the slow variable is pushed by the
     internal spread with the opposite sign, F_k = +1/2 <(mu - g s)^2> - 1/2 <(nu - g s)^2>.
     Langevin runs from 0.5 k* and 2 k* settle at k* (within 3 %), kappa within 0.1 of 1.
     Negative control: without the motion readout, k grows without limit (> 5 k*).
"""
import time
import numpy as np
from scipy.linalg import solve_continuous_lyapunov as lyap
from scipy.optimize import brentq

t0 = time.time()
rng = np.random.default_rng(84)
out = []
OUT = "../results/calibration_motion.out.txt"
T = 1.0


def check(name, ok, msg):
    line = "CHECK %s : %s   %s" % (name, "OK" if ok else "FAIL", msg)
    print(line); out.append(line)
    if not ok:
        open(OUT, "w").write("\n".join(out) + "\nFAILED %s\n" % name)
        raise SystemExit("FAILED " + name)


def world():
    return dict(th=rng.uniform(0.3, 2), lam=rng.uniform(0.3, 2), c=rng.uniform(0.5, 2),
                De=rng.uniform(0.2, 1), Ds=rng.uniform(0.05, 0.5), g=rng.uniform(0.5, 2))


def reader_stats(w, gf, Ds):
    """(eta, s, z): R and Var(z|s)."""
    th, lam, c, De = w["th"], w["lam"], w["c"], w["De"]
    B = np.array([[th, 0, 0], [-c, lam, 0], [-c, lam, gf]])
    D = np.array([[De, 0, 0], [0, Ds, Ds], [0, Ds, Ds]])
    X = lyap(B, 2 * D)
    Vs = X[1, 1]; beta = X[0, 1] / Vs; spost = X[0, 0] - X[0, 1]**2 / Vs
    Vz_s = X[2, 2] - X[2, 1]**2 / Vs
    return spost / beta**2, Vz_s, X[2, 1] / Vs


def kappa_fast(w, gf, Ds, a_over_g):
    """fast mu: zero of F_k is T/k = a^2 gf^2 Var(z|s); kappa = k g^2 R / T = R/(a_over_g^2 gf^2 Var(z|s))."""
    R, Vz_s, _ = reader_stats(w, gf, Ds)
    return R / (a_over_g**2 * gf**2 * Vz_s)


# ---------------- M1 ----------------
GF = [1e2, 1e3, 1e4]; errs = np.zeros((200, 3))
for i in range(200):
    w = world()
    for j, gf in enumerate(GF):
        errs[i, j] = abs(kappa_fast(w, gf, 0.0, 1 / w["lam"]) - 1)
sl = np.polyfit(np.log(GF), np.log(errs.T), 1)[0]
check("M1", errs[:, 2].max() < 1e-3 and np.all(np.abs(sl + 1) < 0.15),
      "smooth blanket, a = g/lam: |kappa - 1| <= %.1e at gf = 1e4 in 200/200 worlds; slope vs gf %.2f..%.2f"
      % (errs[:, 2].max(), sl.min(), sl.max()))

# ---------------- M2 ----------------
km, kref = [], []
for i in range(200):
    w = world()
    km.append(kappa_fast(w, 1e5, 0.0, 1.3 / w["lam"]))
    kref.append(kappa_fast(w, 1e5, 0.0, 1 / 1.0))          # reader tuned to lam_ref = 1, not the blanket's lam
km, kref = np.array(km), np.array(kref)
check("M2", np.abs(km - 1 / 1.69).max() < 1e-3 and kref.max() / kref.min() > 2,
      "mistuned a = 1.3 g/lam: kappa = %.4f..%.4f (1/1.69 = %.4f) in every world; control lam_ref fixed: kappa %.2f..%.2f"
      % (km.min(), km.max(), 1 / 1.69, kref.min(), kref.max()))

# ---------------- M3 ----------------
# premise fixed (2026-11-09): kappa is not < 1 for every gf -- a slow filter is not a velocity reader
# (kappa > 1); for a fast reader the blanket's own white noise passes through, gf^2 Var(z|s) ~ lam^2 R + Ds gf.
gf = 1e3; scales = [1.0, 1e-2, 1e-4, 1e-6]
below, mono, fe, kb = True, True, 0.0, []
for i in range(100):
    w = world(); prev = -np.inf; row = []; k0 = kappa_fast(w, gf, 0.0, 1 / w["lam"])   # finite-gf reference
    for sc in scales:
        Ds = w["Ds"] * sc; kap = kappa_fast(w, gf, Ds, 1 / w["lam"]); R = reader_stats(w, gf, Ds)[0]
        below &= kap <= k0 + 1e-12; mono &= kap >= prev - 1e-12; prev = kap; row.append(kap)
        pred = 1 / (1 + Ds * gf / (w["lam"]**2 * R))
        fe = max(fe, abs(kap / pred - 1))
    kb.append(row)
kb = np.array(kb)
check("M3", np.abs(kb[:, -1] - 1).max() < 0.02 and fe < 0.10,
      "blanket noise, gf = 1e3: kappa -> 1 as Ds -> 0 (max |kappa-1| %.1e at 1e-6); median kappa at Ds x (1, 1e-2, 1e-4, 1e-6): %s; "
      "leading order kappa = 1/(1 + Ds gf/(lam^2 R)) to %.1e" % (np.abs(kb[:, -1] - 1).max(), ", ".join("%.3f" % v for v in np.median(kb, axis=0)), fe))

# ---------------- M4: Langevin simulation, k slow ----------------
w = dict(th=0.7, lam=1.2, c=1.0, De=0.5, Ds=0.0, g=1.0)
g, lam, gf, gam = w["g"], w["lam"], 100.0, 200.0
R, Vz_s, rho = reader_stats(w, gf, 0.0)
a = g / lam


def Fk_lyap(k):                                            # finite-speed mu, 4-state Lyapunov
    th, c, De = w["th"], w["c"], w["De"]
    B = np.array([[th, 0, 0, 0], [-c, lam, 0, 0], [-c, lam, gf, 0], [0, -gam * k * g, 0, gam * k]])
    X = lyap(B, 2 * np.diag([De, 0, 0, gam * T]))
    m1 = X[3, 3] - 2 * g * X[3, 1] + g**2 * X[1, 1]
    return -0.5 * m1 + 0.5 * a**2 * gf**2 * Vz_s
kstar = brentq(Fk_lyap, 1e-3, 1e3)

N, dt, eps = 32, 1e-3, 2.0
def simulate(sign, k0, steps=200_000, readout=True, eps=eps):
    """sign = +1: reciprocal DT force on k (the budget); sign = -1: non-reciprocal control (internal-spread term reversed)."""
    eta = rng.normal(size=N) * np.sqrt(w["De"] / w["th"]); s = np.zeros(N); z = np.zeros(N); mu = np.zeros(N)
    for _ in range(5000):                                          # burn in the world and blanket
        ds = (-lam * s + w["c"] * eta) * dt
        eta += -w["th"] * eta * dt + np.sqrt(2 * w["De"] * dt) * rng.standard_normal(N); z += -gf * z * dt + ds; s += ds
    k = np.full(N, k0); ks = []
    sq = np.sqrt(2 * w["De"] * dt); sqm = np.sqrt(2 * gam * T * dt)
    for t in range(steps):
        ds = (-lam * s + w["c"] * eta) * dt
        eta += -w["th"] * eta * dt + sq * rng.standard_normal(N)
        z += -gf * z * dt + ds
        s += ds
        ex = np.exp(-gam * k * dt)                                  # exact OU step at fixed s (Euler biases Var mu)
        mu = g * s + (mu - g * s) * ex + np.sqrt(T / k * (1 - ex**2)) * rng.standard_normal(N)
        nu = g * s + a * gf * (z - rho * s)
        Fk = sign * (-0.5 * (mu - g * s)**2 + (0.5 * (nu - g * s)**2 if readout else 0.0))
        k = np.clip(k + eps * Fk * dt, 1e-2, 1e2)
        if t > steps // 2 and t % 100 == 0:
            ks.append(k.copy())
    return np.median(np.array(ks)[-1]), np.mean(ks)

# M4: reciprocal force (budget): right zero, unstable
h = 1e-4 * kstar
slope = (Fk_lyap(kstar + h) - Fk_lyap(kstar - h)) / (2 * h)
lo, _ = simulate(+1, 0.8 * kstar); hi, _ = simulate(+1, 1.25 * kstar)
check("M4", slope > 0 and lo < 0.3 * kstar and hi > 3 * kstar,
      "reciprocal force (coupling budget): zero at k* = %.3f (kappa = %.3f) but dF/dk = %.4f > 0 (unstable); "
      "Langevin from 0.8 k* -> %.3f, from 1.25 k* -> %.2f" % (kstar, kstar * g**2 * R / T, slope, lo, hi))

# M5: non-reciprocal control: stable calibration
_, ksim = simulate(-1, 0.5 * kstar, steps=600_000); _, ksim2 = simulate(-1, 2.0 * kstar, steps=600_000)
_, kno = simulate(-1, 0.5 * kstar, readout=False, steps=600_000)
kap, kap2 = ksim * g**2 * R / T, ksim2 * g**2 * R / T
check("M5", abs(ksim / kstar - 1) < 0.03 and abs(ksim2 / kstar - 1) < 0.03 and abs(kap - 1) < 0.1 and kno > 5 * kstar,
      "non-reciprocal control: Langevin from 0.5 k* and 2 k* -> k = %.3f, %.3f vs fixed point %.3f (kappa = %.3f, %.3f); "
      "control without the motion readout: k keeps growing (%.1f at the end, > 5 k*)" % (ksim, ksim2, kstar, kap, kap2, kno))

line = "ALL CHECKS PASSED (%.0f s)" % (time.time() - t0); print(line); out.append(line)
open(OUT, "w").write("\n".join(out) + "\n")
