"""calibration_nogo.py -- can DT's own slow dynamics produce calibration (kappa = 1)? (doc 83)

Model (doc 58 R2 / doc 82): x = (eta, s, mu),
    d eta = -theta eta dt + sqrt(2 De) dW,  ds = (-lam s + c eta) dt + sqrt(2 Ds) dW,
    d mu  = -gam k (mu - g s) dt + sqrt(2 gam T) dW,   E_mu = 1/2 k (mu - g s)^2.
The couplings (k, g) are made SLOW variables. In DT a slow variable drifts under the mean
mechanical force -<dE/dtheta> over the fast states, plus the gradient of any energy U(k, g) of
its own:   F_k = -1/2 <(mu - g s)^2> - dU/dk,   F_g = k <(mu - g s) s> - dU/dg.
Calibration (g-map, fast limit): k g^2 = T / R,  R = s_post / beta^2 (posterior variance of eta
in units of s).  kappa = k g^2 R / T.

 N1  Fast reader (gam k -> inf): the mean forces are world-independent (they equal -T/(2k) and 0
     whatever the world), while R varies between worlds -- so no U makes kappa = 1 in every
     world.  Negative control: R really differs (ratio > 1.2 between the two worlds).
 N2  Reader with memory (finite gam k, internal lag): the forces now depend on the world, but only
     through two numbers.  For random world 1 at its calibrated point we construct a world 2
     with the SAME two forces at the same (k, g) but R2 = 1.5 R1, so the calibrated point of
     world 1 is a fixed point in world 2 with kappa = 1.5, for ANY world-independent U.
 N3  The missing information is in the blanket's motion: rescaling eta (c -> c/r, De -> r^2 De)
     leaves the whole autocovariance of s AND R unchanged, while two worlds with the same Var s
     (single-time p(s)) can have different R (from N1).
 N4  Contrastive force: adding the same coupling evaluated on the external state mapped into
     mu-space, +1/2 <((g/beta) eta - g s)^2>, gives a force whose zero is kappa = 1 in every world
     (fast limit; error ~ 1/gam).  Negative control: the one-sided force with a fixed U = u k^2/2
     (U = u (k-3)^2/2, g = 1) gives kappa spread over a factor > 3 across the same worlds.
"""
import time
import numpy as np
from scipy.linalg import solve_continuous_lyapunov as lyap
from scipy.optimize import least_squares, brentq

t0 = time.time()
rng = np.random.default_rng(83)
out = []
OUT = "../results/calibration_nogo.out.txt"


def check(name, ok, msg):
    line = "CHECK %s : %s   %s" % (name, "OK" if ok else "FAIL", msg)
    print(line); out.append(line)
    if not ok:
        open(OUT, "w").write("\n".join(out) + "\nFAILED %s\n" % name)
        raise SystemExit("FAILED " + name)


def stats(w, k, g, gam, T=1.0):
    th, lam, c, De, Ds = w
    B = np.array([[th, 0, 0], [-c, lam, 0], [0, -gam * k * g, gam * k]])
    X = lyap(B, 2 * np.diag([De, Ds, gam * T]))
    Vs = X[1, 1]; beta = X[0, 1] / Vs; spost = X[0, 0] - X[0, 1]**2 / Vs
    m1 = X[2, 2] - 2 * g * X[2, 1] + g**2 * Vs          # <(mu - g s)^2>
    m2 = X[2, 1] - g * Vs                                # <(mu - g s) s>
    return dict(R=spost / beta**2, m1=m1, m2=m2, Vs=Vs, X=X, B=B)


def world():
    return np.array([rng.uniform(0.3, 2), rng.uniform(0.3, 2), rng.uniform(0.5, 2),
                     rng.uniform(0.2, 1), rng.uniform(0.05, 0.5)])


T = 1.0
# ---------------- N1 ----------------
dmax, rr = 0.0, 0.0
for _ in range(100):
    w1, w2 = world(), world(); g = rng.uniform(0.5, 2); k = rng.uniform(0.5, 3); gam = 1e6 / k
    a, b = stats(w1, k, g, gam), stats(w2, k, g, gam)
    dmax = max(dmax, abs(a["m1"] - T / k) * k, abs(b["m1"] - T / k) * k, abs(a["m2"]), abs(b["m2"]))
    rr = max(rr, max(a["R"], b["R"]) / min(a["R"], b["R"]))
check("N1", dmax < 1e-4 and rr > 1.2,
      "fast reader: forces equal -T/2k and 0 in every world (max dev %.1e); R differs (max ratio %.2f)" % (dmax, rr))

# ---------------- N2 ----------------
ok, worst_res, worst_R = 0, 0.0, 0.0
for _ in range(50):
    w1 = world(); g = rng.uniform(0.5, 2)
    R1 = stats(w1, 1.0, g, 1.0)["R"]; k = T / (g**2 * R1); gam = 1.0 / k    # calibrated, gam k = 1 (lag)
    s1 = stats(w1, k, g, gam)
    scale = np.array([1.0, 1.0, s1["m1"], s1["m2"], R1])

    def resid(lw):
        w = np.exp(lw); s = stats(w, k, g, gam)
        return (np.array([0, 0, s["m1"], s["m2"], s["R"]]) - np.array([0, 0, s1["m1"], s1["m2"], 1.5 * R1]))[2:] / np.abs(scale[2:])
    best = None
    for trial in range(6):
        x0 = np.log(w1) + (0 if trial == 0 else rng.normal(scale=0.5, size=5))
        r = least_squares(resid, x0, xtol=1e-15, ftol=1e-15, gtol=1e-15)
        if best is None or r.cost < best.cost:
            best = r
        if best.cost < 1e-24:
            break
    s2 = stats(np.exp(best.x), k, g, gam)
    res = max(abs(s2["m1"] / s1["m1"] - 1), abs(s2["m2"] - s1["m2"]) / abs(s1["m1"]))
    if res < 1e-9 and abs(s2["R"] / R1 - 1.5) < 1e-9 and np.all(np.linalg.eigvals(s2["B"]).real > 0):
        ok += 1; worst_res = max(worst_res, res)
check("N2", ok >= 45,
      "reader with lag: world 2 with the same two forces, R2 = 1.5 R1 found in %d/50 (max force mismatch %.1e) -> kappa = 1.5 at the same fixed point"
      % (ok, worst_res))

# ---------------- N3 ----------------
emax = 0.0
for _ in range(100):
    w = world(); r = rng.uniform(0.3, 3); g, k, gam = 1.0, 1.0, 1.0
    w2 = w.copy(); w2[2] = w[2] / r; w2[3] = w[3] * r**2
    a, b = stats(w, k, g, gam), stats(w2, k, g, gam)
    lags = np.linspace(0, 5, 21)
    from scipy.linalg import expm
    ca = [(expm(-a["B"] * t) @ a["X"])[1, 1] for t in lags]
    cb = [(expm(-b["B"] * t) @ b["X"])[1, 1] for t in lags]
    emax = max(emax, np.max(np.abs(np.array(ca) - cb)) / ca[0], abs(a["R"] / b["R"] - 1))
check("N3", emax < 1e-10,
      "rescaling eta leaves the s autocovariance (21 lags) and R unchanged (max rel. dev %.1e); same Var s with different R: N1" % emax)

# ---------------- N4 ----------------
kc, ko = [], []
u = 0.5
for _ in range(200):
    w = world(); g = rng.uniform(0.5, 2)

    def Fc(lk):
        k = np.exp(lk); s = stats(w, k, g, 1e5 / k)
        return -0.5 * s["m1"] + 0.5 * g**2 * s["R"]        # internal half + external half
    k = np.exp(brentq(Fc, np.log(1e-4), np.log(1e4), xtol=1e-14))
    kc.append(k * g**2 * stats(w, k, g, 1e5 / k)["R"] / T)

    def Fo(lk):
        k = np.exp(lk); s = stats(w, k, g, 1e5 / k)
        return -0.5 * s["m1"] - u * (k - 3.0)              # one-sided: -<dE/dk> - dU/dk, U = u (k - 3)^2 / 2
    g = 1.0
    k = np.exp(brentq(Fo, np.log(1.0), np.log(1e4), xtol=1e-14))
    ko.append(k * g**2 * stats(w, k, g, 1e5 / k)["R"] / T)
kc, ko = np.array(kc), np.array(ko)
check("N4", np.max(np.abs(kc - 1)) < 1e-4 and ko.max() / ko.min() > 3,
      "contrastive force: kappa at its zero = 1 to %.1e in 200/200 worlds; one-sided + fixed U: kappa from %.2f to %.2f"
      % (np.max(np.abs(kc - 1)), ko.min(), ko.max()))

line = "ALL CHECKS PASSED (%.0f s)" % (time.time() - t0); print(line); out.append(line)
open(OUT, "w").write("\n".join(out) + "\n")
