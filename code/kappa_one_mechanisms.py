"""Why would a driven system reach kappa = 1? (doc 81)

Run:  /usr/bin/python3 kappa_one_mechanisms.py   (writes ../results/kappa_one_mechanisms.out.txt)

Linear Langevin dx = -Bx dt + sqrt(2D) dW, T = 1. State (eta, s, mu); blanket s. Calibration (doc 79):
kappa = Pi_c / (S^2 Pi_post), S = H/g, with p_c(mu|s) = N(g s, 1/Pi_c) the fixed-s equilibrium of mu and
E*[eta|s] = H s, Pi_post the NESS conditional precision. Equivalently kappa = (g^2 Pi_c)/(H^2 Pi_post):
the ratio of the signal-to-noise with which mu registers s to that with which eta does.

Checks
 K1  Meaning. With kappa = 1 tuned, as internal relaxation becomes fast (rate gamma), the internal states
     become a statistical replica of the external states: |Var(S mu) - Var eta|, |I(mu;s) - I(eta;s)| and
     |alpha - g| (alpha = NESS E[mu|s]/s, the manuscript's kappa-section map) all -> 0 as 1/gamma\n     (gamma = internal relaxation rate gam*k, relative to blanket rates ~1).
 K2  No optimum (passive reader, 100 driven systems, kappa scanned 0.01-100, fast internal relaxation):
     I(mu;eta) increases monotonically, the mean single-state F_v decreases monotonically, the entropy
     production added by the reader increases monotonically; the information efficiency I(mu;eta)/sigma_mu
     is largest as kappa -> 0 (lower end of the scan). None of the four has an extremum at kappa = 1.
 K2b Finite internal speed under a drive: I(mu;eta) can peak at finite kappa (a lagged reading of s carries
     more information about eta when the flow circulates), but at kappa* > 2, never at 1.
 K3  Ensemble free energy: with the belief taken to be the internal states' own distribution, q_ens =
     S_* p_c, F[q_ens] is minimised exactly at kappa = 1 (100 systems).
 N1  Single-state FEP learning with the belief precision tied to the internal stiffness (q = N(S mu, S^2/k))
     minimises the mean F_v at kappa = 2 (fast limit), not 1.
 K4  Balanced coupling at Q = 0: for E = k_e/2 (eta - c_e s)^2 + k_m/2 (mu - c_m s)^2 + k_s s^2/2,
     kappa = k_m c_m^2 / (k_e c_e^2) exactly; kappa = 1 iff the two sides couple to s with equal stiffness.
 K5  Mirror symmetry under a drive: if the dynamics are symmetric under eta <-> mu (Q != 0), the NESS
     calibration is exactly 1, and the fixed-blanket kappa -> 1 as the blanket becomes slow (deviation ∝ eps).
 N2  Control: break the mirror symmetry (internal coupling x1.5): kappa -> receptivity ratio != 1 as the
     blanket slows.
"""
import time
import numpy as np
from scipy.linalg import solve_continuous_lyapunov as lyap

t0 = time.time()
rng = np.random.default_rng(81)
OUT = []


def log(s):
    print(s); OUT.append(s)


def check(name, ok, msg):
    log("CHECK %s : %s   %s" % (name, "OK" if ok else "FAIL", msg))
    if not ok:
        open("../results/kappa_one_mechanisms.out.txt", "w", encoding="utf-8").write("\n".join(OUT) + "\n")
        raise SystemExit("FAILED " + name)


def ness(B, D):
    return lyap(B, 2 * D)


def Qmat(B, D, Sig):
    return D - B @ Sig            # B = (Gamma - Q) Pi  ->  Q = D - B Sigma (antisymmetric part)


def ep(B, D, Sig):
    V = D @ np.linalg.inv(Sig) - B
    return np.trace(V.T @ np.linalg.inv(D) @ V @ Sig)


def mi(Sig, i, j):
    r2 = Sig[i, j]**2 / (Sig[i, i] * Sig[j, j])
    return -0.5 * np.log(1 - r2)


def driven_es():
    """random stable driven (eta, s) block with Q != 0"""
    while True:
        Bes = np.array([[rng.uniform(0.5, 2), rng.uniform(-1.5, 1.5)],
                        [rng.uniform(-2, 2), rng.uniform(0.5, 2)]])
        if np.all(np.linalg.eigvals(Bes).real > 0.1) and abs(Bes[1, 0]) > 0.3:
            Des = np.diag(rng.uniform(0.5, 1.5, 2))
            Sg = ness(Bes, Des)
            if abs(Qmat(Bes, Des, Sg)[0, 1]) > 0.05:
                return Bes, Des, Sg


def passive(Bes, Des, k, g, gam):
    """mu reads s: dmu = -gam k (mu - g s) dt + sqrt(2 gam) dW  ->  p_c = N(g s, 1/k)"""
    B = np.zeros((3, 3)); B[:2, :2] = Bes
    B[2, 2] = gam * k; B[2, 1] = -gam * k * g
    D = np.zeros((3, 3)); D[:2, :2] = Des; D[2, 2] = gam
    return B, D


def post(Sg):
    H = Sg[0, 1] / Sg[1, 1]
    Pp = 1 / (Sg[0, 0] - Sg[0, 1]**2 / Sg[1, 1])
    return H, Pp


# ---------------- K1: replica in the fast-internal limit ----------------
GAMS = np.array([10., 100., 1000., 10000.])
sl = {"var": [], "mi": [], "alpha": []}; last = {"var": 0, "mi": 0, "alpha": 0}
for _ in range(50):
    Bes, Des, Sg = driven_es(); H, Pp = post(Sg)
    g = rng.uniform(0.5, 2) * rng.choice([-1, 1]); k = H**2 * Pp / g**2; S = H / g   # kappa = 1
    dv, dm, da = [], [], []
    for gam in GAMS:
        B, D = passive(Bes, Des, k, g, gam / k); X = ness(B, D)      # internal relaxation rate = gam
        dv.append(abs(S**2 * X[2, 2] - X[0, 0]) / X[0, 0])
        dm.append(abs(mi(X, 2, 1) - mi(X, 0, 1)))
        da.append(abs(X[2, 1] / X[1, 1] - g) / abs(g))
    for key, d in zip(["var", "mi", "alpha"], [dv, dm, da]):
        sl[key].append(np.polyfit(np.log(GAMS), np.log(d), 1)[0]); last[key] = max(last[key], d[-1])
ok = all(np.all(np.abs(np.array(sl[k_]) + 1) < 0.1) for k_ in sl) and max(last.values()) < 1e-3
check("K1", ok, "slopes var %.2f..%.2f, MI %.2f..%.2f, alpha %.2f..%.2f; max dev. at gamma=1e4: %.1e" % (
    min(sl["var"]), max(sl["var"]), min(sl["mi"]), max(sl["mi"]), min(sl["alpha"]), max(sl["alpha"]),
    max(last.values())))

# ---------------- K2: no optimum at kappa = 1 ----------------
KAP = np.logspace(-2, 2, 161)


def scan(Bes, Des, Sg, g, rate):
    """rate = None: fixed mobility gam = 10 (finite speed); else internal relaxation rate gam*k = rate"""
    H, Pp = post(Sg); S = H / g; ep0 = ep(Bes, Des, Sg)
    Iv, Fv, EPv = [], [], []
    for kap in KAP:
        k = kap * H**2 * Pp / g**2
        B, D = passive(Bes, Des, k, g, 10.0 if rate is None else rate / k); X = ness(B, D)
        Iv.append(mi(X, 2, 0))
        e2 = S**2 * X[2, 2] - 2 * S * H * X[2, 1] + H**2 * X[1, 1]      # <(S mu - H s)^2>
        Fv.append(0.5 * Pp * e2)
        EPv.append(ep(B, D, X) - ep0)
    return map(np.array, (Iv, Fv, EPv))


mono_I = mono_F = mono_EP = 0; kstar = []; nonmono = []; kI = []
for _ in range(100):
    Bes, Des, Sg = driven_es(); g = rng.uniform(0.5, 2)
    Iv, Fv, EPv = scan(Bes, Des, Sg, g, 1e3)                     # fast internal relaxation
    mono_I += np.all(np.diff(Iv) > -1e-9 * Iv.max()); mono_F += np.all(np.diff(Fv) < 0); mono_EP += np.all(np.diff(EPv) > 0)
    kstar.append(KAP[np.argmax(Iv / EPv)])
    Iv2, _, _ = scan(Bes, Des, Sg, g, None)                      # finite internal speed
    if (Iv2.max() - Iv2[-1]) / Iv2.max() > 1e-6:
        nonmono.append(abs(Qmat(Bes, Des, Sg)[0, 1])); kI.append(KAP[np.argmax(Iv2)])
kstar = np.array(kstar); kI = np.array(kI)
near1 = np.mean(np.abs(np.log(kstar)) < 0.1)
check("K2", mono_I == 100 and mono_F == 100 and mono_EP == 100 and near1 == 0 and kstar.max() < 0.05,
      "fast limit, monotone in kappa: I(mu;eta) %d/100, <F_v> %d/100, sigma_mu %d/100; efficiency "
      "I/sigma_mu is largest at the lower end of the scan, kappa* = %.3f..%.3f (median %.2f; near 1: %.0f%%)" % (
          mono_I, mono_F, mono_EP, kstar.min(), kstar.max(), np.median(kstar), 100 * near1))
check("K2b", len(kI) > 0 and kI.min() > 2,
      "finite speed: I(mu;eta) peaks inside the scan in %d/100 driven systems, at kappa* in [%.1f, %.1f] "
      "(lagged reading of s under circulation); never near 1" % (len(kI), kI.min(), kI.max()))
# ---------------- K3 / N1: ensemble vs single-state free energy ----------------
def kl_g(m1, v1, m2, v2):
    return 0.5 * (v1 / v2 + (m1 - m2)**2 / v2 - 1 + np.log(v2 / v1))


errK3, kN1 = 0, []
for _ in range(100):
    Bes, Des, Sg = driven_es(); H, Pp = post(Sg)
    g = rng.uniform(0.5, 2); S = H / g
    kap = np.logspace(-1, 1, 20001); k = kap * H**2 * Pp / g**2
    s0 = rng.normal()
    Fens = kl_g(S * g * s0, S**2 / k, H * s0, 1 / Pp)          # q_ens = S_* N(g s, 1/k); + const(s)
    errK3 = max(errK3, abs(kap[np.argmin(Fens)] - 1))
    errF = max(globals().get('errF', 0), np.abs(Fens - 0.5 * (1 / kap - 1 + np.log(kap))).max())   # manuscript Eq. ensF
    # N1: single-state q = N(S mu, S^2/k), averaged over the fast-limit NESS of mu
    e2 = S**2 / k                                            # <(S mu - H s)^2> with mu = g s + noise
    Fss = 0.5 * (Pp * S**2 / k + Pp * e2 - 1 + np.log(k / (S**2 * Pp)))
    kN1.append(kap[np.argmin(Fss)])
check("K3", errK3 < 1e-3 and errF < 1e-12, "argmin_kappa F[q_ens] = 1 to %.1e in 100 systems; F[q_ens] + ln p(b) = (1/kappa - 1 + ln kappa)/2 to %.1e" % (errK3, errF))
check("N1", np.all(np.abs(np.array(kN1) - 2) < 1e-3), "single-state, tied precision: argmin kappa = %.4f..%.4f" % (
    min(kN1), max(kN1)))

# ---------------- K4: balanced coupling at Q = 0 ----------------
errK4 = 0
for _ in range(100):
    ke, km, ks = rng.uniform(0.5, 3, 3); ce, cm = rng.uniform(0.3, 2, 2) * rng.choice([-1, 1], 2)
    Hm = np.array([[ke, -ke * ce, 0], [-ke * ce, ks + ke * ce**2 + km * cm**2, -km * cm], [0, -km * cm, km]])
    Gm = np.diag(rng.uniform(0.5, 2, 3)); B = Gm @ Hm; D = Gm
    X = ness(B, D)
    H, Pp = post(X[:2, :2])
    gfix, Pc = -B[2, 1] / B[2, 2], B[2, 2] / D[2, 2]
    kap = Pc * gfix**2 / (H**2 * Pp)
    errK4 = max(errK4, abs(kap - km * cm**2 / (ke * ce**2)) / kap)
    assert np.abs(Qmat(B, D, X)).max() < 1e-10                      # equilibrium
check("K4", errK4 < 1e-10, "kappa = k_m c_m^2/(k_e c_e^2) to %.1e (100 equilibrium systems)" % errK4)

# ---------------- K5 / N2: mirror symmetry under a drive ----------------
def mirror(eps, asym=1.0):
    bee, bes, bse, bss = 1.0, -0.8, 1.4, 1.0           # nonreciprocal eta-s coupling -> Q != 0
    B = np.array([[bee, bes, 0], [bse * eps, bss * eps, bse * eps * asym], [0, bes * asym, bee]])
    D = np.diag([1.0, eps, 1.0])
    return B, D


def kappas(B, D):
    X = ness(B, D)
    H, Pp = post(X[:2, :2])
    gfix, Pc = -B[2, 1] / B[2, 2], B[2, 2] / D[2, 2]
    k_fix = Pc * gfix**2 / (H**2 * Pp)
    a = X[2, 1] / X[1, 1]; Pm = 1 / (X[2, 2] - X[2, 1]**2 / X[1, 1])    # NESS conditional of mu
    k_ness = Pm * a**2 / (H**2 * Pp)
    return k_fix, k_ness, X


EPS = np.array([0.01, 0.003, 0.001, 0.0003])
dev, kn = [], []
for e in EPS:
    B, D = mirror(e); kf, kn_, X = kappas(B, D)
    dev.append(abs(kf - 1)); kn.append(abs(kn_ - 1))
Qm = np.abs(Qmat(*mirror(0.1), ness(*mirror(0.1)))).max()
slK5 = np.polyfit(np.log(EPS[1:]), np.log(dev[1:]), 1)[0]
Bm, Dm = mirror(EPS[-1]); epT = ep(Bm, Dm, ness(Bm, Dm)) / EPS[-1]     # entropy per blanket time
check("K5", max(kn) < 1e-10 and abs(slK5 - 1) < 0.1 and dev[-1] < 1e-2 and Qm > 0.05 and epT > 5,
      "|Q| = %.2f; entropy per blanket relaxation time at smallest eps %.1f; NESS calibration - 1 = %.1e; fixed-b kappa - 1 by eps %s: %s (slope %.2f)" % (
          Qm, epT, max(kn), EPS, np.array2string(np.array(dev), precision=4), slK5))
B, D = mirror(EPS[-1], asym=1.5); kfN2, _, _ = kappas(B, D)
check("N2", abs(kfN2 - 1) > 0.3, "asymmetric internal coupling, slow blanket: kappa = %.3f" % kfN2)

log("ALL CHECKS PASSED (%.0f s)" % (time.time() - t0))
open("../results/kappa_one_mechanisms.out.txt", "w", encoding="utf-8").write("\n".join(OUT) + "\n")
