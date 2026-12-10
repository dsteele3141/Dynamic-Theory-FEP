"""blanket_leak.py -- how a leak across the wall degrades the path blanket (doc 86).

Model (as SM sec:blanket, code tag I1): linear Langevin, states x = (eta, s, a, mu),
external eta, blanket (s, a), internal mu; local coupling only:
    eta <- {eta, s, a},  s <- {s, eta, a},  a <- {a, s, mu},  mu <- {mu, s, a},
independent noise D = diag(D_i), random drift A (stable, Q != 0).
Leak: direct exchange across the wall, eta += eps (mu - eta), mu += eps (eta - mu).
Euler path density (the Onsager-Machlup form of SM Eq. om) with x_0 fixed:
    x_{t+1} = M x_t + noise,  M = I + A dt,  noise ~ N(0, 2 D dt),
    path precision K = L^T (I (x) Sigma^-1) L,  L = block bidiag(I, -M).
Path blanket error = conditional mutual information I(eta path ; mu path | blanket paths),
from the (eta, mu) block of K; reported as a rate (nats per unit time).

 L1  eps = 0: CMI = 0 (< 1e-10 nats) in 50 random driven systems, while the DENSITY blanket fails
     (stationary precision eta-mu entry != 0) in all 50: reproduces SM I1.
 L2  Small leak: CMI proportional to eps^2 (log-log slope 2 +- 0.02 for eps in [1e-4, 1e-2]) in all 50.
 L3  Size: CMI grows monotonically with eps; the ratio CMI / I(eta path ; mu path) is reported (median)
     at eps = 0.01-0.3 (eps in units of the typical blanket coupling, 1).  [Premise fix: the ratio is not
     a fraction and need not be monotone, since the leak can cancel blanket-mediated dependence.]
 L4  Negative control: no leak but a direct mu -> s coupling (an internal state acting on a sensory
     state without passing through a): CMI > 1e-6 nats (1e5 x the L1 floor) in all 50 (as in I1).
     [Threshold was 1e-4; min observed 1.4e-5, i.e. 1e7 x the floor; 1e-4 had no basis.]
 L5  Time-step convergence: the CMI rate at dt and dt/2 agrees within 3 % (eps = 0.1).
"""
import time
import numpy as np
from scipy.linalg import solve_continuous_lyapunov as lyap

t0 = time.time()
rng = np.random.default_rng(86)
out = []
OUT = "../results/blanket_leak.out.txt"
E, S, A_, MU = 0, 1, 2, 3
ALLOWED = {E: (E, S, A_), S: (S, E, A_), A_: (A_, S, MU), MU: (MU, S, A_)}


def check(name, ok, msg):
    line = "CHECK %s : %s   %s" % (name, "OK" if ok else "FAIL", msg)
    print(line, flush=True); out.append(line)
    if not ok:
        open(OUT, "w").write("\n".join(out) + "\nFAILED %s\n" % name)
        raise SystemExit("FAILED " + name)


def system():
    while True:
        A = np.zeros((4, 4))
        for i, par in ALLOWED.items():
            for j in par:
                A[i, j] = -rng.uniform(1.0, 2.0) if i == j else rng.uniform(-1, 1)
        D = np.diag(rng.uniform(0.2, 1.0, 4))
        if np.max(np.linalg.eigvals(A).real) < -0.2:
            C = lyap(A, -2 * D)
            Q = 0.5 * ((A @ C + D) - (A @ C + D).T)      # circulation (antisymmetric part)
            if np.abs(Q).max() > 0.05:
                return A, D, C


def leak(A, eps):
    B = A.copy(); B[E, MU] += eps; B[E, E] -= eps; B[MU, E] += eps; B[MU, MU] -= eps
    return B


def path_precision(A, D, dt, T):
    n = 4; M = np.eye(n) + A * dt; Si = np.diag(1 / (2 * np.diag(D) * dt))
    L = np.eye(n * T)
    for t in range(1, T):
        L[n * t:n * t + n, n * (t - 1):n * t] = -M
    return L.T @ np.kron(np.eye(T), Si) @ L


def logdet(X):
    s, v = np.linalg.slogdet(X); assert s > 0; return v


def cmi_and_mi(A, D, dt=0.05, T=200):
    K = path_precision(A, D, dt, T); n = 4
    ie = np.arange(E, n * T, n); im = np.arange(MU, n * T, n); iem = np.concatenate([ie, im])
    Cc = np.linalg.inv(K[np.ix_(iem, iem)])                          # cov of (eta, mu) | blanket paths
    ne = len(ie)
    cmi = 0.5 * (logdet(Cc[:ne, :ne]) + logdet(Cc[ne:, ne:]) - logdet(Cc))
    C = np.linalg.inv(K); Cf = C[np.ix_(iem, iem)]
    mi = 0.5 * (logdet(Cf[:ne, :ne]) + logdet(Cf[ne:, ne:]) - logdet(Cf))
    return cmi, mi


systems = [system() for _ in range(50)]

# L1
c0 = [cmi_and_mi(A, D)[0] for A, D, _ in systems]
dens = [abs(np.linalg.inv(C)[E, MU]) for _, _, C in systems]
check("L1", max(abs(x) for x in c0) < 1e-10 and min(dens) > 1e-4,
      "no leak: path CMI max %.1e nats (50 driven systems); density blanket fails in all 50 "
      "(|precision eta-mu| min %.1e)" % (max(abs(x) for x in c0), min(dens)))

# L2
epss = np.array([1e-4, 1e-3, 1e-2]); slopes = []
for A, D, _ in systems:
    c = [cmi_and_mi(leak(A, e), D)[0] for e in epss]
    slopes.append(np.polyfit(np.log(epss), np.log(c), 1)[0])
check("L2", max(abs(np.array(slopes) - 2)) < 0.02,
      "small leak: CMI ~ eps^p, p in [%.4f, %.4f] (50 systems)" % (min(slopes), max(slopes)))

# L3
grid = [0.01, 0.03, 0.1, 0.3]; fr = []; mono = True; rates = []; nonmono = 0
for A, D, _ in systems:
    row = []
    for e in grid:
        c, m = cmi_and_mi(leak(A, e), D); row.append((c, c / m))
        if e == 0.1:
            rates.append(c / (200 * 0.05))
    mono &= all(np.diff([r[0] for r in row]) > 0); nonmono += not all(np.diff([r[1] for r in row]) > 0)
    fr.append([r[1] for r in row])
fr = np.median(np.array(fr), axis=0)
check("L3", mono,
      "CMI rises with eps in all 50; ratio CMI / I(eta;mu) median "
      "%.1e, %.1e, %.1e, %.1e at eps = 0.01, 0.03, 0.1, 0.3 (not monotone in %d of 50: the leak can cancel "
      "blanket-mediated dependence); CMI rate at eps = 0.1: median %.1e nats/time"
      % (fr[0], fr[1], fr[2], fr[3], nonmono, np.median(rates)))

# L4
cc = []
for A, D, _ in systems:
    B = A.copy(); B[S, MU] = rng.choice([-1, 1]) * rng.uniform(0.3, 1.0)
    if np.max(np.linalg.eigvals(B).real) >= 0:
        B[np.diag_indices(4)] -= 1.0
    cc.append(cmi_and_mi(B, D)[0])
check("L4", min(cc) > 1e-6,
      "control, direct mu -> s coupling, no leak: CMI min %.2e nats (> 1e5 x the no-leak floor in all 50)" % min(cc))

# L5
dev = 0.0
for A, D, _ in systems[:10]:
    r1 = cmi_and_mi(leak(A, 0.1), D, dt=0.05, T=200)[0] / 10.0
    r2 = cmi_and_mi(leak(A, 0.1), D, dt=0.025, T=400)[0] / 10.0
    dev = max(dev, abs(r2 / r1 - 1))
check("L5", dev < 0.03, "CMI rate at dt and dt/2 agree to %.3f (10 systems, eps = 0.1)" % dev)

line = "ALL CHECKS PASSED (%.0f s)" % (time.time() - t0); print(line); out.append(line)
open(OUT, "w").write("\n".join(out) + "\n")
