"""When is the FEP's variational free energy the Gibbs free energy?  (recovery-spine.md, step 3)

Run:  /usr/bin/python3 gibbs_identification.py > ../results/gibbs_identification.out.txt

Setting. Overdamped Langevin dynamics with PHYSICAL energy E(x) = 1/2 x^T H x, mobility Gamma,
temperature kT:   dx = -(Gamma H + K) x dt + sqrt(2 kT Gamma) dW,
K = non-conservative drive (K = 0: no drive). Linear, so the steady state p_ss = N(0, Sigma) is exact
(Lyapunov: A Sigma + Sigma A^T = 2 kT Gamma, A = Gamma H + K). Helmholtz form:
f = -A x = (Q - kT Gamma) grad(I), I = -ln p_ss (surprisal), Q = kT Gamma - A Sigma antisymmetric.

FEP free energy of a trial density q:   F[q] = E_q[I] - H[q]            (nats)
Gibbs functional (physical energy):      G[q] = E_q[E] - kT H[q]         (energy units)
Exact identity (definition of Delta):    kT F[q] = G[q] - F_eq + kT E_q[Delta],
                                         Delta = ln(p_eq / p_ss),  p_eq = exp(-E/kT)/Z,  F_eq = -kT ln Z.
So kT F = G - F_eq (the Postscript's identity, exact, with offset F_eq) iff Delta is constant on supp q.

C1  Q = 0 (K = 0): Q computed from the Helmholtz decomposition is 0, Delta is constant, and
    kT F[q] = G[q] - F_eq = kT KL(q || p_eq) for 200 random Gaussian q, at two temperatures.
C2  General drive (K random, non-reciprocal): Q != 0, entropy production > 0, Sigma != kT H^-1, and
    kT F[q] - (G[q] - F_eq) VARIES with q (negative control for the Gibbs identity); it equals
    kT E_q[Delta] exactly.
C3  Boltzmann-preserving circulation (K = -Q0 H, Q0 antisymmetric): entropy production > 0, yet
    Sigma = kT H^-1, Delta constant, and kT F = G - F_eq exactly: far from equilibrium, still Gibbs.
C4  Correspondence: drive eps*K. The Gibbs defect (spread of Delta, ||Sigma^-1 - H/kT||) -> 0
    linearly in eps, and entropy production -> 0 quadratically.
C5  Lyapunov function. Under the exact Gaussian Fokker-Planck flow, F[q_t] = KL(q_t || p_ss) decreases
    monotonically in all three cases. In C2, KL(q_t || p_eq) (the Gibbs excess) is NOT monotone:
    starting at q = p_eq it rises from 0 (negative control): with Q != 0 the operative free energy is
    the non-equilibrium (Hatano-Sasa / Esposito-Van den Broeck) one, and Gibbs is its Q -> 0 limit.
C6  Blanket surprisal is a clamped free energy. Partition x = (eta, b). For case 1 and case 3,
    min_q F[q(eta), b] = I(b) (Gibbs variational principle; minimiser p(eta|b)), and
    kT I(b) = F_clamp(b) - F_eq + const, F_clamp(b) = -kT ln Int exp(-E(eta, b)/kT) d eta:
    the FEP's surprise is the physical work-relevant free energy of holding the blanket at b.
    Case 2: the same relation fails (negative control).
"""
import numpy as np
from scipy.linalg import solve_continuous_lyapunov, expm
import os

rng = np.random.default_rng(20261108)
n = 3
OUT = []


def log(s):
    print(s)
    OUT.append(s)


def spd(n, lo=0.5):
    M = rng.normal(size=(n, n))
    return M @ M.T + lo * np.eye(n)


def antisym(n, scale=1.0):
    M = rng.normal(size=(n, n)) * scale
    return M - M.T


def steady(A, Gam, kT):
    """Stationary covariance of dx = -A x dt + sqrt(2 kT Gam) dW."""
    return solve_continuous_lyapunov(A, 2 * kT * Gam)


def helmholtz_Q(A, Sig, Gam, kT):
    """f = -A x = (Q - Gam) grad I with grad I = Sig^-1 x  =>  Q = Gam - A Sig (kT units: Gam -> kT Gam)."""
    return kT * Gam - A @ Sig  # antisymmetric by the Lyapunov equation


def ent_prod(Q, Gam, Sig, kT):
    """sigma = tr(Q^T (kT Gam)^-1 Q Sig^-1) (P4 of fep_path_recovery, kT-scaled)."""
    return np.trace(Q.T @ np.linalg.inv(kT * Gam) @ Q @ np.linalg.inv(Sig))


def E_quad(M, m, S):  # E_q[1/2 x^T M x] for q = N(m, S)
    return 0.5 * (np.trace(M @ S) + m @ M @ m)


def H_gauss(S):
    return 0.5 * np.log(np.linalg.det(2 * np.pi * np.e * S))


def F_fep(m, S, Sig):  # E_q[-ln N(0,Sig)] - H[q]
    Si = np.linalg.inv(Sig)
    return E_quad(Si, m, S) + 0.5 * np.log(np.linalg.det(2 * np.pi * Sig)) - H_gauss(S)


def G_gibbs(m, S, H, kT):
    return E_quad(H, m, S) - kT * H_gauss(S)


def F_eq(H, kT):  # -kT ln Int exp(-x^T H x /(2kT))
    return -kT * 0.5 * np.log(np.linalg.det(2 * np.pi * kT * np.linalg.inv(H)))


def kl_gauss(m, S, Sig):  # KL(N(m,S) || N(0,Sig))
    Si = np.linalg.inv(Sig)
    k = len(m)
    return 0.5 * (np.trace(Si @ S) + m @ Si @ m - k + np.log(np.linalg.det(Sig) / np.linalg.det(S)))


def rand_q():
    return rng.normal(size=n) * 1.5, spd(n, 0.2) * 0.5


def gibbs_defect(H, Sig, kT, nq=200):
    """Values of kT F - (G - F_eq) over random q, and the E_q[Delta] prediction."""
    d, pred = [], []
    Si = np.linalg.inv(Sig)
    c = 0.5 * np.log(np.linalg.det(Sig) / np.linalg.det(kT * np.linalg.inv(H)))  # const part of Delta
    for _ in range(nq):
        m, S = rand_q()
        d.append(kT * F_fep(m, S, Sig) - (G_gibbs(m, S, H, kT) - F_eq(H, kT)))
        # Delta(x) = ln p_eq - ln p_ss = 1/2 x^T (Si - H/kT) x + c
        pred.append(kT * (E_quad(Si - H / kT, m, S) + c))
    return np.array(d), np.array(pred)


H = spd(n)
Gam = spd(n)

# ---------------- C1: Q = 0 ----------------
ok1 = []
for kT in (1.0, 2.7):
    A = Gam @ H
    Sig = steady(A, Gam, kT)
    Q = helmholtz_Q(A, Sig, Gam, kT)
    d, _ = gibbs_defect(H, Sig, kT)
    kls = []
    for _ in range(50):
        m, S = rand_q()
        kls.append(abs(kT * F_fep(m, S, Sig) - kT * kl_gauss(m, S, kT * np.linalg.inv(H))))
    ok1.append((np.abs(Q).max(), np.abs(Sig - kT * np.linalg.inv(H)).max(), np.abs(d).max(), max(kls)))
    assert np.abs(Q).max() < 1e-10 and np.abs(d).max() < 1e-9 and max(kls) < 1e-9
log("CHECK C1 Q = 0: |Q| max %.1e / %.1e, Sigma = kT H^-1 (err %.1e), kT F - (G - F_eq) max %.1e "
    "over 200 q at kT = 1 and 2.7, kT F = kT KL(q||p_eq) (err %.1e): OK"
    % (ok1[0][0], ok1[1][0], max(o[1] for o in ok1), max(o[2] for o in ok1), max(o[3] for o in ok1)))

# ---------------- C2: general drive ----------------
kT = 1.3
K = rng.normal(size=(n, n))  # generic non-reciprocal drive, scaled to keep the NESS stable
K *= 0.5 * np.linalg.eigvals(Gam @ H).real.min() / np.abs(np.linalg.eigvals(K)).max()
A2 = Gam @ H + K
assert np.all(np.linalg.eigvals(A2).real > 0), "drive must leave the steady state stable"
Sig2 = steady(A2, Gam, kT)
Q2 = helmholtz_Q(A2, Sig2, Gam, kT)
s2 = ent_prod(Q2, Gam, Sig2, kT)
d2, p2 = gibbs_defect(H, Sig2, kT)
assert np.abs(Q2 + Q2.T).max() < 1e-10, "Q must be antisymmetric"
assert np.abs(Q2).max() > 1e-2 and s2 > 1e-3
assert np.abs(Sig2 - kT * np.linalg.inv(H)).max() > 1e-2
assert d2.std() > 1e-2, "negative control: Gibbs identity must FAIL for a generic drive"
assert np.abs(d2 - p2).max() < 1e-9
log("CHECK C2 general drive: Q antisymmetric (err %.1e), |Q| = %.2f, sigma = %.3f, Sigma != kT H^-1 "
    "(diff %.2f); kT F - (G - F_eq) varies over q (sd %.3f, range %.2f..%.2f) = kT E_q[Delta] (err %.1e): OK"
    % (np.abs(Q2 + Q2.T).max(), np.abs(Q2).max(), s2, np.abs(Sig2 - kT * np.linalg.inv(H)).max(),
       d2.std(), d2.min(), d2.max(), np.abs(d2 - p2).max()))

# ---------------- C3: Boltzmann-preserving circulation ----------------
Q0 = antisym(n)
A3 = (Gam - Q0) @ H  # f = (Q0 - Gam) grad(E): circulation along iso-energy surfaces
Sig3 = steady(A3, Gam, kT)
Q3 = helmholtz_Q(A3, Sig3, Gam, kT)
s3 = ent_prod(Q3, Gam, Sig3, kT)
d3, _ = gibbs_defect(H, Sig3, kT)
assert np.abs(Sig3 - kT * np.linalg.inv(H)).max() < 1e-9
assert s3 > 1e-3 and np.abs(Q3 - kT * Q0).max() < 1e-9
assert np.abs(d3).max() < 1e-9
log("CHECK C3 Boltzmann-preserving circulation: sigma = %.3f > 0, Q = kT Q0 (err %.1e), Sigma = kT H^-1 "
    "(err %.1e), kT F - (G - F_eq) max %.1e: Gibbs exact far from equilibrium: OK"
    % (s3, np.abs(Q3 - kT * Q0).max(), np.abs(Sig3 - kT * np.linalg.inv(H)).max(), np.abs(d3).max()))

# ---------------- C4: correspondence eps -> 0 ----------------
rows = []
for eps in (1e-1, 1e-2, 1e-3):
    A = Gam @ H + eps * K
    Sig = steady(A, Gam, kT)
    defect = np.abs(np.linalg.inv(Sig) - H / kT).max()
    sig = ent_prod(helmholtz_Q(A, Sig, Gam, kT), Gam, Sig, kT)
    rows.append((eps, defect, sig))
r_def = [rows[i][1] / rows[i + 1][1] for i in range(2)]
r_sig = [rows[i][2] / rows[i + 1][2] for i in range(2)]
assert all(8 < r < 12 for r in r_def), r_def      # linear
assert all(80 < r < 120 for r in r_sig), r_sig    # quadratic
log("CHECK C4 correspondence: " + "; ".join("eps=%.0e: Gibbs defect %.2e, sigma %.2e" % r for r in rows)
    + " (defect ~ eps, sigma ~ eps^2): OK")

# ---------------- C5: Lyapunov functions ----------------
def flow(A, m0, S0, kT, ts):
    """Exact moments of the Gaussian Fokker-Planck solution."""
    Sinf = steady(A, Gam, kT)
    out = []
    for t in ts:
        P = expm(-A * t)
        out.append((P @ m0, Sinf + P @ (S0 - Sinf) @ P.T))
    return out

ts = np.linspace(0, 6, 301)
mono = []
for name, A in (("C1", Gam @ H), ("C2", A2), ("C3", A3)):
    Sig = steady(A, Gam, kT)
    for _ in range(20):
        m0, S0 = rand_q()
        Fs = np.array([F_fep(m, S, Sig) for m, S in flow(A, m0, S0, kT, ts)])
        kls = np.array([kl_gauss(m, S, Sig) for m, S in flow(A, m0, S0, kT, ts)])
        assert np.abs(Fs - kls).max() < 1e-9          # F[q] = KL(q || p_ss)
        assert np.all(np.diff(Fs) <= 1e-12), name     # monotone decrease
        mono.append(Fs[0] - Fs[-1])
# negative control: Gibbs excess from q0 = p_eq under the generic drive
Peq = kT * np.linalg.inv(H)
g = np.array([kl_gauss(m, S, Peq) for m, S in flow(A2, np.zeros(n), Peq, kT, ts)])
assert g[0] < 1e-12 and g.max() > 1e-2
log("CHECK C5 Lyapunov: F[q_t] = KL(q_t||p_ss) decreases monotonically (60 trajectories, 3 cases); "
    "C2 Gibbs excess KL(q_t||p_eq) from q0 = p_eq rises 0 -> %.3f (not a Lyapunov function when Delta "
    "is not constant): OK" % g.max())

# ---------------- C6: blanket surprisal = clamped free energy ----------------
def clamp_check(Sig, H, kT, nb=50):
    """eta = x[0], b = x[1:]. Returns max |kT I(b) - (F_clamp(b) - F_eq) - const| over random b,
    and the Gibbs-variational gap min_q F - I(b)."""
    Si = np.linalg.inv(Sig)
    Sbb = Sig[1:, 1:]
    errs, gaps = [], []
    for _ in range(nb):
        b = rng.normal(size=n - 1) * 1.5
        I_b = 0.5 * b @ np.linalg.inv(Sbb) @ b + 0.5 * np.log(np.linalg.det(2 * np.pi * Sbb))
        # minimiser of F[q(eta), b]: q = p_ss(eta | b) = N(mu, 1/Si[0,0])
        mu = -Si[0, 1:] @ b / Si[0, 0]
        s = 1.0 / Si[0, 0]
        x_m = np.r_[mu, b]
        Fmin = 0.5 * (Si[0, 0] * s + x_m @ Si @ x_m) + 0.5 * np.log(np.linalg.det(2 * np.pi * Sig)) \
            - 0.5 * np.log(2 * np.pi * np.e * s)
        gaps.append(Fmin - I_b)
        # physical clamped free energy of eta at fixed b
        Hb = H[1:, 1:] - np.outer(H[1:, 0], H[0, 1:]) / H[0, 0]
        Fcl = 0.5 * b @ Hb @ b - kT * 0.5 * np.log(2 * np.pi * kT / H[0, 0])
        errs.append(kT * I_b - (Fcl - F_eq(H, kT)))
    errs = np.array(errs)
    return errs.std(), np.abs(gaps).max()

e1, g1 = clamp_check(steady(Gam @ H, Gam, kT), H, kT)
e3, g3 = clamp_check(Sig3, H, kT)
e2, g2 = clamp_check(Sig2, H, kT)
assert g1 < 1e-9 and g2 < 1e-9 and g3 < 1e-9
assert e1 < 1e-9 and e3 < 1e-9 and e2 > 1e-2
log("CHECK C6 blanket surprisal: min_q F = I(b) (gap %.1e); kT I(b) = F_clamp(b) - F_eq + const "
    "(spread %.1e for Q = 0, %.1e for Boltzmann-preserving Q); generic drive spread %.3f (fails, "
    "negative control): OK" % (max(g1, g2, g3), e1, e3, e2))

log("ALL CHECKS PASSED")

res = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "gibbs_identification.out.txt")
with open(res, "w") as fh:
    fh.write("\n".join(OUT) + "\n")
