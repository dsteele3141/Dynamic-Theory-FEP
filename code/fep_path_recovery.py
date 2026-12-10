"""FEP recovery in path form from the Q != 0 sector, with the Onsager-Machlup Lagrangian (doc 46; SI S8.1).

Run:  /usr/bin/python3 fep_path_recovery.py > ../results/fep_path_recovery.out.txt

Lagrangian. For dx = f(x) dt + sqrt(2 Gamma) dW the path probability is P[x(.)] ~ exp(-A), A = int L dt,
  L(x, xdot) = 1/4 (xdot - f)^T Gamma^-1 (xdot - f) + 1/2 div f          (Onsager-Machlup, midpoint)
i.e. L is the pathwise negative log probability density per unit time. In the Q != 0 sector
f = (Q - Gamma) grad phi, p = exp(-phi). Model: doc 45 (eta, s, a, mu), with small noise eps on a and mu
so that Gamma is invertible (eps -> 0 recovers doc 45).

P0  Time-reversal of L: L(x, -xdot) - L(x, xdot) = xdot^T Gamma^-1 Q grad phi - dphi/dt, for random
    Gamma, Q, Sigma. Q enters L only as a time-odd 'vector potential' term A(x).xdot, A = Gamma^-1 Q grad phi.
    Limit Q = 0: the difference is a total derivative (detailed balance; no entropy production).
P1  Path blanket from L. (a) The quadratic form of L in z = (x, xdot) has no eta-mu cross terms
    (L = L_ext(eta, s; a) + L_int(mu, a; s)). (b) Independently: the exact precision matrix of the
    discretised path (x_1..x_N | x_0), built from the covariance recursion, has a zero eta-path / mu-path
    block: eta(.) and mu(.) are conditionally independent given the blanket path. Negative control:
    internal states driving the wall (f_s depends on mu) gives non-zero cross terms in both.
    Contrast: equal-time Cov(mu, eta | s, a) != 0 (density blanket fails; doc 15, doc 45 L6).
P2  I != 0 recovered as free-energy descent. (a) The Kalman-Bucy innovation term equals a
    P-preconditioned gradient descent on the sensory energy E(m) = (ydot - c m)^2 / (2R):
    K (ydot - c m) = -P dE/dm (sympy). (b) Over gains 0.25K..4K the stationary excess path free energy
    <KL(q || posterior)> is minimised exactly at the Kalman-Bucy gain.
P3  Action as self-maintenance: blanket (wall) entropy H(s) = 1/2 ln(2 pi e Var s) is lower with
    inference-guided action than passive; wrong-sign action raises it.
P4  Entropy production from the same path measure. sigma = tr(Q^T Gamma^-1 Q Sigma^-1) equals the
    KL rate between forward and time-reversed path measures (spectral formula; consistency); the
    blanket-only irreversibility 0 < sigma_b <= sigma (measurable from the blanket alone); both -> 0 as
    c -> 0; passive bilayer (no drive, no pumps) sigma = 0. Note: with noisy active states, the one-way
    a -> s channel alone already gives sigma > 0 (non-reciprocal coupling is a drive), so the bilayer
    control must lack the pumps, not merely leave them idle. Trade-off: lowering internal noise eps lowers the inference
    excess and raises sigma (thermodynamic cost of precise inference; doc 27).
P5  Q = 0 limit: random detailed-balance systems with sparse coupling (50/50) satisfy the density blanket
    (Q = 0 exactly; Cov(mu, eta | s, a) = 0), so at equilibrium path and density blankets coincide.
"""
import numpy as np
import sympy as sp
from scipy.linalg import solve_continuous_lyapunov
from scipy.integrate import quad

alpha, D_eta = 1.0, 1.0
lam, D_s = 1.0, 0.05
tau_a = 0.05
c0, eps0 = 2.0, 1e-2
IE, IS, IA, IM = 0, 1, 2, 3
rng = np.random.default_rng(7)


def riccati_P(c):
    if c == 0:
        return D_eta / alpha
    A = c**2 / (2 * D_s)
    return (-2 * alpha + np.sqrt(4 * alpha**2 + 8 * A * D_eta)) / (2 * A)


def system(c=c0, g=None, Kfac=1.0, eps=eps0, mu_drives_s=0.0, pumps=1.0):
    g = c if g is None else g
    P = riccati_P(c)
    K = Kfac * P * c / (2 * D_s)
    r = np.zeros(4); r[IM], r[IS] = 1.0, K               # read-out m = mu + K s
    J = np.zeros((4, 4))
    J[IE, IE] = -alpha
    J[IS, IS], J[IS, IE], J[IS, IA] = -lam, c, pumps
    J[IS, IM] += mu_drives_s                              # negative control only
    J[IA, IA] = -1 / tau_a
    J[IA] += -g / tau_a * r
    J[IM] += -(alpha + K * c) * r
    J[IM, IS] += K * lam
    J[IM, IA] += -K
    D = np.diag([D_eta, D_s, eps, eps])
    return J, D, r, P


def stationary(J, D):
    assert np.all(np.linalg.eigvals(J).real < 0)
    S = solve_continuous_lyapunov(J, -2 * D); S = (S + S.T) / 2
    Q = D + J @ S
    assert np.allclose(Q, -Q.T, atol=1e-9)
    return S, Q


def excess_F(S, r, P):
    e = -r.copy(); e[IE] += 1.0                           # eta - m
    return (e @ S @ e - P) / (2 * P)


def sigma_analytic(Q, D, S):
    return np.trace(Q.T @ np.linalg.inv(D) @ Q @ np.linalg.inv(S))


def kl_rate(J, D, idx):
    """KL rate between forward and time-reversed stationary Gaussian processes (components idx)."""
    n = len(idx)
    def integrand(th):
        w = np.tan(th)
        H = np.linalg.inv(1j * w * np.eye(4) - J)
        Sw = (H @ (2 * D) @ H.conj().T)[np.ix_(idx, idx)]
        val = np.trace(np.linalg.solve(Sw.T, Sw)).real - n
        return val / np.cos(th)**2
    v, _ = quad(integrand, -np.pi / 2, np.pi / 2, limit=400, epsabs=1e-10, epsrel=1e-8)
    return v / (4 * np.pi)


def pcov(S, i, j, b=(IS, IA)):
    b = list(b)
    return S[i, j] - S[i, b] @ np.linalg.solve(S[np.ix_(b, b)], S[b, j])


# P0 ---------------------------------------------------------------------------------------------
worst = worst0 = 0.0
for _ in range(100):
    n = 4
    X = rng.normal(size=(n, n)); G = X @ X.T + n * np.eye(n)
    Y = rng.normal(size=(n, n)); Sig = Y @ Y.T + n * np.eye(n); Pi = np.linalg.inv(Sig)
    Z = rng.normal(size=(n, n)); Q = Z - Z.T
    x, v = rng.normal(size=n), rng.normal(size=n)
    Gi = np.linalg.inv(G)
    def L(x, v, Q):
        f = (Q - G) @ Pi @ x
        return 0.25 * (v - f) @ Gi @ (v - f) + 0.5 * np.trace((Q - G) @ Pi)
    lhs = L(x, -v, Q) - L(x, v, Q)
    rhs = v @ Gi @ Q @ Pi @ x - v @ Pi @ x
    worst = max(worst, abs(lhs - rhs))
    worst0 = max(worst0, abs((L(x, -v, 0 * Q) - L(x, v, 0 * Q)) + v @ Pi @ x))
assert worst < 1e-10 and worst0 < 1e-10, "P0 failed"
pr = print
pr(f"CHECK P0 Lagrangian time-reversal: L(x,-xdot) - L(x,xdot) = xdot.Gamma^-1 Q grad(phi) - dphi/dt "
   f"(100 random systems, max err {worst:.1e}); Q = 0 -> total derivative only (max err {worst0:.1e}): OK")

# P1 ---------------------------------------------------------------------------------------------
def L_cross(J, D):
    Gi = np.linalg.inv(D)
    M = 0.25 * np.block([[J.T @ Gi @ J, -J.T @ Gi], [-Gi @ J, Gi]])   # L = z^T M z + const, z = (x, xdot)
    ext, inn = [IE, 4 + IE], [IM, 4 + IM]
    return np.max(np.abs(M[np.ix_(ext, inn)]))

def path_precision_cross(J, D, N=40, dt=0.05):
    A = np.eye(4) + J * dt; W = 2 * D * dt
    C = [np.zeros((4, 4))]                                # x_0 fixed
    for _ in range(N):
        C.append(A @ C[-1] @ A.T + W)
    big = np.zeros((4 * N, 4 * N))
    for j in range(1, N + 1):
        for k in range(1, j + 1):
            blk = np.linalg.matrix_power(A, j - k) @ C[k]
            big[4*(j-1):4*j, 4*(k-1):4*k] = blk
            big[4*(k-1):4*k, 4*(j-1):4*j] = blk.T
    Lam = np.linalg.inv(big)
    e = [4 * k + IE for k in range(N)]; m = [4 * k + IM for k in range(N)]
    return np.max(np.abs(Lam[np.ix_(e, m)])) / np.max(np.abs(Lam))

J, D, r, P = system()
S, Q = stationary(J, D)
Jc, Dc, *_ = system(mu_drives_s=0.5)
lc, lcc = L_cross(J, D), L_cross(Jc, Dc)
pp, ppc = path_precision_cross(J, D), path_precision_cross(Jc, Dc)
pc_eq = pcov(S, IM, IE)
# precision is normalised by its largest entry (~1/(2 eps dt)), so the control is small in absolute
# terms; the test is that it exceeds the blanket case by many orders of magnitude
assert lc < 1e-12 and pp < 1e-12 and lcc > 1e-3 and ppc > 1e6 * pp and abs(pc_eq) > 1e-3, \
    f"P1 failed {lc} {lcc} {pp} {ppc} {pc_eq}"
pr(f"CHECK P1 path blanket: L has no eta-mu cross terms (max {lc:.1e}); discretised path precision "
   f"eta(.)-mu(.) block {pp:.1e} (conditionally independent given blanket path); control mu -> s: "
   f"L cross {lcc:.2f}, precision {ppc:.1e}; equal-time Cov(mu, eta | s, a) = {pc_eq:.4f} != 0: OK")

# P2 ---------------------------------------------------------------------------------------------
m_, yd, c_, R_, P_ = sp.symbols("m ydot c R P", real=True)
E = (yd - c_ * m_)**2 / (2 * R_)
assert sp.simplify(P_ * c_ / R_ * (yd - c_ * m_) - (-P_ * sp.diff(E, m_))) == 0, "P2a failed"
gains = [0.25, 0.5, 0.8, 0.9, 1.0, 1.1, 1.25, 2.0, 4.0]
exc = []
for kf in gains:
    Jk, Dk, rk, Pk = system(Kfac=kf, eps=0.0)
    Sk, _ = stationary(Jk, Dk)
    exc.append(excess_F(Sk, rk, Pk))
i1 = gains.index(1.0)
assert abs(exc[i1]) < 1e-9 and all(e > 1e-4 for i, e in enumerate(exc) if i != i1), "P2b failed"
pr(f"CHECK P2 I != 0 = free-energy descent: KB innovation K(ydot - c m) = -P dE/dm (sympy); excess path "
   f"free energy vs gain " + ", ".join(f"{g}K:{e:.3f}" for g, e in zip(gains, exc)) + " (minimum 0 at KB): OK")

# P3 ---------------------------------------------------------------------------------------------
H = lambda S: 0.5 * np.log(2 * np.pi * np.e * S[IS, IS])
Hs = {}
for name, g in (("living", c0), ("passive", 0.0), ("wrong sign", -0.05 * c0)):
    Jg, Dg, *_ = system(g=g)
    Hs[name] = H(stationary(Jg, Dg)[0])
assert Hs["living"] < Hs["passive"] - 1 < Hs["wrong sign"] - 1, "P3 failed"
pr("CHECK P3 action lowers wall entropy H(s): " + ", ".join(f"{k} {v:.3f}" for k, v in Hs.items()) + ": OK")

# P4 ---------------------------------------------------------------------------------------------
sig = sigma_analytic(Q, D, S)
sig_kl = kl_rate(J, D, [0, 1, 2, 3])
sig_b = kl_rate(J, D, [IS, IA])
rows = []
for c in (1e-2, 1e-1, 1.0):
    Jx, Dx, *_ = system(c=c)
    Sx, Qx = stationary(Jx, Dx)
    rows.append((c, sigma_analytic(Qx, Dx, Sx), kl_rate(Jx, Dx, [IS, IA])))
Jb, Db, *_ = system(c=0.0, g=0.0, pumps=0.0)          # bilayer: no drive, no pumps
Sb, Qb = stationary(Jb, Db)
sig_bil = sigma_analytic(Qb, Db, Sb)
trade = []
for e in (1e-1, 3e-2, 1e-2):
    Je, De, re, Pe = system(eps=e)
    Se, Qe = stationary(Je, De)
    trade.append((e, excess_F(Se, re, Pe), sigma_analytic(Qe, De, Se)))
ok = (abs(sig_kl / sig - 1) < 1e-3 and 0 < sig_b <= sig and abs(sig_bil) < 1e-12
      and all(np.diff([x[1] for x in rows]) > 0) and all(np.diff([x[2] for x in rows]) > 0)
      and rows[0][1] < 1e-2 * rows[-1][1]
      and all(np.diff([t[1] for t in trade]) < 0) and all(np.diff([t[2] for t in trade]) > 0))
assert ok, f"P4 failed {sig} {sig_kl} {sig_b} {sig_bil} {rows} {trade}"
pr(f"CHECK P4 entropy production: sigma = tr(Q^T G^-1 Q Sigma^-1) = {sig:.2f} = path KL rate {sig_kl:.2f}; "
   f"blanket-only {sig_b:.2f} <= sigma; c -> 0: " + "; ".join(f"c={c:g}: {s:.2e}, {sb:.2e}" for c, s, sb in rows)
   + f"; bilayer {sig_bil:.0e}; noise trade-off " + "; ".join(f"eps={e:g}: excess F {x:.4f}, sigma {s:.1f}"
   for e, x, s in trade) + ": OK")

# P5 ---------------------------------------------------------------------------------------------
worst = 0.0
for _ in range(50):
    B = rng.normal(size=(4, 4)); Pi = B @ B.T + 4 * np.eye(4)
    for i, j in ((IE, IM), (IS, IM), (IA, IE)):          # sparse coupling at equilibrium
        Pi[i, j] = Pi[j, i] = 0.0
    Pi += 4 * np.eye(4)
    G = np.diag(rng.uniform(0.5, 2, 4))
    Jq = -G @ Pi
    Sq, Qq = stationary(Jq, G)
    assert np.max(np.abs(Qq)) < 1e-9
    worst = max(worst, abs(pcov(Sq, IM, IE)))
assert worst < 1e-10, "P5 failed"
pr(f"CHECK P5 Q = 0: 50/50 random detailed-balance systems with sparse coupling have Q = 0 and "
   f"Cov(mu, eta | s, a) = 0 (max {worst:.1e}): density and path blankets coincide: OK")

print("ALL CHECKS PASSED")
