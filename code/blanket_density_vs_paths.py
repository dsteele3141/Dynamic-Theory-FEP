"""Assertion-driven checks for 04_docs/15_particular_partition_DT.md.

Run:  /usr/bin/python3 blanket_density_vs_paths.py > ../results/blanket_density_vs_paths.out.txt

Setting: linear SDE dx = -B x dt + sqrt(2 Gam) dW on x = (eta, s, a, mu)
(external, sensory, active, internal), one scalar each.
'Local' (nearest-neighbour) coupling, as a local field theory gives on a spatial shell:
    eta <- (eta, s)      s <- (s, eta, a)      a <- (a, s, mu)      mu <- (mu, a)
Gam diagonal: independent local noise (local thermal baths).

D1  DENSITY blanket generically FAILS: with generic local coupling, the stationary precision
    has Pi[mu, eta] != 0 (internal and external not conditionally independent given the
    blanket at equal times). This is the Aguilera et al. (2022) point.
D2  ...and it is the circulation that breaks it: with Q = 0 (B = Gam Pi, Pi tridiagonal)
    the density blanket holds exactly.
D3  Identity behind D1/D2: if Pi has a blanket (Pi[mu,eta] = 0), Gam is diagonal and Q is
    local, then B[mu,eta] = -Q[mu,a] Pi[a,eta]  (B = (Gam - Q) Pi). So a density blanket and
    local coupling coexist only when the internal-active circulation Q[mu,a] (or the
    active-external precision Pi[a,eta]) vanishes. Checked to be non-vacuous.
P1  PATH blanket HOLDS EXACTLY for the same generic local coupling: given the whole paths
    of (s, a), the internal path and external path are conditionally independent
    (deterministic start).
P2  Negative control: add a direct internal -> sensory coupling (s <- mu); the path blanket
    then fails.
P3  From a stationary (random) start, the only path-level dependence comes from the initial
    condition, and it decays along the path (mixing).
"""
import numpy as np
from scipy.linalg import solve_continuous_lyapunov

rng = np.random.default_rng(20261003)
ETA, S, A, MU = 0, 1, 2, 3
LOCAL = np.array([[1, 1, 0, 0],
                  [1, 1, 1, 0],
                  [0, 1, 1, 1],
                  [0, 0, 1, 1]], dtype=bool)


def random_local_B(mask=LOCAL):
    while True:
        B = rng.normal(size=(4, 4)) * mask
        B[np.diag_indices(4)] = np.abs(B[np.diag_indices(4)]) + 2.5
        if np.linalg.eigvals(B).real.min() > 0.3:
            return B


def stationary_precision(B, Gam):
    return np.linalg.inv(solve_continuous_lyapunov(B, 2 * Gam))


# D1 ------------------------------------------------------------------------------
fails = 0
for _ in range(200):
    B = random_local_B()
    Gam = np.diag(rng.uniform(0.5, 2.0, 4))
    if abs(stationary_precision(B, Gam)[MU, ETA]) > 1e-6:
        fails += 1
assert fails >= 190, f"D1 failed: density blanket held in {200 - fails}/200 generic cases"
print(f"CHECK D1 generic local coupling: density blanket fails in {fails}/200 random systems: OK")

# D2 ------------------------------------------------------------------------------
for _ in range(50):
    Pi = np.diag(rng.uniform(1.0, 3.0, 4))
    for i in range(3):
        Pi[i, i + 1] = Pi[i + 1, i] = rng.uniform(-0.4, 0.4)       # tridiagonal = local
    Gam = np.diag(rng.uniform(0.5, 2.0, 4))
    B = Gam @ Pi                                                      # Q = 0, gradient flow
    assert np.all(np.abs(B[~LOCAL]) < 1e-12), "D2 setup: gradient flow not local"
    assert abs(stationary_precision(B, Gam)[MU, ETA]) < 1e-9, "D2 failed"
print("CHECK D2 Q = 0 (gradient flow): local coupling gives an exact density blanket: OK")

# D3 ------------------------------------------------------------------------------
nonzero = 0
for _ in range(50):
    while True:                                   # SPD precision with ONLY Pi[mu,eta] = 0
        R = rng.normal(size=(4, 4))
        Pi = R @ R.T + 4 * np.eye(4)
        Pi[MU, ETA] = Pi[ETA, MU] = 0.0
        if np.linalg.eigvalsh(Pi).min() > 0.2:
            break
    Gam = np.diag(rng.uniform(0.5, 2.0, 4))
    W = rng.normal(size=(4, 4)) * LOCAL
    Q = W - W.T
    B = (Gam - Q) @ Pi
    assert abs(B[MU, ETA] - (-Q[MU, A] * Pi[A, ETA])) < 1e-12, "D3 identity failed"
    if abs(B[MU, ETA]) > 1e-3:
        nonzero += 1
assert nonzero >= 45, f"D3 vacuous: B[mu,eta] nonzero in only {nonzero}/50"
print(f"CHECK D3 with a density blanket: B[mu,eta] = -Q[mu,a] Pi[a,eta], nonzero in {nonzero}/50 "
      "(circulation between internal and active states makes coupling non-local): OK")


# Path-level checks -----------------------------------------------------------------
def path_cov(B, Gam, T, dt, x0_cov=None):
    """Covariance of the stacked Euler path (x_1..x_T), optionally with random x_0."""
    M = np.eye(4) - B * dt
    L = np.sqrt(2 * dt) * np.linalg.cholesky(Gam)
    n_noise = 4 * T + (4 if x0_cov is not None else 0)
    G = np.zeros((4 * T, n_noise))
    off = 4 if x0_cov is not None else 0
    prev = np.zeros((4, n_noise))
    if x0_cov is not None:
        prev[:, :4] = np.linalg.cholesky(x0_cov)
    for t in range(T):
        cur = M @ prev
        cur[:, off + 4 * t: off + 4 * t + 4] += L
        G[4 * t: 4 * t + 4] = cur
        prev = cur
    return G @ G.T


def cond_cross(C, T, which=None):
    idx = lambda comp: [4 * t + comp for t in range(T)]
    blanket = idx(S) + idx(A)
    ext, inn = idx(ETA), idx(MU)
    keep = ext + inn
    Ckk = C[np.ix_(keep, keep)]
    Ckb = C[np.ix_(keep, blanket)]
    Cbb = C[np.ix_(blanket, blanket)]
    cond = Ckk - Ckb @ np.linalg.solve(Cbb, Ckb.T)
    sd = np.sqrt(np.diag(cond))
    corr = cond / np.outer(sd, sd)
    return corr[:T, T:]                       # conditional corr(eta_t, mu_t')


T, dt = 8, 0.1
for _ in range(20):
    B = random_local_B()
    Gam = np.diag(rng.uniform(0.5, 2.0, 4))
    # P1
    cc = cond_cross(path_cov(B, Gam, T, dt), T)
    assert np.abs(cc).max() < 1e-8, f"P1 failed: max conditional corr {np.abs(cc).max()}"
    # P2
    mask2 = LOCAL.copy(); mask2[S, MU] = True
    B2 = random_local_B(mask2)
    B2[S, MU] = np.sign(B2[S, MU] or 1.0) * max(abs(B2[S, MU]), 0.5)   # non-negligible coupling
    if np.linalg.eigvals(B2).real.min() <= 0.3:
        continue
    cc2 = cond_cross(path_cov(B2, Gam, T, dt), T)
    assert np.abs(cc2).max() > 1e-5, "P2 failed: path blanket survived internal->sensory coupling"  # >1000x P1 tolerance
print("CHECK P1 generic local coupling: internal and external PATHS conditionally independent "
      "given blanket paths (20 systems): OK")
print("CHECK P2 negative control: internal -> sensory coupling breaks the path blanket: OK")

# P3
T3, dt3 = 40, 0.25
decays = 0
for _ in range(10):
    B = random_local_B()
    Gam = np.diag(rng.uniform(0.5, 2.0, 4))
    Sig0 = solve_continuous_lyapunov(B, 2 * Gam)
    cc = cond_cross(path_cov(B, Gam, T3, dt3, x0_cov=Sig0), T3)
    early, late = abs(cc[0, 0]), abs(cc[-1, -1])
    if early > 1e-4 and late < 0.1 * early:
        decays += 1
assert decays >= 9, f"P3 failed: decay in only {decays}/10"
print(f"CHECK P3 stationary start: initial-condition dependence decays along the path ({decays}/10): OK")

print("ALL CHECKS PASSED")
