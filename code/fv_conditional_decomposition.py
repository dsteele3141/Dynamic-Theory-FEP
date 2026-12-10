#!/usr/bin/env python3
"""fv_conditional_decomposition.py -- what the fixed-blanket variational free energy is.

Answers Codex v4, major comment 2: F[q;b] = E_q[ln q(eta) - ln p_ss(eta,b)] is not
KL(q || p_ss). Checks:

  C1  F[q;b] = KL(q || p_ss(eta|b)) - ln p_ss(b)        (discrete, 200 random cases)
  C2  averaged over a blanket density r(b), with r(eta,b) = q(eta|b) r(b),
      E_r(b) F[q;b] = KL(r || p_ss) + H[r(b)]            (discrete, 200 random cases)
      i.e. the full non-equilibrium free energy of the joint density plus the blanket
      entropy, which the beliefs q do not affect.
  C3  C1 and C2 for a driven linear (Ornstein-Uhlenbeck) steady state, Q != 0,
      Gaussian q and r; closed forms against Gauss-Hermite quadrature (100 systems).
  N1  negative control: F[q;b] != KL(q || p_ss(eta|b)) unless p_ss(b) = 1
      (the blanket surprisal is strictly positive in every random case).
  N2  negative control: E_r F != KL(r || p_ss) (differs by H[r(b)] > 0).

Output: ../results/fv_conditional_decomposition.out.txt
"""
import os
import numpy as np
from scipy.linalg import solve_continuous_lyapunov

rng = np.random.default_rng(20261109)
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results",
                   "fv_conditional_decomposition.out.txt")
lines = []


def log(s):
    print(s)
    lines.append(s)


def check(name, ok, info=""):
    log("CHECK %s : %s %s" % (name, "OK" if ok else "FAIL", info))
    assert ok, name


def kl(p, q):
    return float(np.sum(p * (np.log(p) - np.log(q))))


# ---------------------------------------------------------------- C1, C2, N1, N2 (discrete)
e1 = e2 = 0.0
min_surp = min_hb = np.inf
for _ in range(200):
    ne, nb = rng.integers(2, 7), rng.integers(2, 6)
    pss = rng.random((ne, nb)) + 0.01
    pss /= pss.sum()
    pb = pss.sum(0)
    rb = rng.random(nb) + 0.01
    rb /= rb.sum()
    qcond = rng.random((ne, nb)) + 0.01
    qcond /= qcond.sum(0)
    F = np.array([np.sum(qcond[:, j] * (np.log(qcond[:, j]) - np.log(pss[:, j])))
                  for j in range(nb)])
    klc = np.array([kl(qcond[:, j], pss[:, j] / pb[j]) for j in range(nb)])
    e1 = max(e1, np.max(np.abs(F - (klc - np.log(pb)))))
    r = qcond * rb
    Hb = -np.sum(rb * np.log(rb))
    e2 = max(e2, abs(rb @ F - (kl(r.ravel(), pss.ravel()) + Hb)))
    min_surp = min(min_surp, np.min(-np.log(pb)))
    min_hb = min(min_hb, Hb)
check("C1 F[q;b] = KL(q||p_ss(.|b)) - ln p_ss(b), 200 discrete", e1 < 1e-12, "max err %.1e" % e1)
check("C2 E_r F = KL(r||p_ss) + H[r_b], 200 discrete", e2 < 1e-12, "max err %.1e" % e2)
check("N1 control: blanket surprisal > 0, so F != conditional KL", min_surp > 1e-3,
      "min -ln p(b) = %.3f" % min_surp)
check("N2 control: E_r F - KL(r||p_ss) = H[r_b] > 0", min_hb > 1e-3, "min H = %.3f" % min_hb)

# ---------------------------------------------------------------- C3 driven linear system
# state (eta, b), dx = -B x dt + sqrt(2D) dW, B = (D - Q) Pi  (Q antisymmetric, drive).
# Each side is computed by an independent route: F[q;b] from E_q of the joint log density;
# the conditional KL from the Gaussian conditioning formulas; E_r F by Gauss-Hermite
# quadrature over b; KL(r||p_ss) in closed form for two bivariate Gaussians.
xh, wh = np.polynomial.hermite_e.hermegauss(60)
wh = wh / wh.sum()


def kl_gauss(m0, C0, m1, C1):
    C1i = np.linalg.inv(C1)
    d = m1 - m0
    return 0.5 * (np.trace(C1i @ C0) + d @ C1i @ d - len(m0)
                  + np.log(np.linalg.det(C1) / np.linalg.det(C0)))


e3a = e3b = 0.0
for _ in range(100):
    L = rng.normal(size=(2, 2))
    D = L @ L.T + 0.3 * np.eye(2)
    q12 = rng.normal()
    Q = np.array([[0, q12], [-q12, 0]])
    L2 = rng.normal(size=(2, 2))
    Pi = L2 @ L2.T * 0.3 + 0.5 * np.eye(2)
    Bm = (D - Q) @ Pi
    Sig = solve_continuous_lyapunov(Bm, 2 * D)       # B Sig + Sig B' = 2D
    assert np.allclose(np.linalg.inv(Sig), Pi, atol=1e-8)  # Q leaves the precision fixed
    a, c, v = rng.normal(), rng.normal() * 0.5, rng.uniform(0.3, 1.5)
    mb, vb = rng.normal() * 0.5, rng.uniform(0.4, 1.2)
    Fb = []
    for bv in mb + np.sqrt(vb) * xh:
        m = a * bv + c
        # F = E_q ln q - E_q ln p_ss(eta,b), Gaussian p_ss with precision Pi
        Eq_lnq = -0.5 * np.log(2 * np.pi * np.e * v)
        Eq_quad = Pi[0, 0] * (v + m**2) + 2 * Pi[0, 1] * m * bv + Pi[1, 1] * bv**2
        Eq_lnp = -0.5 * Eq_quad - np.log(2 * np.pi) + 0.5 * np.log(np.linalg.det(Pi))
        F = Eq_lnq - Eq_lnp
        # conditional Gaussian p_ss(eta|b) and marginal p_ss(b)
        mc = Sig[0, 1] / Sig[1, 1] * bv
        vc = Sig[0, 0] - Sig[0, 1] ** 2 / Sig[1, 1]
        klc = 0.5 * (v / vc + (m - mc) ** 2 / vc - 1 + np.log(vc / v))
        lnpb = -0.5 * bv**2 / Sig[1, 1] - 0.5 * np.log(2 * np.pi * Sig[1, 1])
        e3a = max(e3a, abs(F - (klc - lnpb)))
        Fb.append(F)
    EF = float(np.dot(wh, Fb))
    mr = np.array([a * mb + c, mb])
    Cr = np.array([[a * a * vb + v, a * vb], [a * vb, vb]])
    Hb = 0.5 * np.log(2 * np.pi * np.e * vb)
    e3b = max(e3b, abs(EF - (kl_gauss(mr, Cr, np.zeros(2), Sig) + Hb)))
check("C3a driven OU (Q != 0): F = conditional KL - ln p_ss(b)", e3a < 1e-10, "max err %.1e" % e3a)
check("C3b driven OU (Q != 0): E_r F = KL(r||p_ss) + H[r_b]", e3b < 1e-10, "max err %.1e" % e3b)

log("ALL CHECKS PASSED")
with open(OUT, "w") as fh:
    fh.write("\n".join(lines) + "\n")
