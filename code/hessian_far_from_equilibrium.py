"""Assertion-driven checks for 04_docs/09_stability_hessian_far_from_equilibrium.md.

Run:  /usr/bin/python3 hessian_far_from_equilibrium.py > ../results/hessian_far_from_equilibrium.out.txt
Any failed identity raises AssertionError and aborts (Project 1 convention).

H1  Hessian of F_neq[p] = sum p_i E_i + kT sum p_i ln p_i  equals  kT * diag(1/p_i)
    (kT x Fisher metric at the ACTUAL distribution p, for any p).
H2  Linear NESS dx = -(Gam - Q) Pi x dt + sqrt(2 Gam) dW: stationary precision is Pi,
    whatever the antisymmetric circulation Q.
H3  Entropy production is zero iff Q = 0 (detailed balance), positive otherwise.
H4  Equilibrium reduction: with Q = 0 the drift is a gradient flow of E = (kT/2) x^T Pi x,
    so kT * Pi = Hess E, i.e. kT x precision recovers DT's energy Hessian h.
H5  Fisher information of N(mu, Sigma) with respect to the mean is Sigma^-1 = precision
    (jobs 1 and 2 of the Hessian coincide for Gaussian families).
H6  T1.6 block form diag(+f) (+) (-h) has signature (1, n) for any positive-definite h,
    so Sylvester's argument applies to h_neq = kT * Pi.
N1  Negative control: a NON-antisymmetric perturbation of the drift changes the stationary
    precision, so H2 is a discriminating test, not a tautology.
"""
import numpy as np
import sympy as sp
from scipy.linalg import solve_continuous_lyapunov

rng = np.random.default_rng(20261003)


def spd(d, shift):
    a = rng.normal(size=(d, d))
    return a @ a.T + shift * np.eye(d)


def antisym(d, scale=1.0):
    w = rng.normal(size=(d, d))
    return scale * (w - w.T)


def stationary(B, Gam):
    """Covariance S of dx = -B x dt + sqrt(2 Gam) dW:  B S + S B^T = 2 Gam."""
    return solve_continuous_lyapunov(B, 2 * Gam)


def entropy_production(B, Gam, S):
    """Steady-state entropy production rate (units of k) for the linear SDE above."""
    return np.trace(np.linalg.solve(Gam, B @ S @ B.T)) - np.trace(B)


# H1 ------------------------------------------------------------------------------
n = 5
p = sp.symbols(f"p0:{n}", positive=True)
E = sp.symbols(f"E0:{n}")
kT = sp.symbols("kT", positive=True)
F = sum(p[i] * E[i] for i in range(n)) + kT * sum(p[i] * sp.log(p[i]) for i in range(n))
H = sp.hessian(F, p)
assert sp.simplify(H - kT * sp.diag(*[1 / x for x in p])) == sp.zeros(n), "H1 failed"
print("CHECK H1 Hess F_neq = kT*diag(1/p_i) (Fisher at actual p): OK")

# H2, H3, N1 ----------------------------------------------------------------------
for d in (2, 3, 5):
    for trial in range(4):
        Pi, Gam = spd(d, d), spd(d, 1.0)
        S0 = stationary(Gam @ Pi, Gam)
        ep0 = entropy_production(Gam @ Pi, Gam, S0)
        assert np.allclose(np.linalg.inv(S0), Pi), f"H2 failed (Q=0, d={d})"
        assert abs(ep0) < 1e-8, f"H3 failed: entropy production {ep0} with Q=0"
        Q = antisym(d)
        B = (Gam - Q) @ Pi
        S = stationary(B, Gam)
        ep = entropy_production(B, Gam, S)
        assert np.allclose(np.linalg.inv(S), Pi), f"H2 failed (Q!=0, d={d})"
        assert ep > 1e-6, f"H3 failed: entropy production {ep} with Q!=0"
        M = spd(d, 0.5) * 0.3                            # symmetric, NOT antisymmetric
        Sbad = stationary((Gam - M) @ Pi + 0.5 * np.eye(d) * np.trace(M), Gam)
        assert not np.allclose(np.linalg.inv(Sbad), Pi), "N1 failed: control not discriminated"
print("CHECK H2 stationary precision = Pi for any antisymmetric Q (d = 2,3,5; 12 cases): OK")
print("CHECK H3 entropy production = 0 iff Q = 0, > 0 otherwise: OK")
print("CHECK N1 negative control (symmetric perturbation changes precision): OK")

# H4 ------------------------------------------------------------------------------
x1, x2, k = sp.symbols("x1 x2 k", real=True)
a, b, c = sp.symbols("a b c", positive=True)
PiS = sp.Matrix([[a, b], [b, c]])
X = sp.Matrix([x1, x2])
Epot = sp.Rational(1, 2) * kT * (X.T * PiS * X)[0]
assert sp.simplify(sp.hessian(Epot, (x1, x2)) - kT * PiS) == sp.zeros(2), "H4 failed"
print("CHECK H4 Q=0: kT*Pi = Hess E (recovers DT's energy Hessian): OK")

# H5 ------------------------------------------------------------------------------
mu1, mu2, y1, y2 = sp.symbols("mu1 mu2 y1 y2", real=True)
Sig = PiS.inv()
Y = sp.Matrix([y1 - mu1, y2 - mu2])
logp = -sp.Rational(1, 2) * (Y.T * PiS * Y)[0]          # mean-dependent part of ln N(mu, Sigma)
score = sp.Matrix([sp.diff(logp, mu1), sp.diff(logp, mu2)])
# Fisher = E[score score^T]; score = Pi (y - mu) so Fisher = Pi Sigma Pi = Pi
fisher = PiS * Sig * PiS
assert sp.simplify(score - PiS * Y) == sp.zeros(2, 1), "H5 score failed"
assert sp.simplify(fisher - PiS) == sp.zeros(2), "H5 failed"
print("CHECK H5 Fisher info of N(mu,Sigma) w.r.t. mean = precision: OK")

# H6 ------------------------------------------------------------------------------
for nn in (1, 2, 3, 4):
    for trial in range(5):
        h = spd(nn, 0.5)
        f = rng.uniform(0.1, 3.0)
        Qform = np.block([[np.array([[f]]), np.zeros((1, nn))], [np.zeros((nn, 1)), -h]])
        ev = np.linalg.eigvalsh(Qform)
        assert (ev > 0).sum() == 1 and (ev < 0).sum() == nn, f"H6 failed n={nn}"
print("CHECK H6 diag(+f) (+) (-h), h > 0, has signature (1, n) for n = 1..4: OK")

print("ALL CHECKS PASSED")
