"""Internal dissipation with active states (doc 59; extends doc 58 to the doc 45 action loop),
and a proof of doc 58's R2e (the FEP bound is never looser than the information bound).

Run:  /usr/bin/python3 active_states_dissipation.py > ../results/active_states_dissipation.out.txt

Model (doc 45 structure, all states noisy, linear):
  eta (environment):  d eta = -theta eta dt + noise                       (not acted on)
  s   (wall/sensory): d s = (-lam s + c eta + a) dt + noise               (damaged by eta, repaired by a)
  a   (active):       d a = -rho (a + h mu) dt + noise                    (cancels inferred damage)
  mu  (internal):     d mu = -gamma k (mu - g s) dt + sqrt(2 gamma kT) dW  (physical energy 1/2 k (mu - g s)^2)
Heat released by the internal states (Sekimoto):  qdot = gamma k^2 <(mu - g s)^2> - gamma k kT.

THEOREM (doc 59 s2). Let Y be any set of non-internal variables that contains mu's parents (here s),
V_Y = Var(mu | Y), and l_Y = learning rate of mu about Y (d/dt I(mu;Y) under mu's own dynamics,
Y frozen; Horowitz-Esposito information flow). In steady state:
  (i)   qdot = gamma k (k V_Y - kT) + lag_Y,   lag_Y = gamma k^2 (<(mu - g s)^2> - V_Y) >= 0;
  (ii)  l_Y = gamma (k - kT / V_Y);
  (iii) FEP part - kT l_Y = gamma (k V_Y - kT)^2 / V_Y >= 0, so
        qdot >= gamma k (k V_Y - kT) >= kT l_Y   for every such Y, equality iff V_Y = kT/k.
  (iv)  With Y = s (scalar) the synchronisation map exists and k V_s / kT = 2 kappa <KL_FEP>
        exactly, for the sensory posterior p(eta | s) (doc 58 algebra).
  Doc 58's R2e is (iii) with Y = b: proved, any parameters.

A1  Blanket in the flow; Q != 0; action lowers Var(s) vs h = 0; wrong-sign h raises it (control).
A2  Theorem for Y = s and Y = (s, a); l_Y computed INDEPENDENTLY by finite differences vs (ii).
    Finding: with Y = (s, a), l < 0 and kV/kT < 1 (action writes mu into a; mu's thermal noise
    erases it); with Y = s, l > 0 (mu learns about what it senses). Ordering (iii) holds for both.
A3  Sweep 2000 random stable sets (h of either sign): (i)-(iii) exact for both Y; gap formula exact.
A4  Monte Carlo heat (Stratonovich) matches qdot.
A5  (iv) checked explicitly (kappa, <KL_FEP> from the posterior p(eta|s), plus a Monte Carlo average);
    and the full-blanket synchronisation map (scalar mu, blanket (s, a)): the angle between the
    E[eta|s,a] and E[mu|s,a] regression vectors is > 0 at every h, including h = 0. An exact map
    needs dim mu >= the rank of the blanket regression (a dimension condition, not an action one).
A6  Doc 58 R2 model (no action, scalar blanket) reproduced: R2e gap formula exact there too.
"""
import numpy as np
from scipy.linalg import solve_continuous_lyapunov
import os

rng = np.random.default_rng(20261108)
OUT = []


def log(s):
    print(s)
    OUT.append(s)


def model(theta, lam, c, rho, h, gamma, k, g, kT, n_eta=1.0, n_s=0.2, n_a=0.1):
    """State order (eta, s, a, mu); dx = -A x dt + noise with covariance D dt."""
    A = np.array([[theta, 0, 0, 0],
                  [-c, lam, -1, 0],
                  [0, 0, rho, rho * h],
                  [0, -gamma * k * g, 0, gamma * k]])
    D = 2 * np.diag([theta * n_eta, n_s, n_a, gamma * kT])
    return A, D


def theorem(A, D, gm, k, g, kT, Y):
    S = solve_continuous_lyapunov(A, D)
    Syy = S[np.ix_(Y, Y)]
    C = S[3, Y]
    V = S[3, 3] - C @ np.linalg.solve(Syy, C)
    mse = S[3, 3] - 2 * g * S[3, 1] + g ** 2 * S[1, 1]      # <(mu - g s)^2>
    q = gm * k ** 2 * mse - gm * k * kT
    fb = gm * k * (k * V - kT)
    lag = gm * k ** 2 * (mse - V)
    l = gm * (k - kT / V)
    return S, V, q, fb, lag, l


def l_numeric(S, A, D, Y, dt=1e-6):
    """d/dt I(mu; Y) under mu's dynamics only (all other rows frozen), central finite difference."""
    Am = np.zeros_like(A); Am[3] = A[3]
    Dm = np.zeros_like(D); Dm[3, 3] = D[3, 3]

    def I(S):
        Syy = S[np.ix_(Y, Y)]; C = S[3, Y]
        return 0.5 * np.log(S[3, 3] / (S[3, 3] - C @ np.linalg.solve(Syy, C)))
    dS = -Am @ S - S @ Am.T + Dm
    return (I(S + dt * dS) - I(S - dt * dS)) / (2 * dt)


base = dict(theta=0.5, lam=1.0, c=1.0, rho=3.0, h=1.5, gamma=1.5, k=2.0, g=1.0, kT=1.0)
gm, k, g, kT = base["gamma"], base["k"], base["g"], base["kT"]
YS = (("s", [1]), ("s,a", [1, 2]))

# ---------------- A1 ----------------
A, D = model(**base)
S = solve_continuous_lyapunov(A, D)
Qh = 0.5 * D - A @ S
var_s = {}
for hh in (base["h"], 0.0, -0.5):
    Ah, Dh = model(**dict(base, h=hh))
    assert np.all(np.linalg.eigvals(Ah).real > 0)
    var_s[hh] = solve_continuous_lyapunov(Ah, Dh)[1, 1]
assert A[3, 0] == 0 and A[3, 2] == 0 and np.all(A[0, 1:] == 0)
assert np.abs(Qh + Qh.T).max() < 1e-12 and np.abs(Qh).max() > 1e-2
assert var_s[base["h"]] < var_s[0.0] < var_s[-0.5]
log("CHECK A1 blanket in flow (f_mu sees mu, s only; eta not acted on); |Q| = %.2f; Var(s): action %.3f < "
    "none %.3f < wrong sign %.3f: OK" % (np.abs(Qh).max(), var_s[base["h"]], var_s[0.0], var_s[-0.5]))

# ---------------- A2 ----------------
rows = {}
for name, Y in YS:
    S, V, q, fb, lag, l = theorem(A, D, gm, k, g, kT, Y)
    ln = l_numeric(S, A, D, Y)
    gap = gm * (k * V - kT) ** 2 / V
    assert abs(ln - l) < 1e-6 * max(1, abs(l))
    assert lag >= -1e-12 and abs(q - fb - lag) < 1e-12
    assert abs((fb - kT * l) - gap) < 1e-12 and q >= fb >= kT * l
    rows[name] = (V, q, fb, lag, l, ln, gap)
assert rows["s"][4] > 0 and k * rows["s"][0] / kT > 1          # mu learns about what it senses
assert rows["s,a"][4] < 0 and k * rows["s,a"][0] / kT < 1      # action: information flows mu -> a
log("CHECK A2 theorem with action (h = %.1f), qdot = %.4f:" % (base["h"], rows["s"][1]))
for name, (V, q_, fb, lag, l, ln, gap) in rows.items():
    log("        Y = (%s): kV/kT %.4f; FEP part %.4f + lag %.4f; l closed %.6f = finite-diff %.6f; "
        "FEP part - kT l = %.4f = gamma(kV-kT)^2/V; qdot >= FEP part >= kT l"
        % (name, k * V / kT, fb, lag, l, ln, gap))
log("        Y = (s): l > 0 (mu learns about what it senses); Y = (s,a): l < 0 (action writes mu into a): OK")

# ---------------- A3 ----------------
n_ok, errs, n_pos_s, n_neg_sa, shares = 0, [], 0, 0, []
while n_ok < 2000:
    th, la, cc, rh, gg_, kk, g3 = np.exp(rng.normal(size=7))
    hh = rng.normal() * 2
    kT3 = np.exp(rng.normal())
    A3, D3 = model(th, la, cc, rh, hh, gg_, kk, g3, kT3)
    if not np.all(np.linalg.eigvals(A3).real > 0):
        continue
    for name, Y in YS:
        S3, V3, q3, f3, lag3, l3 = theorem(A3, D3, gg_, kk, g3, kT3, Y)
        gap3 = gg_ * (kk * V3 - kT3) ** 2 / V3
        errs.append(max(abs(q3 - f3 - lag3), abs(f3 - kT3 * l3 - gap3)) / max(1, abs(q3), abs(f3)))
        assert lag3 >= -1e-10 and q3 >= f3 - 1e-10 and f3 >= kT3 * l3 - 1e-10
        if name == "s":
            n_pos_s += l3 > 0
            if q3 > 1e-9:
                shares.append((f3 / q3, kT3 * l3 / q3))
        else:
            n_neg_sa += l3 < 0
    n_ok += 1
assert max(errs) < 1e-9
sh = np.array(shares)
log("CHECK A3 sweep 2000 stable sets with action (h either sign, random kT): identities and gap formula exact "
    "(err %.1e) for Y = s and Y = (s,a); qdot >= FEP part >= kT l in every case; l_s > 0 in %d/2000, "
    "l_(s,a) < 0 in %d/2000; median share of heat (Y = s): FEP %.2f, info %.2f: OK"
    % (max(errs), n_pos_s, n_neg_sa, np.median(sh[:, 0]), np.median(sh[:, 1])))

# ---------------- A4 ----------------
S, V, q, *_ = theorem(A, D, gm, k, g, kT, [1])
N, dt, nsteps, burn = 4000, 2e-3, 30000, 2000
x = rng.multivariate_normal(np.zeros(4), S, size=N)
sq = np.sqrt(np.diag(D) * dt)
heat = 0.0
for it in range(nsteps):
    xn = x - (x @ A.T) * dt + rng.normal(size=(N, 4)) * sq
    if it >= burn:
        mid = 0.5 * (x + xn)
        heat += -np.sum(k * (mid[:, 3] - g * mid[:, 1]) * (xn[:, 3] - x[:, 3]))
    x = xn
q_mc = heat / (N * (nsteps - burn) * dt)
assert abs(q_mc - q) / q < 0.05, (q_mc, q)
log("CHECK A4 Monte Carlo heat (%d trajectories): %.4f vs analytic %.4f: OK" % (N, q_mc, q))

# ---------------- A5 ----------------
beta = S[0, 1] / S[1, 1]; s_post = S[0, 0] - S[0, 1] ** 2 / S[1, 1]
alpha = S[3, 1] / S[1, 1]; Vs = S[3, 3] - S[3, 1] ** 2 / S[1, 1]
kappa = k * s_post * alpha ** 2 / (beta ** 2 * kT)
mKL = (beta / alpha) ** 2 * Vs / (2 * s_post)
xs = rng.multivariate_normal(np.zeros(4), S, size=400000)
kl_mc = np.mean(((beta / alpha) * xs[:, 3] - beta * xs[:, 1]) ** 2 / (2 * s_post))
assert abs(2 * kappa * mKL - k * Vs / kT) < 1e-12 and abs(kl_mc - mKL) / mKL < 0.01
angles = {}
for hh in (0.0, 0.5, base["h"], 3.0):
    Sh = solve_continuous_lyapunov(*model(**dict(base, h=hh)))
    bl = [1, 2]
    Sbb = Sh[np.ix_(bl, bl)]
    r_eta = np.linalg.solve(Sbb, Sh[0, bl]); r_mu = np.linalg.solve(Sbb, Sh[3, bl])
    cosang = abs(r_eta @ r_mu) / (np.linalg.norm(r_eta) * np.linalg.norm(r_mu))
    angles[hh] = np.degrees(np.arccos(min(1.0, cosang)))
assert min(angles.values()) > 1.0
log("CHECK A5 sensory posterior p(eta|s): kappa %.4f, <KL_FEP> %.4f (MC %.4f), 2 kappa <KL> = kV_s/kT = %.4f; "
    "full-blanket map (s,a), regression angle: " % (kappa, mKL, kl_mc, k * Vs / kT)
    + ", ".join("h=%.1f: %.3g deg" % (hh, an) for hh, an in angles.items())
    + " -> a scalar mu has no exact map for a 2-D blanket, with or without action: OK")

# ---------------- A6 ----------------
th6, vn6, la6, vb6, k6, g6, gm6, kT6 = 0.5, 1.0, 4.0, 0.3, 2.0, 1.0, 1.5, 1.0
A6 = np.array([[th6, 0, 0], [-la6, la6, 0], [0, -gm6 * k6 * g6, gm6 * k6]])
D6 = 2 * np.diag([th6 * vn6, la6 * vb6, gm6 * kT6])
S6 = solve_continuous_lyapunov(A6, D6)
V6 = S6[2, 2] - S6[2, 1] ** 2 / S6[1, 1]
mse6 = S6[2, 2] - 2 * g6 * S6[2, 1] + g6 ** 2 * S6[1, 1]
q6 = gm6 * k6 ** 2 * mse6 - gm6 * k6 * kT6
f6 = gm6 * k6 * (k6 * V6 - kT6); l6 = gm6 * (k6 - kT6 / V6)
assert abs(f6 - kT6 * l6 - gm6 * (k6 * V6 - kT6) ** 2 / V6) < 1e-12
log("CHECK A6 doc 58 R2 model (qdot %.4f, FEP %.4f, info %.4f): FEP - info = gamma(kV-kT)^2/V = %.4f "
    "exactly -> R2e proved: OK" % (q6, f6, kT6 * l6, f6 - kT6 * l6))

log("ALL CHECKS PASSED")
res = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results", "active_states_dissipation.out.txt")
with open(res, "w") as fh:
    fh.write("\n".join(OUT) + "\n")
