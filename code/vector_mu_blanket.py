"""Vector internal states and the full-blanket synchronisation map (doc 66; 0i item 3).

Doc 59's model with a vector internal state mu = (mu1, mu2):
  d eta = -theta eta dt + noise
  d s   = (-lam s + c eta + a) dt + noise
  d a   = -rho (a + h.mu) dt + noise
  d mu  = -gamma K (mu - G b) dt + sqrt(2 gamma kT) dW,   b = (s, a),  E_mu = 1/2 (mu-Gb)^T K (mu-Gb)

V1  matrix theorem (any Y containing mu's parents):
      q = gamma(tr K V K - kT tr K) + lag,   l = gamma(tr K - kT tr V^-1),
      FEP - kT l = gamma tr[(KV - kT)V^-1(KV - kT)^T] >= 0
    (2000 random stable sets, Y = s and Y = b; l by finite difference; Monte Carlo heat in one case).
V2  synchronisation map onto p(eta|s,a): exists iff w in range(M^T), M = dE[mu|b]/db, w = dE[eta|b]/db.
    Vector mu with full-rank M: always. Negative controls: doc 59's scalar mu; vector mu with rank-1 G.
    Tuned scalar mu (target g.b with g chosen by root-finding): exact, so dim mu >= rank W suffices.
V3  kappa reading on the full blanket: 2 kappa <KL_FEP> = c^T V_b c / (kT c^T K^-1 c) (Monte Carlo).
"""
import time
import numpy as np
from scipy.linalg import solve_continuous_lyapunov
from scipy.optimize import brentq

t0 = time.time()
rng = np.random.default_rng(66)
OUT = []


def log(s):
    print(s); OUT.append(s)


def check(name, ok, msg):
    log("CHECK %s : %s   %s" % (name, "OK" if ok else "FAIL", msg))
    if not ok:
        raise SystemExit("FAILED " + name)


ETA, S_, A_ = 0, 1, 2
B = [1, 2]


def model(theta, lam, c, rho, h, gamma, K, G, kT, n_eta=1.0, n_s=0.2, n_a=0.1):
    """State (eta, s, a, mu_1..mu_m); dx = -A x dt + noise(D). h: length m, K: m x m SPD, G: m x 2."""
    m = K.shape[0]; n = 3 + m
    A = np.zeros((n, n))
    A[0, 0] = theta
    A[1, 0], A[1, 1], A[1, 2] = -c, lam, -1.0
    A[2, 2] = rho; A[2, 3:] = rho * np.asarray(h)
    A[3:, 1:3] = -gamma * K @ G
    A[3:, 3:] = gamma * K
    D = 2 * np.diag([theta * n_eta, n_s, n_a] + [gamma * kT] * m)
    return A, D


def stable(A):
    return np.all(np.linalg.eigvals(A).real > 1e-6)


def cond_cov(S, I, Y):
    C = S[np.ix_(I, Y)]
    return S[np.ix_(I, I)] - C @ np.linalg.solve(S[np.ix_(Y, Y)], C.T)


def theorem(S, gamma, K, G, kT, Y):
    m = K.shape[0]; M_ = list(range(3, 3 + m))
    V = cond_cov(S, M_, Y)
    Smm = S[np.ix_(M_, M_)]; Smb = S[np.ix_(M_, B)]; Sbb = S[np.ix_(B, B)]
    mse = Smm - Smb @ G.T - G @ Smb.T + G @ Sbb @ G.T          # <(mu-Gb)(mu-Gb)^T>
    q = gamma * np.trace(K @ mse @ K) - gamma * kT * np.trace(K)
    fep = gamma * (np.trace(K @ V @ K) - kT * np.trace(K))
    lag = gamma * np.trace(K @ (mse - V) @ K)
    l = gamma * (np.trace(K) - kT * np.trace(np.linalg.inv(V)))
    Z = K @ V - kT * np.eye(m)
    gap = gamma * np.trace(Z @ np.linalg.inv(V) @ Z.T)
    return dict(V=V, q=q, fep=fep, lag=lag, l=l, gap=gap)


def l_numeric(S, A, D, Y, m, dt=1e-6):
    """d/dt I(mu;Y) under mu's own dynamics (other rows frozen), central difference."""
    M_ = list(range(3, 3 + m))
    Am = np.zeros_like(A); Am[M_] = A[M_]
    Dm = np.zeros_like(D); Dm[np.ix_(M_, M_)] = D[np.ix_(M_, M_)]

    def I(S):
        return 0.5 * (np.linalg.slogdet(S[np.ix_(M_, M_)])[1] - np.linalg.slogdet(cond_cov(S, M_, Y))[1])
    dS = -Am @ S - S @ Am.T + Dm
    return (I(S + dt * dS) - I(S - dt * dS)) / (2 * dt)


def rand_spd(m):
    X = rng.normal(size=(m, m))
    return X @ X.T / m + rng.uniform(0.3, 2.0) * np.eye(m)


def rand_set(m=2, rank1=False, h0=False, iso=False):
    while True:
        K = rng.uniform(0.5, 3) * np.eye(m) if iso else rand_spd(m)
        G = rng.normal(size=(m, 2))
        if rank1:
            G = np.outer(rng.normal(size=m), rng.normal(size=2))
        h = np.zeros(m) if h0 else rng.normal(scale=1.5, size=m)
        p = dict(theta=rng.uniform(0.2, 2), lam=rng.uniform(0.3, 2), c=rng.normal(),
                 rho=rng.uniform(0.5, 5), h=h, gamma=rng.uniform(0.3, 3), K=K, G=G, kT=rng.uniform(0.3, 2))
        A, D = model(**p)
        if stable(A):
            return p, A, D


# ---------------- V1: matrix theorem ----------------
worst = dict(split=0, l=0, gap=0); neg_gap = 0; orderings = {"b": 0, "all": 0}; lpos = {"b": 0, "all": 0}
N1 = 2000
for i in range(N1):
    p, A, D = rand_set()
    S = solve_continuous_lyapunov(A, D)
    for tag, Y in (("b", B), ("all", [0, 1, 2])):
        r = theorem(S, p["gamma"], p["K"], p["G"], p["kT"], Y)
        worst["split"] = max(worst["split"], abs(r["q"] - r["fep"] - r["lag"]) / (1 + abs(r["q"])))
        worst["gap"] = max(worst["gap"], abs(r["fep"] - p["kT"] * r["l"] - r["gap"]) / (1 + abs(r["fep"])))
        if i < 300:
            ln = l_numeric(S, A, D, Y, 2)
            worst["l"] = max(worst["l"], abs(ln - r["l"]) / (1 + abs(r["l"])))
        neg_gap += r["gap"] < -1e-12
        orderings[tag] += (r["q"] >= r["fep"] - 1e-10) and (r["fep"] >= p["kT"] * r["l"] - 1e-10)
        lpos[tag] += r["l"] > 0
check("V1a heat split q = FEP + lag (matrix)", worst["split"] < 1e-10, "max rel err %.1e over %d sets x 2 Y" % (worst["split"], N1))
check("V1b learning rate l = gamma(trK - kT trV^-1)", worst["l"] < 1e-6, "max rel err %.1e (finite difference, 300 sets x 2 Y)" % worst["l"])
check("V1c gap = gamma tr[(KV-kT)V^-1(KV-kT)^T] >= 0", worst["gap"] < 1e-7 and neg_gap == 0,
      "max rel err %.1e, negative gaps %d" % (worst["gap"], neg_gap))
check("V1d ordering q >= FEP >= kT l", orderings["b"] == N1 and orderings["all"] == N1,
      "Y=(s,a) %d/%d, Y=(eta,s,a) %d/%d; mu learns (l>0): Y=(s,a) %d, Y=(eta,s,a) %d" % (orderings["b"], N1, orderings["all"], N1, lpos["b"], lpos["all"]))
# negative control: Y = s omits a parent (a), so the frozen-dynamics formula must fail
p, A, D = rand_set(); S = solve_continuous_lyapunov(A, D)
r = theorem(S, p["gamma"], p["K"], p["G"], p["kT"], [1]); ln = l_numeric(S, A, D, [1], 2)
check("V1b- negative control: Y=s (misses parent a)", abs(ln - r["l"]) / (1 + abs(r["l"])) > 1e-3,
      "formula %.4f vs finite difference %.4f" % (r["l"], ln))

# example (doc 59 parameters, vector mu: mu1 tracks s, mu2 tracks a; action reads mu1)
ex = dict(theta=0.5, lam=1.0, c=1.0, rho=3.0, h=np.array([1.5, 0.0]), gamma=1.5,
          K=np.diag([2.0, 2.0]), G=np.array([[1.0, 0.0], [0.0, 1.0]]), kT=1.0)
A, D = model(**ex); S = solve_continuous_lyapunov(A, D)
log("Example (doc 59 parameters; mu1 -> s, mu2 -> a, action reads mu1):")
for tag, Y in (("(s,a)", B), ("(eta,s,a)", [0, 1, 2])):
    r = theorem(S, ex["gamma"], ex["K"], ex["G"], ex["kT"], Y)
    log("   Y=%-9s  q %.4f  FEP %.4f  lag %.4f  kT*l %.4f  gap %.4f" % (tag, r["q"], r["fep"], r["lag"], ex["kT"] * r["l"], r["gap"]))

# Monte Carlo heat check
def simulate(A, D, n_traj=4000, n_steps=25000, dt=1e-3, burn=5000):
    n = A.shape[0]; L = np.sqrt(np.diag(D) * dt)
    x = np.zeros((n_traj, n)); acc = []
    for k in range(n_steps):
        x = x - dt * x @ A.T + rng.normal(size=x.shape) * L
        if k >= burn and k % 10 == 0:
            acc.append(x.copy())
    return np.concatenate(acc)
X = simulate(A, D)
r = theorem(S, ex["gamma"], ex["K"], ex["G"], ex["kT"], B)
resid = X[:, 3:] - X[:, 1:3] @ ex["G"].T
q_mc = ex["gamma"] * np.mean(np.sum((resid @ ex["K"]) ** 2, 1)) - ex["gamma"] * ex["kT"] * np.trace(ex["K"])
check("V1e Monte Carlo heat", abs(q_mc - r["q"]) / r["q"] < 0.03, "Lyapunov %.4f, Monte Carlo %.4f" % (r["q"], q_mc))


# ---------------- V2: synchronisation map ----------------
def regressions(S, m):
    M_ = list(range(3, 3 + m)); Sbb = S[np.ix_(B, B)]
    M = np.linalg.solve(Sbb, S[np.ix_(B, M_)]).T             # E[mu|b] = M b  (m x 2)
    w = np.linalg.solve(Sbb, S[B, 0])                        # E[eta|b] = w.b
    return M, w


def map_residual(M, w):
    """least-squares c with M^T c = w; returns c and relative residual (0 iff exact map exists)."""
    c, *_ = np.linalg.lstsq(M.T, w, rcond=None)
    return c, np.linalg.norm(M.T @ c - w) / np.linalg.norm(w)


def angle(M, w):
    _, res = map_residual(M, w)
    return np.degrees(np.arcsin(min(1.0, res)))


wv = 0; ang_scalar = []; ang_rank1 = []; ang_iso = []
for i in range(N1):
    p, A, D = rand_set()
    S = solve_continuous_lyapunov(A, D); M, w = regressions(S, 2)
    c, res = map_residual(M, w)
    # exactness of eta_hat(E[mu|b]) = E[eta|b] on random blanket values
    bb = rng.normal(size=(2, 5))
    wv = max(wv, np.max(np.abs(c @ M @ bb - w @ bb)) / (1 + np.max(np.abs(w @ bb))))
for i in range(500):
    p, A, D = rand_set(m=1)
    S = solve_continuous_lyapunov(A, D); M, w = regressions(S, 1); ang_scalar.append(angle(M, w))
    p, A, D = rand_set(rank1=True, h0=True)
    S = solve_continuous_lyapunov(A, D); M, w = regressions(S, 2); ang_rank1.append(angle(M, w))
    p, A, D = rand_set(rank1=True, h0=True, iso=True)
    S = solve_continuous_lyapunov(A, D); M, w = regressions(S, 2); ang_iso.append(angle(M, w))
ang_scalar, ang_rank1, ang_iso = np.array(ang_scalar), np.array(ang_rank1), np.array(ang_iso)
check("V2a vector mu: exact full-blanket map", wv < 1e-10, "max err %.1e over %d random sets" % (wv, N1))
check("V2b negative control: scalar mu (doc 59)", np.median(ang_scalar) > 1 and np.mean(ang_scalar > 0.1) > 0.95,
      "misalignment median %.1f deg, >0.1 deg in %.0f%%" % (np.median(ang_scalar), 100 * np.mean(ang_scalar > 0.1)))
check("V2c rank-1 G, general K, no action: lags restore rank 2", np.max(ang_rank1) < 1e-6,
      "max misalignment %.1e deg (two time constants span the blanket)" % np.max(ang_rank1))
check("V2c- negative control: rank-1 G, K = k I (one filter, two copies)", np.median(ang_iso) > 1 and np.mean(ang_iso > 0.1) > 0.95,
      "misalignment median %.1f deg, >0.1 deg in %.0f%%" % (np.median(ang_iso), 100 * np.mean(ang_iso > 0.1)))


# tuned scalar mu: target g(phi).b with g = gain*(cos phi, sin phi)
def signed(phi, base, gain=1.0):
    q = dict(base); q["G"] = gain * np.array([[np.cos(phi), np.sin(phi)]])
    A, D = model(**q)
    if not stable(A):
        return np.nan
    S = solve_continuous_lyapunov(A, D); M, w = regressions(S, 1)
    return M[0, 0] * w[1] - M[0, 1] * w[0]                  # 2-D cross product: 0 iff parallel


def ang_at(phi, base, gain=1.0):
    q = dict(base); q["G"] = gain * np.array([[np.cos(phi), np.sin(phi)]])
    A, D = model(**q)
    if not stable(A):
        return np.nan
    return angle(*regressions(solve_continuous_lyapunov(A, D), 1))


# (d) no action: one tuning direction makes a scalar mu exact
base0 = dict(ex); base0["K"] = np.array([[2.0]]); base0["h"] = np.array([0.0])
phis = np.linspace(-np.pi / 2, np.pi / 2, 721); vals = np.array([signed(f, base0) for f in phis])
roots = [brentq(signed, phis[j], phis[j + 1], args=(base0,), xtol=1e-14)
         for j in range(len(phis) - 1) if np.isfinite(vals[j] * vals[j + 1]) and vals[j] * vals[j + 1] < 0]
a_t = ang_at(roots[0], base0) if roots else np.nan
check("V2d no action: tuned scalar mu gives an exact map", bool(roots) and a_t < 1e-6,
      "%d tuning direction(s), phi = %.4f rad, misalignment %.1e deg (untuned g=(1,0): %.2f deg)"
      % (len(roots), roots[0] if roots else np.nan, a_t, ang_at(0.0, base0)))

# (e) with action (h = 1.5): misalignment vs gain; tune direction where a zero crossing exists
base1 = dict(ex); base1["h"] = np.array([1.5]); base1["K"] = np.array([[2.0]])
rows = []
for gain in (0.5, 1.0, 2.0, 3.0, 4.0, 6.0):
    v = np.array([signed(f, base1, gain) for f in phis])
    rr = [brentq(signed, phis[j], phis[j + 1], args=(base1, gain), xtol=1e-14)
          for j in range(len(phis) - 1) if np.isfinite(v[j] * v[j + 1]) and v[j] * v[j + 1] < 0]
    amin = np.nanmin([ang_at(f, base1, gain) for f in phis[::4]])
    rows.append((gain, amin, rr, [ang_at(r, base1, gain) for r in rr]))
    log("   action h=1.5, gain %.1f: min misalignment on grid %.2f deg; exact tunings at phi = %s"
        % (gain, amin, ", ".join("%.4f (%.0e deg)" % (r, a) for r, a in zip(rr, rows[-1][3])) or "none"))
ok_lo = rows[1][2] == []                                     # gain 1: no exact scalar
ok_hi = any(r[2] and max(r[3]) < 1e-6 for r in rows)
check("V2e with action: a scalar map exists only for some gains (tuning is not generic)", ok_lo and ok_hi,
      "gain 1: none (min %.1f deg); exact tuning found at gain(s) %s; vector mu exact with no tuning (V2a)"
      % (rows[1][1], ", ".join("%.1f" % r[0] for r in rows if r[2])))


# ---------------- V3: kappa reading on the full blanket ----------------
A, D = model(**ex); S = solve_continuous_lyapunov(A, D); M, w = regressions(S, 2)
c, _ = map_residual(M, w)
Vb = cond_cov(S, [3, 4], B)
s_post = cond_cov(S, [0], B)[0, 0]
kappa = s_post / (ex["kT"] * c @ np.linalg.inv(ex["K"]) @ c)
rhs = c @ Vb @ c / (ex["kT"] * c @ np.linalg.inv(ex["K"]) @ c)
KL_mc = np.mean((X[:, 3:] @ c - X[:, 1:3] @ w) ** 2) / (2 * s_post)
KL_an = c @ Vb @ c / (2 * s_post)
check("V3 2 kappa <KL_FEP> = c^T V_b c/(kT c^T K^-1 c)", abs(2 * kappa * KL_an - rhs) < 1e-12 and abs(KL_mc - KL_an) / KL_an < 0.03,
      "kappa %.4f, <KL> %.4f (MC %.4f), 2 kappa <KL> = %.4f" % (kappa, KL_an, KL_mc, 2 * kappa * KL_an))
log("   full-blanket posterior variance %.4f vs sensory-only %.4f (the vector map uses the action channel)"
    % (s_post, cond_cov(S, [0], [1])[0, 0]))

log("ALL CHECKS PASSED (%.0f s)" % (time.time() - t0))
open("../results/vector_mu_blanket.out.txt", "w", encoding="utf-8").write("\n".join(OUT) + "\n")
