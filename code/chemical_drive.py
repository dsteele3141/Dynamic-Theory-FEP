"""Chemical drive (doc 76): circulation and dissipation from a chemical-potential difference at ONE temperature.

Network (mass action, volume Omega, counts n1, n2; chemostats absorbed in rates):
  r1: 0 <-> X1   (w+ = kp*Omega,  w- = km*n1)
  r2: X1 <-> X2  (w+ = kp*n1,     w- = km*n2)
  r3: X2 <-> 0   (w+ = kp*n2,     w- = km*Omega)
kp = e^{A/6}, km = e^{-A/6}: local detailed balance with cycle affinity A = Delta mu / kT (kT = 1).
1-D network (M5): 0 <-> X via two channels, (a) kp*Omega / km*n, (b) km*Omega / kp*n (affinity A).

Checks:
  M1  A = 0 (control): exact NESS = Poisson product, detailed balance on every edge, J = 0, sigma = 0.
  M2  A > 0: NESS still Poisson product (drive invisible in the density); J = (kp - km)*Omega;
      state-level Schnakenberg EP sigma = J*A (exact, to truncation).
  M3  Linear-noise (Langevin) limit: Sigma_LNA = Omega*I equals the exact covariance; Helmholtz
      Q = -B Sigma - D is antisymmetric with Q12 = +J/2; Q = 0 iff A = 0.
  M4  Langevin-level EP tr(Q^T D^-1 Q Sigma^-1) vs exact J*A: the ratio -> 0 like 1/Omega
      (Langevin layer sees a vanishing fraction of chemical dissipation).
  M5  1-D network: no Q possible (d = 1), density Poisson, yet sigma = J*A > 0 for A > 0
      (control A = 0: sigma = 0). Coarse Q = 0 does not imply equilibrium.
  M6  Relaxation at A = 20: KL(p_t || p_ss) decreases monotonically (master equation).
"""
import time, numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve, expm_multiply
from scipy.stats import poisson

t0 = time.time()
def log(*a): print(*a, flush=True)
def check(name, ok, msg):
    log(("PASS " if ok else "FAIL ") + name + ": " + msg)
    if not ok: raise SystemExit("FAILED " + name)

def build2d(A, Om):
    kp, km = np.exp(A/6), np.exp(-A/6)
    N = int(Om + 12*np.sqrt(Om) + 20)
    idx = lambda a, b: a*N + b
    rows, cols, vals, edges = [], [], [], []
    for a in range(N):
        for b in range(N):
            s = idx(a, b)
            moves = [((a+1, b), kp*Om, 0, +1), ((a-1, b), km*a, 0, -1),
                     ((a-1, b+1), kp*a, 1, +1), ((a+1, b-1), km*b, 1, -1),
                     ((a, b-1), kp*b, 2, +1), ((a, b+1), km*Om, 2, -1)]
            for (c, d), w, r, sgn in moves:
                if w > 0 and 0 <= c < N and 0 <= d < N:
                    rows.append(idx(c, d)); cols.append(s); vals.append(w)
                    rows.append(s); cols.append(s); vals.append(-w)
                    edges.append((s, idx(c, d), w, r, sgn))
    L = sparse.csr_matrix((vals, (rows, cols)), shape=(N*N, N*N))
    return L, N, edges, kp, km

def steady(L):
    n = L.shape[0]
    M = L.tolil(); M[0, :] = np.ones(n)
    rhs = np.zeros(n); rhs[0] = 1
    p = spsolve(M.tocsr(), rhs); p = np.maximum(p, 0); return p/p.sum()

def ep_and_flux(p, edges):
    # edges list each directed transition once; pair forward with backward via dict
    w = {(s, t): (wt, r, sg) for s, t, wt, r, sg in edges}
    sig, J = 0.0, np.zeros(3)
    for (s, t), (wt, r, sg) in w.items():
        if sg != +1: continue
        f = p[s]*wt
        b = p[t]*w[(t, s)][0] if (t, s) in w else 0.0
        J[r] += f - b
        if f > 1e-300 and b > 1e-300: sig += (f - b)*np.log(f/b)
    return sig, J

def poisson2d(N, Om):
    q = poisson.pmf(np.arange(N), Om); return np.outer(q, q).ravel()

def lna(A, Om):
    kp, km = np.exp(A/6), np.exp(-A/6)
    B = np.array([[-(km + kp), km], [kp, -(km + kp)]])
    nus = [np.array([1, 0]), np.array([-1, 1]), np.array([0, -1])]
    tot = (kp + km)*Om
    D = 0.5*sum(tot*np.outer(v, v) for v in nus)
    S = Om*np.eye(2)
    Q = -B @ S - D
    return B, D, S, Q

# ---- M1, M2, M3, M4 ------------------------------------------------------------
Om = 20
res = {}
for A in [0.0, 1.0, 5.0, 10.0, 20.0]:
    L, N, edges, kp, km = build2d(A, Om)
    p = steady(L)
    tv = 0.5*np.abs(p - poisson2d(N, Om)).sum()
    sig, J = ep_and_flux(p, edges)
    Jth = (kp - km)*Om
    pm = p.reshape(N, N); n = np.arange(N)
    m1 = (pm.sum(1)*n).sum(); m2 = (pm.sum(0)*n).sum()
    c12 = (pm*np.outer(n - m1, n - m2)).sum(); v1 = (pm.sum(1)*(n - m1)**2).sum()
    B, D, S, Q = lna(A, Om)
    sig_lna = np.trace(Q.T @ np.linalg.inv(D) @ Q @ np.linalg.inv(S))
    res[A] = (tv, sig, J, Jth, Q, sig_lna)
    log(f"A={A:5.1f} TV(Poisson)={tv:.2e} J={J.round(4)} Jth={Jth:.4f} sigma={sig:.4f} J*A={Jth*A:.4f} "
        f"var1/Om={v1/Om:.4f} cov12={c12:.2e} Q12={Q[0,1]:.4f} sigma_LNA={sig_lna:.4f}")
    if A == 0.0:
        wd = {(e[0], e[1]): e[2] for e in edges}
        db = max(abs(p[s]*wt - p[t]*wd[(t, s)]) for (s, t, wt, r, sg) in edges if sg == 1 and (t, s) in wd)
        check("M1", tv < 1e-8 and db < 1e-10 and abs(J).max() < 1e-10 and abs(sig) < 1e-10,
              f"A=0: TV={tv:.1e}, max edge imbalance {db:.1e}, J={abs(J).max():.1e}, sigma={sig:.1e}")
for A in [1.0, 5.0, 10.0, 20.0]:
    tv, sig, J, Jth, Q, sl = res[A]
    ok = tv < 1e-6 and np.allclose(J, Jth, rtol=1e-6) and abs(sig/(Jth*A) - 1) < 1e-6
    check(f"M2 A={A:g}", ok, f"Poisson TV={tv:.1e}; J/Jth-1={abs(J/Jth-1).max():.1e}; sigma/(J*A)-1={sig/(Jth*A)-1:.1e}")
for A in [0.0, 1.0, 20.0]:
    _, _, _, Jth, Q, _ = res[A]
    ok = abs(Q + Q.T).max() < 1e-9*max(1, Om) and abs(Q[0, 1] - Jth/2) < 1e-9*max(1, Jth)
    check(f"M3 A={A:g}", ok, f"Q antisym resid {abs(Q+Q.T).max():.1e}; Q12={Q[0,1]:.4f} vs J/2={Jth/2:.4f}")
check("M3 cov", all(abs(res[A][0]) < 1e-6 for A in res), "exact covariance = Omega*I = Sigma_LNA (Poisson product)")

# M4: Omega scaling of sigma_LNA / sigma_exact
log("M4: ratio sigma_LNA/sigma_exact; analytic (2/3)tanh(A/6)/(Omega*A)")
ratios = {}
for Omx in [10, 20, 40]:
    for A in [1.0, 20.0]:
        L, N, edges, kp, km = build2d(A, Omx); p = steady(L)
        sig, J = ep_and_flux(p, edges)
        _, D, S, Q = lna(A, Omx)
        sl = np.trace(Q.T @ np.linalg.inv(D) @ Q @ np.linalg.inv(S))
        an = (2/3)*np.tanh(A/6)/(Omx*A)
        ratios[(Omx, A)] = sl/sig
        log(f"  Omega={Omx:3d} A={A:4.1f}: sigma_exact={sig:9.3f} sigma_LNA={sl:.4f} ratio={sl/sig:.3e} analytic={an:.3e}")
ok = all(abs(ratios[k]/((2/3)*np.tanh(k[1]/6)/(k[0]*k[1])) - 1) < 1e-4 for k in ratios) \
     and ratios[(40, 1.0)] < ratios[(10, 1.0)]/3.9
check("M4", ok, "Langevin-level EP / exact EP = (2/3)tanh(A/6)/(Omega A) -> 0 as Omega grows")

# ---- M5: 1-D, two channels ---------------------------------------------------------
def build1d(A, Om):
    kp, km = np.exp(A/4), np.exp(-A/4)
    N = int(Om + 12*np.sqrt(Om) + 20)
    rows, cols, vals = [], [], []
    up = (kp + km)*Om
    for n in range(N):
        if n + 1 < N: rows += [n+1, n]; cols += [n, n]; vals += [up, -up]
        if n > 0:
            dn = (km + kp)*n; rows += [n-1, n]; cols += [n, n]; vals += [dn, -dn]
    L = sparse.csr_matrix((vals, (rows, cols)), shape=(N, N))
    p = steady(L)
    # channel-resolved EP: channel a up kp*Om, down km*n; channel b up km*Om, down kp*n
    sig, Ja = 0.0, 0.0
    for n in range(N - 1):
        for wu, wd in [(kp*Om, km*(n+1)), (km*Om, kp*(n+1))]:
            f, b = p[n]*wu, p[n+1]*wd
            if f > 1e-300 and b > 1e-300: sig += (f - b)*np.log(f/b)
        Ja += p[n]*kp*Om - p[n+1]*km*(n+1)
    tv = 0.5*np.abs(p - poisson.pmf(np.arange(N), Om)).sum()
    return sig, Ja, tv
for A in [0.0, 5.0, 20.0]:
    sig, Ja, tv = build1d(A, 20)
    log(f"M5 1-D A={A:4.1f}: Poisson TV={tv:.1e} channel current={Ja:.4f} sigma={sig:.4f} J*A={Ja*A:.4f}")
    if A == 0: check("M5 control", abs(sig) < 1e-10 and abs(Ja) < 1e-10, "A=0: no current, sigma=0")
    else: check(f"M5 A={A:g}", tv < 1e-6 and sig > 1 and abs(sig/(Ja*A) - 1) < 1e-6,
                f"d=1 (no Q), Poisson density, but sigma = J*A = {sig:.2f} > 0")

# ---- M6: relaxation KL at A = 20 ---------------------------------------------------------
L, N, edges, kp, km = build2d(20.0, 20); pss = steady(L)
p0 = np.zeros(N*N); p0[5*N + 40] = 1.0
ts = np.linspace(0, 6, 61)
P = expm_multiply(L, p0, start=0, stop=6, num=61, endpoint=True)
kl = []
for pt in P:
    pt = np.maximum(pt, 0); m = pt > 1e-300
    kl.append(float((pt[m]*np.log(pt[m]/np.maximum(pss[m], 1e-300))).sum()))
kl = np.array(kl); d = np.diff(kl)
log(f"M6 KL(t) at t=0,1,2,4,6: {kl[0]:.3f} {kl[10]:.3f} {kl[20]:.3f} {kl[40]:.4f} {kl[60]:.2e}")
check("M6", (d < 1e-9).all() and kl[-1] < 1e-3*kl[0], "KL to NESS decreases monotonically at A = 20")

log("ALL CHECKS PASSED (%.1f s)" % (time.time() - t0))
