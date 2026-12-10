"""Two-species nonlinear chemical drive (doc 78): reversible Brusselator, one temperature.

Channels (mass action, volume Om, counts (nx, ny); chemostats absorbed), nu = change in (nx, ny):
  r1: 0 <-> X        nu=(+1, 0)   w+ = k1p*Om                       w- = k1m*nx
  r2: X <-> Y        nu=(-1,+1)   w+ = k2p*nx                       w- = k2m*ny
  r3: 2X+Y <-> 3X    nu=(+1,-1)   w+ = k3p*nx(nx-1)ny/Om^2          w- = k3m*nx(nx-1)(nx-2)/Om^2
  r4: X <-> 0        nu=(-1, 0)   w+ = k4p*nx                       w- = k4m*Om
Two independent cycles: c1 = r1+r4, A1 = ln(k1p k4p/(k1m k4m)); c2 = r2+r3, A2 = ln(k2p k3p/(k2m k3m)) (kT = 1).
Driven family: k1p = k4p = k3p = 1, k2p = b, all reverse rates eps (Brusselator as eps -> 0; Hopf at b = 2).

Pre-specified checks:
  N1  Control (A1 = A2 = 0): exact NESS = product Poisson, per-channel detailed balance, sigma = 0, circulation 0.
  N2  Driven: sigma (state-level Schnakenberg) = J1*A1 + J2*A2 exactly (J1 = r1 current = r4, J2 = r2 = r3).
  N3  Stable focus (b = 1.5, eps = 0.1): LNA Q = -B S - D antisymmetric, Q12 != 0; exact coarse circulation
      C = sum_edges J_e (z x nu) -> 2 Q12 as Om grows: relerr(40) < relerr(10)/2 and relerr(40) < 0.1.
      Langevin-level EP / exact EP falls ~1/Om: ratio(40)/ratio(10) in [0.19, 0.31].
  N4  Limit cycle (b = 3, eps = 0.01): deterministic fixed point unstable (no Gaussian/Laplace NESS:
      Lyapunov equation has no positive-definite solution); exact density crater: p(fixed point)/max p < 0.5.
  N5  Quasi-potential Phi = -ln p / Om on the limit-cycle NESS: off the ring (|grad Phi| > 0.05) the drift
      descends Phi (p-weighted fraction with f.grad Phi < 0 > 0.9). FAILED at Om = 30 (0.662): now report-only
      Om scan (15, 30, 45).
"""
import time, numpy as np
from scipy import sparse
from scipy.sparse.linalg import spsolve
from scipy.optimize import fsolve
from scipy.linalg import solve_continuous_lyapunov
from scipy.stats import poisson

t0 = time.time()
def log(*a): print(*a, flush=True)
def check(name, ok, msg):
    log(("PASS " if ok else "FAIL ") + name + ": " + msg)
    if not ok: raise SystemExit("FAILED " + name)

NU = np.array([[1, 0], [-1, 1], [1, -1], [-1, 0]])
def chan(nx, ny, Om, k):
    k1p, k1m, k2p, k2m, k3p, k3m, k4p, k4m = k
    nx = np.asarray(nx, float); ny = np.asarray(ny, float)
    wp = [k1p*Om + 0*nx, k2p*nx, k3p*nx*(nx - 1)*ny/Om**2, k4p*nx]
    # backward rate of channel r evaluated at the TARGET state (nx, ny) of the forward jump
    wm = [k1m*nx, k2m*ny, k3m*nx*(nx - 1)*(nx - 2)/Om**2, k4m*Om + 0*nx]
    return wp, wm
def affin(k):
    k1p, k1m, k2p, k2m, k3p, k3m, k4p, k4m = k
    return np.log(k1p*k4p/(k1m*k4m)), np.log(k2p*k3p/(k2m*k3m))
def driven(b, eps): return (1.0, eps, b, eps, 1.0, eps, 1.0, eps)
def drift(c, k):
    x, y = c; k1p, k1m, k2p, k2m, k3p, k3m, k4p, k4m = k
    r = np.array([k1p - k1m*x, k2p*x - k2m*y, k3p*x*x*y - k3m*x**3, k4p*x - k4m])
    return np.tensordot(NU.T, r, axes=(1, 0)), r
def fixed_point(k, guess):
    c = fsolve(lambda c: drift(c, k)[0], guess, xtol=1e-13); return c

def solve(Om, k, xmax, ymax, anchor):
    NX, NY = int(xmax*Om + 10*np.sqrt(Om) + 20), int(ymax*Om + 10*np.sqrt(Om) + 20)
    gx, gy = np.meshgrid(np.arange(NX), np.arange(NY), indexing='ij'); gx, gy = gx.ravel(), gy.ravel()
    idx = lambda a, b_: a*NY + b_
    rows, cols, vals = [], [], []
    edges = []   # (source, target, forward flux rate, backward rate at target, channel)
    for r in range(4):
        tx, ty = gx + NU[r, 0], gy + NU[r, 1]
        ok = (tx >= 0) & (tx < NX) & (ty >= 0) & (ty < NY)
        s, tg = idx(gx[ok], gy[ok]), idx(tx[ok], ty[ok])
        wp, _ = chan(gx[ok], gy[ok], Om, k); _, wm = chan(tx[ok], ty[ok], Om, k)
        f, bk = wp[r], wm[r]
        rows += [tg, s, s, tg]; cols += [s, s, tg, tg]; vals += [f, -f, bk, -bk]
        edges.append((s, tg, f, bk, r))
    L = sparse.csr_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(NX*NY,)*2)
    ka = idx(int(round(anchor[0]*Om)), int(round(anchor[1]*Om)))
    keep = np.ones(NX*NY, bool); keep[ka] = False
    Lr = L[keep][:, keep].tocsc(); rhs = -L[keep][:, [ka]].toarray().ravel()
    p = np.zeros(NX*NY); p[keep] = spsolve(Lr, rhs); p[ka] = 1.0
    p = np.maximum(p, 0); p /= p.sum()
    return p, gx, gy, NX, NY, edges

def analyse(p, gx, gy, edges, k):
    A1, A2 = affin(k); mx, my = (gx*p).sum(), (gy*p).sum()
    J = np.zeros(4); sig = 0.0; C = 0.0
    for s, tg, f, bk, r in edges:
        Ff, Fb = p[s]*f, p[tg]*bk; Je = Ff - Fb; J[r] += Je.sum()
        m = (Ff > 1e-300) & (Fb > 1e-300); sig += (Je[m]*np.log(Ff[m]/Fb[m])).sum()
        zx, zy = gx[s] - mx, gy[s] - my
        C += (Je*(zx*NU[r, 1] - zy*NU[r, 0])).sum()
    return dict(J=J, sig=sig, C=C, A1=A1, A2=A2, mean=(mx, my),
                cov=np.cov(np.vstack([gx, gy]), aweights=p, bias=True))

def lna(Om, k, c):
    B = np.zeros((2, 2)); h = 1e-6
    for j in range(2):
        e = np.zeros(2); e[j] = h; B[:, j] = (drift(c + e, k)[0] - drift(c - e, k)[0])/(2*h)
    k1p, k1m, k2p, k2m, k3p, k3m, k4p, k4m = k; x, y = c
    tot = [k1p + k1m*x, k2p*x + k2m*y, k3p*x*x*y + k3m*x**3, k4p*x + k4m]
    Dc = 0.5*sum(t*np.outer(v, v) for t, v in zip(tot, NU))
    return B, Dc

# ---- N1 control -------------------------------------------------------------------------------
kc = (1.0, 1.0, 1.0, 1/3, 1.0, 3.0, 1.0, 1.0)        # equilibrium concentrations (1, 3)
Om = 20
p, gx, gy, NX, NY, edges = solve(Om, kc, 3.0, 6.0, (1, 3))
an = analyse(p, gx, gy, edges, kc)
pois = poisson.pmf(gx, Om)*poisson.pmf(gy, 3*Om)
tv = 0.5*np.abs(p - pois/pois.sum()).sum()
fmax = max((p[s]*f).max() for s, tg, f, bk, r in edges)
db = max(np.abs(p[s]*f - p[tg]*bk).max() for s, tg, f, bk, r in edges)/fmax
check("N1", max(abs(x) for x in affin(kc)) < 1e-12 and tv < 1e-8 and db < 1e-10 and abs(an['sig']) < 1e-8
      and abs(an['C']) < 1e-8, f"A=0: product Poisson TV={tv:.1e}, rel. edge imbalance {db:.1e}, "
      f"sigma={an['sig']:.1e}, circulation={an['C']:.1e}")

# ---- N2 + N3 stable focus ------------------------------------------------------------------------
kf = driven(1.5, 0.1); cf = fixed_point(kf, [1.0, 1.5])
Bf, Dcf = lna(1, kf, cf); ev = np.linalg.eigvals(Bf)
log(f"N3 focus b=1.5 eps=0.1: A1={affin(kf)[0]:.3f} A2={affin(kf)[1]:.3f}; fixed point {cf.round(4)}; "
    f"Jacobian eigenvalues {ev.round(4)}")
assert (ev.real < 0).all()
Sc = solve_continuous_lyapunov(Bf, -2*Dcf)
res = {}
for Omx in [10, 20, 40]:
    p, gx, gy, NX, NY, edges = solve(Omx, kf, 4.0, 5.0, cf)
    edge_mass = p[(gx == NX - 1) | (gy == NY - 1)].sum()
    an = analyse(p, gx, gy, edges, kf)
    S, D = Omx*Sc, Omx*Dcf; Q = -Bf @ S - D
    sl = np.trace(Q.T @ np.linalg.inv(D) @ Q @ np.linalg.inv(S))
    J1, J2 = an['J'][0], an['J'][1]; sJA = J1*an['A1'] + J2*an['A2']
    res[Omx] = (an, Q, sl, sJA)
    log(f"  Om={Omx:3d}: boundary mass {edge_mass:.1e}; J=(r1..r4) {an['J'].round(4)}; sigma={an['sig']:.4f} "
        f"J1A1+J2A2={sJA:.4f}; C_exact={an['C']:.4f} 2Q12={2*Q[0,1]:.4f} (relerr {abs(an['C']/(2*Q[0,1])-1):.3e}); "
        f"Q antisym {abs(Q+Q.T).max():.1e}; sigma_LNA={sl:.4f} ratio={sl/an['sig']:.3e}; "
        f"cov exact/LNA diag {np.diag(an['cov'])/np.diag(S)}")
    assert edge_mass < 1e-10
ok2 = all(abs(res[o][0]['sig']/res[o][3] - 1) < 1e-8 and abs(res[o][0]['J'][0] - res[o][0]['J'][3]) < 1e-8*abs(res[o][0]['J'][0])
          and abs(res[o][0]['J'][1] - res[o][0]['J'][2]) < 1e-8*abs(res[o][0]['J'][1]) for o in res)
check("N2", ok2, "sigma = J1*A1 + J2*A2 exactly; J(r1)=J(r4), J(r2)=J(r3)")
re = {o: abs(res[o][0]['C']/(2*res[o][1][0, 1]) - 1) for o in res}
rat = (res[40][2]/res[40][0]['sig'])/(res[10][2]/res[10][0]['sig'])
check("N3", abs(res[40][1][0, 1]) > 1e-3 and re[40] < re[10]/2 and re[40] < 0.1 and 0.19 <= rat <= 0.31,
      f"Q12={res[40][1][0,1]:.4f}; exact circulation -> 2Q12 (relerr {re[10]:.3f} -> {re[40]:.3f}); "
      f"Langevin EP fraction ratio(40)/ratio(10) = {rat:.3f} (1/Om predicts 0.25)")

# ---- N4 limit cycle --------------------------------------------------------------------------------
kl = driven(3.0, 0.01); cl = fixed_point(kl, [1.0, 3.0])
Bl, Dcl = lna(1, kl, cl); evl = np.linalg.eigvals(Bl)
Sl = solve_continuous_lyapunov(Bl, -2*Dcl); pd = bool((np.linalg.eigvalsh(0.5*(Sl + Sl.T)) > 0).all())
Om4 = 30
p, gx, gy, NX, NY, edges = solve(Om4, kl, 6.0, 7.0, (0.5, 2.0))
edge_mass = p[(gx == NX - 1) | (gy == NY - 1)].sum()
an = analyse(p, gx, gy, edges, kl)
P = p.reshape(NX, NY); ifp = (int(round(cl[0]*Om4)), int(round(cl[1]*Om4)))
crater = P[ifp]/P.max(); imax = np.unravel_index(P.argmax(), P.shape)
sJA = an['J'][0]*an['A1'] + an['J'][1]*an['A2']
log(f"N4 limit cycle b=3 eps=0.01 Om={Om4}: A1={an['A1']:.3f} A2={an['A2']:.3f}; fixed point {cl.round(4)}, "
    f"eigenvalues {evl.round(4)}; Lyapunov solution pos-def: {pd}; boundary mass {edge_mass:.1e}")
log(f"   p(fixed pt)/max p = {crater:.3e}; max at n={imax} (x={imax[0]/Om4:.2f}, y={imax[1]/Om4:.2f}); "
    f"sigma={an['sig']:.3f} = J1A1+J2A2={sJA:.3f}; circulation C={an['C']:.3f}")
check("N4", (evl.real > 0).all() and not pd and crater < 0.5 and edge_mass < 1e-8
      and abs(an['sig']/sJA - 1) < 1e-8,
      "fixed point unstable, no Gaussian (Laplace) NESS; exact density is a crater around it; sigma = sum J_c A_c")

# ---- N5 quasi-potential descent ------------------------------------------------------------------------
# Pre-specified criterion (fraction > 0.9 at Om = 30) FAILED on first run (0.662). Now REPORT ONLY: Om scan to see
# whether the finite-Om -ln p/Om approaches a Lyapunov function (Freidlin-Wentzell limit).
def n5(Omx):
    p, gx, gy, NX, NY, edges = solve(Omx, kl, 6.0, 7.0, (0.5, 2.0)); P = p.reshape(NX, NY)
    Phi = -np.log(np.maximum(P, 1e-300))/Omx
    gX = np.full_like(Phi, np.nan); gY = np.full_like(Phi, np.nan)
    gX[1:-1, :] = (Phi[2:, :] - Phi[:-2, :])*Omx/2; gY[:, 1:-1] = (Phi[:, 2:] - Phi[:, :-2])*Omx/2
    xs, ys = np.meshgrid(np.arange(NX)/Omx, np.arange(NY)/Omx, indexing='ij')
    fx, fy = drift((xs, ys), kl)[0]
    dot = fx*gX + fy*gY; ng = np.hypot(gX, gY); nf = np.hypot(fx, fy)
    dom = (P > 1e-6*P.max()) & np.isfinite(dot); off = dom & (ng > 0.05); ring = dom & (ng <= 0.05)
    w = P/P[dom].sum()
    frac = (w[off]*(dot[off] < 0)).sum()/w[off].sum()
    # same statistic restricted to clearly off-ring states (|grad Phi| > 0.3)
    far = dom & (ng > 0.3); fracfar = (w[far]*(dot[far] < 0)).sum()/max(w[far].sum(), 1e-300)
    cr = (w[ring]*np.abs(dot[ring])/(nf[ring]*np.maximum(ng[ring], 1e-12))).sum()/w[ring].sum()
    log(f"N5 Om={Omx:3d}: mass off/on ring {w[off].sum():.3f}/{w[ring].sum():.3f}; fraction f.gradPhi<0: "
        f"|gradPhi|>0.05 {frac:.3f}, |gradPhi|>0.3 {fracfar:.3f} (mass {w[far].sum():.3f}); on-ring mean |cos| {cr:.3f}")
    return frac
fr = {o: n5(o) for o in [15, 30, 45]}
log(f"N5 (report only; pre-specified criterion FAILED at Om=30): fraction by Om {fr}")

log("ALL PASS/FAIL CHECKS (N1-N4) PASSED; N5 report-only, its pre-specified criterion FAILED (%.1f s)" % (time.time() - t0))
