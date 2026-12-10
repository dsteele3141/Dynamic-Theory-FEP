"""Doc 79: the Langevin layer from one deterministic simulation, with no canonical postulate.

A heavy tracer (mass M) in a 3-D WCA gas (mass 1), periodic box, velocity Verlet. No noise, friction or thermostat
anywhere. The gas starts on a lattice with EVERY speed equal (velocity-component kurtosis 1.8): it is not canonical,
and the temperature is not set but emerges from the dynamics.

Pre-specified checks (fixed before the first production run):
  G1  Thermalisation: bath velocity-component kurtosis -> 3 +/- 0.05 after equilibration (pooled over copies).
      Control G1c: bath-bath interaction OFF (ideal gas, still collides with the tracer): kurtosis stays < 2.2.
  G2  Equipartition: tracer M<V_rel^2>/3 equals the bath's emergent kT (= <v^2>/3) within 3%.
  G3  Einstein relation (FDT, response vs fluctuation at the emergent T): D from the equilibrium MSD equals
      mu*kT within 10%, mu = <V_rel>/f from separate runs with a constant pull f (-f/N on each bath particle, so
      total momentum stays zero; no thermostat, the small heating is measured and used).
  G4  Coarse Gaussianity (Markov/central-limit layer): kurtosis of tracer displacement components at lag 10/gamma
      (gamma = kT/(M D)) is 3 +/- 0.15.
  Report only (decided in advance): VACF against exp(-gamma t); Langevin noise strength 2 gamma kT M implied.
Usage: python3 brownian_from_gas.py [--time]   (--time = timing scope only, no results)
"""
import sys, time, numpy as np
from multiprocessing import Pool
from numba import njit

RHO, M, SIG_T, DT = 0.5, 50.0, 2.0, 0.003
RC_BB, RC_TB = 2**(1/6), 2**(1/6)*SIG_T
V0 = np.sqrt(4.5)            # initial speed of every bath particle (non-canonical start)

@njit(cache=True)
def forces(x, X, L, nc, bb_on, fb, fT):
    N = x.shape[0]; fb[:] = 0.0; fT[:] = 0.0; pe = 0.0
    if bb_on:
        cs = L/nc
        head = -np.ones(nc*nc*nc, np.int64); nxt = -np.ones(N, np.int64)
        ci = np.empty((N, 3), np.int64)
        for i in range(N):
            for d in range(3):
                c = int(x[i, d]/cs)
                if c >= nc: c = nc - 1
                if c < 0: c = 0
                ci[i, d] = c
            k = (ci[i, 0]*nc + ci[i, 1])*nc + ci[i, 2]; nxt[i] = head[k]; head[k] = i
        rc2 = RC_BB*RC_BB
        for i in range(N):
            for a in range(-1, 2):
                for b in range(-1, 2):
                    for c in range(-1, 2):
                        k = (((ci[i, 0]+a) % nc)*nc + (ci[i, 1]+b) % nc)*nc + (ci[i, 2]+c) % nc
                        j = head[k]
                        while j >= 0:
                            if j > i:
                                dx = x[i, 0]-x[j, 0]; dy = x[i, 1]-x[j, 1]; dz = x[i, 2]-x[j, 2]
                                dx -= L*np.rint(dx/L); dy -= L*np.rint(dy/L); dz -= L*np.rint(dz/L)
                                r2 = dx*dx+dy*dy+dz*dz
                                if r2 < rc2:
                                    s6 = 1.0/(r2*r2*r2); ff = 24.0*s6*(2.0*s6-1.0)/r2
                                    pe += 4.0*s6*(s6-1.0)+1.0
                                    fb[i, 0] += ff*dx; fb[i, 1] += ff*dy; fb[i, 2] += ff*dz
                                    fb[j, 0] -= ff*dx; fb[j, 1] -= ff*dy; fb[j, 2] -= ff*dz
                            j = nxt[j]
    rc2 = RC_TB*RC_TB; s2 = SIG_T*SIG_T
    for i in range(N):
        dx = X[0]-x[i, 0]; dy = X[1]-x[i, 1]; dz = X[2]-x[i, 2]
        dx -= L*np.rint(dx/L); dy -= L*np.rint(dy/L); dz -= L*np.rint(dz/L)
        r2 = dx*dx+dy*dy+dz*dz
        if r2 < rc2:
            s6 = (s2/r2)**3; ff = 24.0*s6*(2.0*s6-1.0)/r2
            pe += 4.0*s6*(s6-1.0)+1.0
            fT[0] += ff*dx; fT[1] += ff*dy; fT[2] += ff*dz
            fb[i, 0] -= ff*dx; fb[i, 1] -= ff*dy; fb[i, 2] -= ff*dz
    return pe

@njit(cache=True)
def run(x, v, X, V, L, nc, bb_on, fpull, nsteps, every, Xu):
    """Velocity Verlet. Records tracer unwrapped position minus bath-COM displacement, and V_rel, every `every`."""
    N = x.shape[0]; fb = np.zeros_like(x); fT = np.zeros(3)
    forces(x, X, L, nc, bb_on, fb, fT)
    nrec = nsteps//every
    rec = np.empty((nrec, 7)); xb_com = np.zeros(3)
    for s in range(nsteps):
        for d in range(3):
            fTd = fT[d] + fpull
            V[d] += 0.5*DT*fTd/M
            for i in range(N):
                v[i, d] += 0.5*DT*(fb[i, d] - fpull/N)
        for d in range(3):
            X[d] += DT*V[d]; Xu[d] += DT*V[d]
            X[d] -= L*np.floor(X[d]/L)
            vc = 0.0
            for i in range(N):
                x[i, d] += DT*v[i, d]; vc += v[i, d]
                x[i, d] -= L*np.floor(x[i, d]/L)
            xb_com[d] += DT*vc/N
        forces(x, X, L, nc, bb_on, fb, fT)
        for d in range(3):
            fTd = fT[d] + fpull
            V[d] += 0.5*DT*fTd/M
            for i in range(N):
                v[i, d] += 0.5*DT*(fb[i, d] - fpull/N)
        if (s+1) % every == 0:
            r = (s+1)//every - 1
            ke = 0.0
            for d in range(3):
                vc = 0.0
                for i in range(N): vc += v[i, d]
                vc /= N
                rec[r, d] = Xu[d] - xb_com[d]; rec[r, 3+d] = V[d] - vc
                for i in range(N): ke += (v[i, d]-vc)**2
            rec[r, 6] = ke/(3*N)
    return rec

def init(seed, nside=10):
    rng = np.random.default_rng(seed)
    L = (nside**3/RHO)**(1/3); a = L/nside
    g = (np.indices((nside,)*3).reshape(3, -1).T + 0.5)*a
    X = np.full(3, L/2 + 0.01)
    d = g - X; d -= L*np.rint(d/L)
    x = g[np.linalg.norm(d, axis=1) > 1.1*RC_TB].copy()
    u = rng.normal(size=x.shape); u /= np.linalg.norm(u, axis=1)[:, None]
    v = V0*u; v -= v.mean(0)                     # zero bath momentum; tracer at rest
    return x, v, X, np.zeros(3), L

def kurt(a): a = a - a.mean(); return (a**4).mean()/(a**2).mean()**2

def job(args):
    seed, bb_on, fpull, t_eq, t_prod = args
    x, v, X, V, L = init(seed); nc = int(L/RC_BB)
    k0 = kurt(v.ravel())
    run(x, v, X, V, L, nc, bb_on, 0.0, int(t_eq/DT), 100, np.zeros(3))
    k_eq = kurt((v - v.mean(0)).ravel()); vb = (v - v.mean(0)).ravel().copy()
    rec = run(x, v, X, V, L, nc, bb_on, fpull, int(t_prod/DT), 10, np.zeros(3)) if t_prod > 0 else None
    return dict(seed=seed, k0=k0, k_eq=k_eq, vb=vb, rec=rec, N=x.shape[0])

if __name__ == "__main__":
    t0 = time.time(); log = lambda *a: print(*a, flush=True)
    def check(name, ok, msg):
        log(("PASS " if ok else "FAIL ") + name + ": " + msg)
        return ok
    if "--time" in sys.argv:
        job((0, True, 0.0, 0.3, 0)); t1 = time.time(); job((0, True, 0.0, 3.0, 0))
        log(f"timing: {(time.time()-t1)/3.0:.2f} s per time unit per copy"); sys.exit()
    T_EQ, T_PROD, NCOPY, FPULL, T_PULL = 200.0, 1500.0, 12, 0.5, 1500.0
    with Pool(12) as pool:
        eq = pool.map(job, [(s, True, 0.0, T_EQ, T_PROD) for s in range(NCOPY)])
        ctl = pool.map(job, [(100+s, False, 0.0, T_EQ, 0) for s in range(4)])
        pl = pool.map(job, [(200+s, True, FPULL, T_EQ, T_PULL) for s in range(NCOPY)])
    log(f"N bath = {eq[0]['N']}, M = {M}, rho = {RHO}, dt = {DT}; {NCOPY} copies x {T_PROD} t.u. equilibrium, "
        f"{NCOPY} x {T_PULL} pulled (f = {FPULL}); wall {time.time()-t0:.0f} s")
    # G1
    k0 = np.mean([r['k0'] for r in eq]); keq = kurt(np.concatenate([r['vb'] for r in eq]))
    kc = kurt(np.concatenate([r['vb'] for r in ctl]))
    g1 = check("G1", abs(keq - 3) < 0.05 and kc < 2.2,
               f"bath kurtosis {k0:.3f} (start) -> {keq:.3f} (interacting); ideal-gas control {kc:.3f}")
    # G2
    recs = [r['rec'] for r in eq]; dts = 10*DT
    kT = np.mean([r[:, 6].mean() for r in recs])
    kT_tr = M*np.mean([(r[:, 3:6]**2).mean() for r in recs])
    g2 = check("G2", abs(kT_tr/kT - 1) < 0.03, f"emergent kT (bath) = {kT:.4f}; tracer M<V^2>/3 = {kT_tr:.4f} "
               f"(ratio {kT_tr/kT:.4f})")
    # MSD, VACF
    nl = int(80/dts); lags = np.arange(1, nl)
    msd = np.zeros(nl - 1); vacf = np.zeros(nl)
    for r in recs:
        P, Vr = r[:, :3], r[:, 3:6]
        for j, l in enumerate(lags): msd[j] += ((P[l:] - P[:-l])**2).sum(1).mean()/len(recs)
        n = len(Vr); F = np.fft.rfft(Vr, 2*n, axis=0)
        ac = np.fft.irfft(F*np.conj(F), axis=0)[:nl].sum(1)/np.arange(n, n - nl, -1)
        vacf += ac/len(recs)
    tl = lags*dts
    # per-copy D for an error bar
    def Dfit(m): sel = (tl >= 20) & (tl <= 60); return np.polyfit(tl[sel], m[sel], 1)[0]/6
    D = Dfit(msd)
    Dc = []
    for r in recs:
        P = r[:, :3]; m = np.array([((P[l:] - P[:-l])**2).sum(1).mean() for l in lags]); Dc.append(Dfit(m))
    gam = kT/(M*D)
    # mobility from pulled runs
    kT_p = np.mean([r['rec'][:, 6].mean() for r in pl])
    vd = np.array([r['rec'][:, 3].mean() for r in pl]); mu = vd.mean()/FPULL
    vperp = np.array([r['rec'][:, 4:6].mean() for r in pl])
    log(f"D = {D:.5f} +/- {np.std(Dc)/np.sqrt(len(Dc)):.5f} (MSD slope, lags 20-60); gamma = kT/(M D) = {gam:.4f} "
        f"(1/gamma = {1/gam:.2f})")
    log(f"pulled: drift <V_rel,x> = {vd.mean():.5f} +/- {vd.std()/np.sqrt(len(vd)):.5f} (transverse {vperp.mean():+.5f}); "
        f"mu = {mu:.4f}; kT during pull = {kT_p:.4f} (heating {kT_p/kT-1:+.3%})")
    ein = D/(mu*kT_p)
    err = np.hypot(np.std(Dc)/np.sqrt(len(Dc))/D, vd.std()/np.sqrt(len(vd))/vd.mean())
    g3 = check("G3", abs(ein - 1) < 0.10, f"Einstein D/(mu kT) = {ein:.4f} +/- {err:.4f} (stat.)")
    # G4
    lg = int(round(10/gam/dts))
    disp = np.concatenate([(r[lg:, :3] - r[:-lg, :3])[::lg].ravel() for r in recs])
    kd = kurt(disp)
    g4 = check("G4", abs(kd - 3) < 0.15, f"displacement kurtosis at lag 10/gamma = {10/gam:.1f}: {kd:.3f} "
               f"(n = {disp.size})")
    # report only
    tv = np.arange(nl)*dts; c = vacf/vacf[0]
    for t in [0.5/gam, 1/gam, 2/gam, 3/gam]:
        i = int(round(t/dts)); log(f"  VACF(t={t:6.2f}) = {c[i]:+.4f}   exp(-gamma t) = {np.exp(-gam*t):.4f}")
    log(f"  Green-Kubo D = int VACF/3 (to 80) = {np.trapezoid(vacf, tv)/3:.5f}; implied Langevin noise 2*gamma*M*kT "
        f"= {2*gam*M*kT:.4f}")
    ok = g1 and g2 and g3 and g4
    log(("ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED") + f" ({time.time()-t0:.0f} s)")
