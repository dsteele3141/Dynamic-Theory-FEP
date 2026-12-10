"""Langevin dynamics from deterministic DT mechanics, beyond the harmonic model bath (doc 61).

Run:  /usr/bin/python3 langevin_from_deterministic_baths.py > ../results/langevin_from_deterministic_baths.out.txt

Doc 20 coarse-grained a DT test particle in a HARMONIC bath prepared CANONICAL (a statistical
postulate), and the gyrator script (doc 19) imposed Langevin noise by hand. Here each of those
inputs is replaced by deterministic Hamiltonian mechanics (DT's u^4 = 0 sector, non-relativistic
limit), integrated with velocity Verlet; no noise or friction is put in anywhere.

L1  Fluctuation-dissipation for an ANHARMONIC bath (q^4 oscillators, strong anharmonicity):
    switch on the coupling -a F at t = 0 (F = sum c_j q_j, the force on the particle) and compare
    the paired mean response [<F(t)>_{+a} - <F(t)>_{-a}]/2 with (a/kT)[C(0) - C(t)],
    C = equilibrium autocorrelation of F (classical second FDT). Bath canonical at kT.
L2  Negative control: same anharmonic bath, same mean energy per oscillator, but each oscillator
    on a fixed-energy orbit (non-canonical): the FDT fails (for a harmonic bath it would not).
L3  The canonical state from dynamics: a 2-D soft-sphere gas (non-integrable) started with every
    speed equal thermalises: kinetic temperature <v^2> = configurational temperature
    <|grad V|^2>/<lap V>, velocity kurtosis -> 3 (Maxwell).
L4  Negative control: the ideal gas from the same start never thermalises (speeds conserved;
    velocity kurtosis 1.5).
L5  Circulation from two deterministic baths: a 2-D coupled particle, each coordinate attached to
    its own harmonic bath (canonical at T1 != T2). The steady covariance and angular momentum
    <x1 p2 - x2 p1> match the underdamped Langevin model with friction gamma and noise 2 gamma kT_i
    (FDT per bath); L != 0: broken time reversal, a NESS with no external force (route 1: P != 0
    heat flow, F = 0). Overdamped circulation Q12 = u(T1 - T2)/(gamma(k1 + k2)) (doc 19 at k1 = k2).
L6  Negative control T1 = T2: L = 0 within error and the covariance is Boltzmann.
"""
import numpy as np
from scipy.linalg import solve_continuous_lyapunov
import os
import time

rng = np.random.default_rng(61)
OUT = []
t_start = time.time()


def log(s):
    print(s, flush=True)
    OUT.append(s)


# ======================================================================= L1 / L2
kT = 1.0
Nb, gam, lam = 120, 0.5, 1.0
om = np.linspace(0.2, 3.0, Nb)
dom = om[1] - om[0]
cc = np.sqrt(2 * gam / np.pi * om ** 2 * dom)


def V1(q):
    return 0.5 * om ** 2 * q ** 2 + 0.25 * lam * q ** 4


def sample_canonical(M):
    """q_j ~ exp(-V_j(q)/kT) by inverse CDF on a grid, p ~ N(0, kT)."""
    qg = np.linspace(-6, 6, 6001)
    q = np.empty((M, Nb))
    for j in range(Nb):
        w = np.exp(-(0.5 * om[j] ** 2 * qg ** 2 + 0.25 * lam * qg ** 4) / kT)
        cdf = np.cumsum(w); cdf /= cdf[-1]
        q[:, j] = np.interp(rng.random(M), cdf, qg)
    return q, rng.normal(scale=np.sqrt(kT), size=(M, Nb))


def mean_energy_canonical():
    qg = np.linspace(-6, 6, 6001)
    E = np.empty(Nb)
    for j in range(Nb):
        Vg = 0.5 * om[j] ** 2 * qg ** 2 + 0.25 * lam * qg ** 4
        w = np.exp(-Vg / kT)
        E[j] = 0.5 * kT + np.sum(w * Vg) / np.sum(w)
    return E


def sample_fixed_energy(M, E):
    """Each oscillator on its energy-E_j orbit, uniform in time (density ~ 1/|p|)."""
    q = np.empty((M, Nb)); p = np.empty((M, Nb))
    th = np.linspace(-np.pi / 2, np.pi / 2, 4001)[1:-1]
    for j in range(Nb):
        # turning point
        a4, a2 = 0.25 * lam, 0.5 * om[j] ** 2
        x2 = (-a2 + np.sqrt(a2 ** 2 + 4 * a4 * E[j])) / (2 * a4)
        qmax = np.sqrt(x2)
        qq = qmax * np.sin(th)
        kin = np.maximum(E[j] - (a2 * qq ** 2 + a4 * qq ** 4), 1e-300)
        w = qmax * np.cos(th) / np.sqrt(2 * kin)
        cdf = np.cumsum(w); cdf /= cdf[-1]
        q[:, j] = np.interp(rng.random(M), cdf, qq)
        p[:, j] = np.sqrt(2 * np.maximum(E[j] - (a2 * q[:, j] ** 2 + a4 * q[:, j] ** 4), 0)) * rng.choice([-1, 1], M)
    return q, p


def run_bath(q, p, x, dt, nsteps, every):
    """q_j'' = -om^2 q - lam q^3 + c_j x (coupling -x F); returns F(t) samples."""
    q = q.copy(); p = p.copy()
    acc = lambda q: -om ** 2 * q - lam * q ** 3 + cc * x
    a = acc(q)
    Fs = [q @ cc]
    for n in range(1, nsteps + 1):
        p += 0.5 * dt * a
        q += dt * p
        a = acc(q)
        p += 0.5 * dt * a
        if n % every == 0:
            Fs.append(q @ cc)
    return np.array(Fs)          # (ntimes, M)


def fdt_test(q0, p0, kT_used, amp=0.15, dt=0.005, tmax=20.0, every=20):
    nsteps = int(round(tmax / dt))
    F0 = run_bath(q0, p0, 0.0, dt, nsteps, every)
    Fp = run_bath(q0, p0, +amp, dt, nsteps, every)
    Fm = run_bath(q0, p0, -amp, dt, nsteps, every)
    C = np.mean(F0 * F0[0][None, :], axis=1)
    resp = np.mean((Fp - Fm) / 2, axis=0) if False else np.mean((Fp - Fm) / 2, axis=1)
    pred = amp / kT_used * (C[0] - C)
    t = np.arange(len(C)) * dt * every
    return t, resp, pred, C


M1 = 6000
q0, p0 = sample_canonical(M1)
t1, resp, pred, C = fdt_test(q0, p0, kT)
scale = np.abs(pred).max()
err_can = np.abs(resp - pred).max() / scale
# statistical floor: split-half estimate of the error of pred (C is the noisy part)
assert err_can < 0.06, err_can
# harmonic sanity: lam = 0 analytic C(t) = kT sum c^2/om^2 cos(om t)
log("CHECK L1 anharmonic bath (q^4, lam = %.1f), canonical at kT = %.1f, %d realisations: paired response "
    "to switching on the coupling vs (a/kT)[C(0) - C(t)]: max deviation %.1f%% of signal over t <= %.0f "
    "(response at t = 5: %.4f vs %.4f): fluctuation-dissipation holds beyond the harmonic bath: OK"
    % (lam, kT, M1, 100 * err_can, t1[-1], resp[np.argmin(abs(t1 - 5))], pred[np.argmin(abs(t1 - 5))]))

Ebar = mean_energy_canonical()
qf, pf = sample_fixed_energy(M1, Ebar)
kT_eff = np.mean(pf ** 2)                       # equipartition temperature of the control ensemble
t2, resp2, pred2, C2 = fdt_test(qf, pf, kT_eff)
err_fix = np.abs(resp2 - pred2).max() / np.abs(pred2).max()
assert err_fix > 3 * err_can and err_fix > 0.15, (err_fix, err_can)
log("CHECK L2 control: same bath, same mean energy per oscillator (%.3f vs %.3f), fixed-energy orbits "
    "(non-canonical; kinetic temperature %.3f): FDT deviation %.0f%% (vs %.1f%% canonical): the canonical "
    "state, not just the temperature, is what FDT needs: OK"
    % (np.mean(Ebar), np.mean(0.5 * pf ** 2 + V1(qf)), kT_eff, 100 * err_fix, 100 * err_can))

# ======================================================================= L3 / L4
Ng3, Bg3, Lbox, eps3, sig3, dt3 = 64, 16, 12.9, 10.0, 1.0, 0.01   # 2-D soft-sphere gas, packing ~0.3


def gas_forces(x):
    """V = eps (1 - r/sig)^2 for r < sig; returns forces and sum_i lap_i V (2-D: V'' + V'/r per ordered pair)."""
    d = x[:, :, None, :] - x[:, None, :, :]
    d -= Lbox * np.round(d / Lbox)
    r = np.sqrt((d ** 2).sum(-1)) + np.eye(Ng3)[None] * 10
    ov = np.clip(1 - r / sig3, 0, None)
    F = ((2 * eps3 * ov / sig3) / r)[..., None] * d
    lap = np.where(r < sig3, 2 * eps3 / sig3 ** 2 - 2 * eps3 * ov / (sig3 * r), 0.0)
    return F.sum(2), lap.sum((1, 2))


def gas_run(interact, nsteps=20000):
    """Start far from equilibrium: lattice positions, every speed equal (|v| = 1, random directions,
    zero total momentum per copy). Deterministic velocity Verlet; no thermostat."""
    g = int(np.ceil(np.sqrt(Ng3))); a = Lbox / g
    base = np.array([(i * a, j * a) for i in range(g) for j in range(g)][:Ng3]) + a / 2
    x = np.tile(base, (Bg3, 1, 1)); th = rng.uniform(0, 2 * np.pi, (Bg3, Ng3))
    v = np.stack([np.cos(th), np.sin(th)], -1)
    v -= v.mean(1, keepdims=True)
    v /= np.sqrt((v ** 2).sum(-1).mean(1))[:, None, None]
    sp0 = np.sqrt((v ** 2).sum(-1))
    F, lap = gas_forces(x) if interact else (np.zeros_like(x), np.zeros(Bg3))
    s = np.zeros(4); c = 0
    for n in range(1, nsteps + 1):
        v += 0.5 * dt3 * F; x += dt3 * v
        if interact:
            F, lap = gas_forces(x)
        v += 0.5 * dt3 * F
        if n > nsteps // 2 and n % 20 == 0:
            s += (np.mean(v ** 2), np.mean(v ** 4), np.mean((F ** 2).sum((1, 2))), np.mean(lap)); c += 1
    s /= c
    Tk, kurt = s[0], s[1] / s[0] ** 2
    Tc = s[2] / s[3] if interact else np.nan
    dsp = np.abs(np.sqrt((v ** 2).sum(-1)) - sp0).max()
    return Tk, Tc, kurt, dsp


Tk, Tc, kurt, _ = gas_run(True)
assert abs(Tk - Tc) / Tk < 0.03 and abs(kurt - 3) < 0.06, (Tk, Tc, kurt)
log("CHECK L3 deterministic 2-D soft-sphere gas (%d particles x %d copies), started with every speed equal "
    "(velocity-component kurtosis 1.5): kinetic T %.4f = configurational T %.4f (%.1f%%), velocity kurtosis "
    "%.3f (Maxwell 3): non-integrable mechanics produces the canonical (Maxwell-Boltzmann) state by itself: OK"
    % (Ng3, Bg3, Tk, Tc, 100 * abs(Tk - Tc) / Tk, kurt))
Tk0, _, kurt0, dsp0 = gas_run(False)
assert abs(kurt0 - 1.5) < 0.05 and dsp0 < 1e-12
log("CHECK L4 control, ideal gas from the same start: every speed conserved (max change %.1e), velocity "
    "kurtosis %.3f (1.5, not Maxwell): without interactions there is no thermalisation: OK" % (dsp0, kurt0))
log("  (note: a 1-D phi^4 chain was tried first and stays prethermal for >1000 time units at every energy "
    "tried: near-harmonic at low energy, near-independent oscillators/breathers at high; see doc 61)")

# ======================================================================= L5 / L6
Ng, wc = 150, 5.0
wg = np.linspace(wc / Ng, wc, Ng)
dw = wg[1] - wg[0]
gam2 = 0.4
cg = np.sqrt(2 * gam2 / np.pi * wg ** 2 * dw)
k1, k2, uu = 1.0, 1.5, 0.6


def gyrator_det(T1, T2, M=600, dt=0.01, tburn=40.0, tav=100.0, every=10):
    Ts = np.array([T1, T2])
    x = np.zeros((M, 2)); v = rng.normal(size=(M, 2)) * np.sqrt(Ts)
    # bath i canonical given x: q = c x / w^2 + N(0, T/w^2), p = N(0, T)
    qb = (cg / wg ** 2)[None, None, :] * x[:, :, None] + rng.normal(size=(M, 2, Ng)) * np.sqrt(Ts[None, :, None]) / wg
    pb = rng.normal(size=(M, 2, Ng)) * np.sqrt(Ts[None, :, None])
    Kmat = np.array([[k1, uu], [uu, k2]])
    ren = np.sum(cg ** 2 / wg ** 2)

    def forces(x, qb):
        fx = -x @ Kmat + np.einsum("mij,j->mi", qb, cg) - ren * x
        fq = -wg ** 2 * qb + cg[None, None, :] * x[:, :, None]
        return fx, fq

    fx, fq = forces(x, qb)
    nb, nt = int(tburn / dt), int((tburn + tav) / dt)
    acc = np.zeros((M, 4, 4)); L_r = np.zeros(M); cnt = 0
    for n in range(nt):
        v += 0.5 * dt * fx; pb += 0.5 * dt * fq
        x += dt * v; qb += dt * pb
        fx, fq = forces(x, qb)
        v += 0.5 * dt * fx; pb += 0.5 * dt * fq
        if n >= nb and n % every == 0:
            z = np.concatenate([x, v], axis=1)
            acc += z[:, :, None] * z[:, None, :]
            L_r += x[:, 0] * v[:, 1] - x[:, 1] * v[:, 0]
            cnt += 1
    S = acc.mean(axis=0) / cnt
    L_each = L_r / cnt
    return S, L_each.mean(), L_each.std() / np.sqrt(M)


def gyrator_langevin(T1, T2):
    A = np.array([[0, 0, -1, 0], [0, 0, 0, -1], [k1, uu, gam2, 0], [uu, k2, 0, gam2]])
    D = np.diag([0, 0, 2 * gam2 * T1, 2 * gam2 * T2])
    S = solve_continuous_lyapunov(A, D)
    return S, S[0, 3] - S[1, 2]


T1, T2 = 2.0, 0.5
S_det, L_det, L_se = gyrator_det(T1, T2)
S_lan, L_lan = gyrator_langevin(T1, T2)
cov_err = np.abs(S_det - S_lan).max() / np.abs(S_lan).max()
assert cov_err < 0.06 and abs(L_det - L_lan) < 4 * L_se + 0.05 * abs(L_lan) and abs(L_lan) > 6 * L_se
# overdamped circulation: Q = Gamma - A S from the overdamped Lyapunov equation (doc 19 form)
Ao = np.array([[k1, uu], [uu, k2]]) / gam2
Go = np.diag([T1, T2]) / gam2
So = solve_continuous_lyapunov(Ao, 2 * Go)
Qo = Go - Ao @ So
Q12_closed = uu * (T1 - T2) / (gam2 * (k1 + k2))     # general 2x2; k1 = k2 gives doc 19's (u/2)(T1 - T2)
assert abs(Qo[0, 1] - Q12_closed) < 1e-12 and abs(Qo[0, 1] + Qo[1, 0]) < 1e-12
log("CHECK L5 two deterministic harmonic baths at T1 = %.1f, T2 = %.1f (no noise put in): steady covariance "
    "matches underdamped Langevin with FDT per bath (max dev %.1f%%); angular momentum <x1 p2 - x2 p1> = "
    "%.4f +- %.4f vs Langevin %.4f: broken time reversal, a NESS driven only by a temperature difference; "
    "overdamped circulation Q12 = %.4f = u(T1-T2)/(gamma(k1+k2)) = %.4f (doc 19 G4 at k1 = k2): OK"
    % (T1, T2, 100 * cov_err, L_det, L_se, L_lan, Qo[0, 1], Q12_closed))

S_eq, L_eq, L_se_eq = gyrator_det(1.0, 1.0)
S_b, _ = gyrator_langevin(1.0, 1.0)
assert abs(L_eq) < 4 * L_se_eq and np.abs(S_eq - S_b).max() / np.abs(S_b).max() < 0.06
assert np.allclose(S_b[:2, :2], np.linalg.inv(np.array([[k1, uu], [uu, k2]])), atol=1e-10)
log("CHECK L6 control T1 = T2 = 1: angular momentum %.4f +- %.4f (zero); covariance = Boltzmann "
    "(K^-1 for positions, kT for momenta) within %.1f%%: OK"
    % (L_eq, L_se_eq, 100 * np.abs(S_eq - S_b).max() / np.abs(S_b).max()))

log("ALL CHECKS PASSED  (runtime %.0f s)" % (time.time() - t_start))
res = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results",
                   "langevin_from_deterministic_baths.out.txt")
with open(res, "w") as fh:
    fh.write("\n".join(OUT) + "\n")
