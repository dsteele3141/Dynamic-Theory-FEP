"""Prediction N1: sub-threshold circulation predicts the onset frequency of a chemical clock (doc 50).

Run:  /usr/bin/python3 n1_onset_frequency.py > ../results/n1_onset_frequency.out.txt

Model: the reversible Brusselator of doc 44 (b = 3, cycle affinity alpha; Hopf at alpha_c).
Experiment simulated: below threshold, record the two concentrations of a chemical Langevin
(system-size Omega) process and estimate, from the time series alone,
  Sigma (equal-time covariance), J = logm(C(tau) Sigma^-1)/tau, and from J Sigma = Q - D:
  D = -sym(J Sigma), circulation Q = antisym(J Sigma), q = Q_xy.
Then det J = (det D + q^2) / det Sigma and tr J are extrapolated in alpha to tr J = 0 (predicted
alpha_c), and omega_c = sqrt(det J) there. Compared with the frequency of the limit cycle that
appears above alpha_c (deterministic, extrapolated to zero amplitude).

N1a Exact identity: for the LNA at each sub-threshold alpha, det J = (det D + q^2)/det Sigma, and
    the eigenvalue frequency is omega^2 = det J - (tr J / 2)^2. With q = 0 (negative control,
    J0 = -D Sigma^-1) the eigenvalues are real: no oscillation is predicted at all.
N1b Measurement: estimates of q, tr J, det J from simulated series (alpha = 0.8, 0.9, 0.95 alpha_c)
    agree with the exact LNA values (relative error < 10%).
N1c Prediction: the extrapolated onset (alpha_c, omega_c) from the measured values matches the
    true Hopf point and the limit-cycle frequency at onset within 3%. Negative controls: the q = 0
    prediction (omega = 0) and the far-above-threshold frequency (1.5 alpha_c) both miss by > 15%.
"""
import numpy as np
from scipy.optimize import fsolve, brentq
from scipy.linalg import solve_continuous_lyapunov, logm
from scipy.integrate import solve_ivp
import warnings
warnings.filterwarnings("ignore", category=RuntimeWarning)

a, k1m, k2m, b = 1.0, 0.1, 0.1, 3.0
nu = np.array([[1, 0], [1, -1], [-1, 1], [-1, 0]], float)


def fluxes(z, al):
    x, y = z[0], z[1]
    k4m, k3m = a / k1m * np.exp(-al), b / k2m * np.exp(-al)
    return (np.array([a + 0 * x, x * x * y, b * x, x]),
            np.array([k1m * x, k2m * x**3, k3m * y, k4m + 0 * x]))


def field(z, al):
    wp, wm = fluxes(z, al)
    return nu.T @ (wp - wm)


def fixed_point(al, steps=60):
    z = fsolve(field, np.array([a / k1m, 1.0]), args=(0.0,), xtol=1e-12)
    for s in np.linspace(0, al, steps)[1:]:
        z = fsolve(field, z, args=(s,), xtol=1e-12)
    return z


def diffusion(z, al):
    wp, wm = fluxes(z, al)
    return 0.5 * np.einsum("ri,rj,r...->ij...", nu, nu, wp + wm)


def lna(al, h=1e-7):
    z = fixed_point(al)
    J = np.column_stack([(field(z + e, al) - field(z - e, al)) / (2 * h) for e in np.eye(2) * h])
    D = diffusion(z, al)
    Sig = solve_continuous_lyapunov(J, -2 * D)
    return z, J, D, Sig


def decompose(J, Sig):
    M = J @ Sig
    return -(M + M.T) / 2, (M - M.T) / 2                       # D, Q


maxre = lambda al: max(np.linalg.eigvals(lna(al)[1]).real)
al_c = brentq(maxre, 4.0, 6.0, xtol=1e-10)
w_c_lin = abs(np.linalg.eigvals(lna(al_c)[1]).imag).max()
FR = (0.8, 0.9, 0.95)

# N1a
rows = []
for f in FR:
    z, J, D, Sig = lna(f * al_c)
    Dm, Q = decompose(J, Sig)
    q = Q[0, 1]
    detJ = (np.linalg.det(D) + q**2) / np.linalg.det(Sig)
    ev = np.linalg.eigvals(J)
    J0 = -D @ np.linalg.inv(Sig)
    ev0 = np.linalg.eigvals(J0)
    assert np.allclose(Dm, D, atol=1e-8) and abs(detJ / np.linalg.det(J) - 1) < 1e-8, "N1a failed: identity"
    assert abs(abs(ev.imag).max()**2 - (detJ - np.trace(J)**2 / 4)) < 1e-8, "N1a failed: frequency"
    assert np.all(np.abs(ev0.imag) < 1e-12) and np.all(ev0.real < 0), "N1a failed: q = 0 control"
    rows.append((f, q, np.trace(J), detJ, abs(ev.imag).max()))
print(f"      Hopf: alpha_c = {al_c:.4f}, linear frequency at onset {w_c_lin:.4f}")
print("CHECK N1a exact: det J = (det D + q^2)/det Sigma, omega^2 = det J - (tr J/2)^2 at alpha/alpha_c = "
      + ", ".join(f"{f} (q {q:.2f}, omega {w:.3f})" for f, q, t, d, w in rows)
      + "; with q = 0 the eigenvalues are real (no oscillation predicted): OK")


# N1b: chemical Langevin simulation, estimates from the series only
def measure(al, Omega=1e5, N=400, T=300.0, dt=5e-3, sub=10, burn=50.0, tau=0.5, seed=0):
    rng = np.random.default_rng(seed)
    z = np.repeat(fixed_point(al)[:, None], N, axis=1)
    nsteps, nburn = int(T / dt), int(burn / dt)
    out = np.empty(((nsteps - nburn) // sub + 1, 2, N)); k = 0
    for n in range(nsteps):
        d = diffusion(z, al) * (2 * dt / Omega)
        l11 = np.sqrt(d[0, 0]); l21 = d[1, 0] / l11; l22 = np.sqrt(d[1, 1] - l21**2)
        w = rng.standard_normal((2, N))
        z = z + field(z, al) * dt + np.array([l11 * w[0], l21 * w[0] + l22 * w[1]])
        if n >= nburn and (n - nburn) % sub == 0:
            out[k] = z; k += 1
    X = out[:k] - out[:k].mean(axis=(0, 2), keepdims=True)
    X = X * np.sqrt(Omega)                                          # report in LNA units
    lag = int(round(tau / (dt * sub)))
    Sig = np.einsum("tin,tjn->ij", X, X) / (X.shape[0] * N)
    C = np.einsum("tin,tjn->ij", X[lag:], X[:-lag]) / ((X.shape[0] - lag) * N)
    J = np.real(logm(C @ np.linalg.inv(Sig))) / tau
    D, Q = decompose(J, Sig)
    return Q[0, 1], np.trace(J), (np.linalg.det(D) + Q[0, 1]**2) / np.linalg.det(Sig)


meas = [measure(f * al_c, seed=i) for i, f in enumerate(FR)]
errs = []
for (f, q, t, d, w), (qm, tm, dm) in zip(rows, meas):
    errs.append(max(abs(qm / q - 1), abs(tm / t - 1), abs(dm / d - 1)))
assert max(errs) < 0.10, f"N1b failed {meas} {errs}"
print("CHECK N1b estimates from simulated series (Omega = 1e5): (q, tr J, det J) measured vs exact: "
      + "; ".join(f"{f}: ({qm:.2f}, {tm:.3f}, {dm:.3f}) vs ({q:.2f}, {t:.3f}, {d:.3f})"
                  for (f, q, t, d, w), (qm, tm, dm) in zip(rows, meas))
      + f"; max rel. error {max(errs):.3f}: OK")


# N1c: extrapolate to the onset and compare with the limit cycle
def onset(trs, dets):
    pt = np.polyfit(FR, trs, 2); pd = np.polyfit(FR, dets, 2)
    r = np.roots(pt); r = r[np.isreal(r)].real
    fc = r[np.argmin(abs(r - 1))]
    return fc, np.sqrt(np.polyval(pd, fc))


def cycle_omega(al, T=3000.0):
    z0 = fixed_point(al) * np.array([1.02, 0.98])
    s = solve_ivp(lambda t, z: field(z, al), (0, T), z0, method="LSODA", rtol=1e-10, atol=1e-12,
                  dense_output=True)
    ts = np.linspace(0.8 * T, T, 200000); xs = s.sol(ts)[0]; m = xs.mean()
    up = np.where((xs[:-1] < m) & (xs[1:] >= m))[0]
    tc = ts[up] - (xs[up] - m) / (xs[up + 1] - xs[up]) * (ts[1] - ts[0])
    return 2 * np.pi / np.mean(np.diff(tc))


fc_ex, wc_ex = onset([r[2] for r in rows], [r[3] for r in rows])
fc_m, wc_m = onset([m[1] for m in meas], [m[2] for m in meas])
w_cyc = [cycle_omega(f * al_c) for f in (1.005, 1.01)]
w_true = 2 * w_cyc[0] - w_cyc[1]                                  # zero-amplitude extrapolation
w_far = cycle_omega(1.5 * al_c)
assert abs(w_true / w_c_lin - 1) < 0.005, "N1c failed: Hopf frequency"
assert abs(fc_m - 1) < 0.03 and abs(wc_m / w_true - 1) < 0.03, f"N1c failed {fc_m} {wc_m} {w_true}"
assert abs(w_far / wc_m - 1) > 0.15, "N1c failed: far-from-onset control"
print(f"CHECK N1c onset prediction from sub-threshold data: alpha_c / true = {fc_m:.3f} (exact LNA "
      f"{fc_ex:.3f}), omega_c = {wc_m:.3f} (exact LNA {wc_ex:.3f}) vs limit-cycle frequency at onset "
      f"{w_true:.3f} ({100 * (wc_m / w_true - 1):+.1f}%); controls: q = 0 predicts omega = 0 (-100%), "
      f"far above onset omega = {w_far:.3f} ({100 * (w_far / wc_m - 1):+.0f}%): OK")
print("ALL CHECKS PASSED")
