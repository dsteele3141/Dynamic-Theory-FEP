#!/usr/bin/env python3
"""Doc 74: ergodicity of the spine's Langevin layer -- what can be proved, with constants checked.

Model (overdamped, as on the spine):  dx = -(Gamma - Q) grad W dt + sqrt(2 Gamma) dB,
constant Gamma > 0, constant antisymmetric Q, invariant density pi ~ exp(-W).

Checks
E1  1-D double well of docs 72/73 (dx = 2(x - x^3) dt + dW, i.e. W = x^4 - 2x^2, Gamma = 1/2):
    (a) Foster-Lyapunov drift: V = 1 + x^2 gives LV <= -V + 57/16 everywhere (exact constant);
        V = exp(W/2) gives LV = (Gamma/2) e^{W/2}(W'' - W'^2/2) -> -infinity relative to V;
    (b) Holley-Stroock + Bakry-Emery lower bound on the spectral gap: W = W_c + bounded with W_c'' >= rho,
        lambda >= Gamma rho exp(-osc); optimal split s* = (1+sqrt3)/2 gives lambda_lb = 0.113;
    (c) Rayleigh upper bounds (g = x, g = tanh(cx));
    (d) numerical gap of the generator (square-root-approximation chain, exact discrete detailed balance)
        converges under refinement and box enlargement and lies inside [lb, ub].
E2  CONTROL (should fail): heavy-tailed pi ~ 1/(1+x^2): drift condition fails (W'' - W'^2/2 -> 0) and the
    box gap collapses as the box grows (no spectral gap), unlike E1.
E3  CONTROL (should fail): dropping the exp(-osc) factor (lambda >= Gamma rho_outside) overestimates the gap.
E4  2-D nonreversible (Q != 0), non-Gaussian W = x1^4 - 2x1^2 + x2^2 + x1 x2/2:
    (a) the chain with a discrete stream-function circulation keeps pi invariant exactly;
    (b) THEOREM: every nonzero eigenvalue mu of the nonreversible generator has Re(-mu) >= lambda_rev,
        the reversible (Q = 0) gap with the same pi and Gamma; checked for q = 1, 3 (all eigenvalues);
    (c) Lyapunov V = exp(W/2) works for every Q (the Q-term drops out of LV);
    (d) CONTROL (should fail): a circulation that is not divergence-free does not keep pi invariant.
E5  Doc 61 L5 gyrator (linear; the source of Q on the spine):
    (a) overdamped: exact gap = lambda_min(K)/gamma (OU spectrum), >= lambda_rev; Helmholtz Q12 matches
        u(T1-T2)/(gamma(k1+k2)); the discretised 2-D chain's gap converges to the exact value;
    (b) underdamped (degenerate noise): drift eigenvalues Re > 0 and Kalman rank 4 (hypoelliptic) ->
        unique Gaussian NESS, gap = min Re eig(A);
    (c) CONTROL (should fail): u^2 > k1 k2 -> no invariant density (indefinite K).
"""
import time
import numpy as np
import scipy.linalg as sla
import scipy.sparse as sp
import scipy.sparse.linalg as spla

t0 = time.time()
rng = np.random.default_rng(74)
OUT = []


def log(s):
    print(s, flush=True)
    OUT.append(s)


def check(cond, msg):
    if not cond:
        log("FAIL " + msg)
        raise SystemExit("FAIL " + msg)
    log("CHECK " + msg + " : OK")


# ---------------------------------------------------------------- 1-D tools
def gap1d(Wf, L, n, Gam):
    """Reversible SQRA chain on [-L, L]; returns the smallest nonzero eigenvalue of -generator."""
    x = np.linspace(-L, L, n)
    h = x[1] - x[0]
    W = Wf(x)
    c = Gam / h ** 2
    up = np.exp(0.5 * (W[:-1] - W[1:]))     # sqrt(pi_{i+1}/pi_i)
    dn = np.exp(0.5 * (W[1:] - W[:-1]))     # sqrt(pi_i/pi_{i+1})
    diag = np.zeros(n)
    diag[:-1] += c * up
    diag[1:] += c * dn
    off = -c * np.ones(n - 1)               # symmetrised -S
    ev = sla.eigh_tridiagonal(diag, off, select='i', select_range=(0, 1), eigvals_only=True)
    return ev[1], ev[0]


def rayleigh1d(Wf, Gam, g, gp, L=6.0, n=200001):
    x = np.linspace(-L, L, n)
    w = np.exp(-(Wf(x) - Wf(x).min()))
    w /= np.trapezoid(w, x)
    m = np.trapezoid(g(x) * w, x)
    var = np.trapezoid((g(x) - m) ** 2 * w, x)
    E = Gam * np.trapezoid(gp(x) ** 2 * w, x)
    return E / var


# ================================================================ E1
log("E1 double well W = x^4 - 2x^2, Gamma = 1/2 (dx = 2(x - x^3) dt + dW)")
Gam1 = 0.5
Wdw = lambda x: x ** 4 - 2 * x ** 2
W1 = lambda x: 4 * x ** 3 - 4 * x
W2 = lambda x: 12 * x ** 2 - 4
xs = np.linspace(-50, 50, 2000001)
f = -Gam1 * W1(xs)
LV = 2 * xs * f + 2 * Gam1                  # generator Gam d2 + f d on V = 1 + x^2
b = np.max(LV + (1 + xs ** 2))
check(abs(b - 57 / 16) < 1e-6 and np.all(LV <= -(1 + xs ** 2) + 57 / 16 + 1e-9),
      "E1a Foster-Lyapunov V = 1+x^2: LV <= -V + b with b = %.6f (analytic 57/16 = 3.5625)" % b)
xr = np.linspace(-6, 6, 120001)
ratio = (Gam1 / 2) * (W2(xr) - 0.5 * W1(xr) ** 2)   # LV/V for V = exp(W/2)
Rout = np.max(np.abs(xr[ratio > -1.0]))
check(ratio[np.abs(xr) > Rout].max() <= -1.0 and ratio[-1] < -1e3,
      "E1a V = exp(W/2): LV/V = (Gam/2)(W'' - W'^2/2) <= -1 for |x| > %.3f and -> -inf (%.0f at x = 6); "
      "sup LV/V = %.3f (bounded set)" % (Rout, ratio[-1], ratio.max()))

# Holley-Stroock split
s = np.linspace(1.01, 3.0, 200001)
lb_s = Gam1 * (4 * s - 4) * np.exp(-s ** 2)
s_opt = s[np.argmax(lb_s)]
s_star = (1 + np.sqrt(3)) / 2
a = np.sqrt(s_star)
rho, osc = 4 * s_star - 4, s_star ** 2
lam_lb = Gam1 * rho * np.exp(-osc)
A_, B_ = -a ** 4, 2 * a ** 2 - 2
xx = np.linspace(-4, 4, 800001)
Wc = np.where(np.abs(xx) >= a, Wdw(xx), A_ + B_ * xx ** 2)
# analytic W_c'' (first run used np.gradient twice: a 2.9e-6 finite-difference artefact on the exact value rho)
d2 = np.where(np.abs(xx) >= a, W2(xx), 2 * B_)
diffW = Wdw(xx) - Wc
check(abs(s_opt - s_star) < 1e-4 and d2.min() >= rho - 1e-12
      and abs(diffW.max() - diffW.min() - osc) < 1e-6
      and abs((A_ + B_ * a ** 2) - Wdw(a)) < 1e-12 and abs(2 * B_ * a - W1(a)) < 1e-12,
      "E1b Holley-Stroock split: W = W_c + (x^2 - a^2)^2 1{|x|<a}, a^2 = s* = %.4f, W_c C^1 with W_c'' >= rho = %.4f, "
      "osc = %.4f; lambda_lb = Gam rho e^-osc = %.4f (optimal over s)" % (s_star, rho, osc, lam_lb))

ub_x = rayleigh1d(Wdw, Gam1, lambda x: x, lambda x: np.ones_like(x))
cs = np.linspace(0.3, 6, 58)
ubs = [rayleigh1d(Wdw, Gam1, lambda x, c=c: np.tanh(c * x), lambda x, c=c: c / np.cosh(c * x) ** 2, n=40001)
       for c in cs]
ub_t = min(ubs)
c_best = cs[int(np.argmin(ubs))]
log("E1c Rayleigh upper bounds: g = x gives %.4f; g = tanh(cx) best %.4f at c = %.2f" % (ub_x, ub_t, c_best))

gaps = {}
for (L, n) in [(3.0, 601), (3.0, 1201), (3.0, 2401), (3.5, 2801), (4.0, 3201)]:
    g1, g0 = gap1d(Wdw, L, n, Gam1)
    gaps[(L, n)] = g1
    log("     box +-%.1f, n = %d: gap = %.6f (zero mode %.1e)" % (L, n, g1, g0))
lam_num = gaps[(3.5, 2801)]
conv_h = abs(gaps[(3.0, 2401)] - gaps[(3.0, 1201)]) / abs(gaps[(3.0, 1201)] - gaps[(3.0, 601)])
conv_L = abs(gaps[(4.0, 3201)] - gaps[(3.5, 2801)])
check(conv_h < 0.3 and conv_L < 1e-4 and lam_lb <= lam_num <= min(ub_x, ub_t),
      "E1d generator gap %.4f (h-refinement error ratio %.3f ~ 1/4: 2nd order; box change %.1e) lies in "
      "[lb %.4f, ub %.4f]; lb/gap = %.3f, gap/ub = %.3f" % (lam_num, conv_h, conv_L, lam_lb, min(ub_x, ub_t),
                                                           lam_lb / lam_num, lam_num / min(ub_x, ub_t)))
kram = 2 * np.sqrt(4 * 2) / (2 * np.pi) * np.exp(-1.0)
log("     Kramers estimate 2k = %.4f (barrier/D = 1 only, so rough); gap/Kramers = %.2f" % (kram, lam_num / kram))

# ================================================================ E2 control
log("E2 CONTROL heavy tails W = ln(1 + x^2) (pi Cauchy): no spectral gap")
Wc2 = lambda x: np.log1p(x ** 2)
x100 = 100.0
cond_tail = (2 * (1 - x100 ** 2) / (1 + x100 ** 2) ** 2) - 0.5 * (2 * x100 / (1 + x100 ** 2)) ** 2
gc = []
for L in [10, 20, 40, 80]:
    gc.append(gap1d(Wc2, L, int(2 * L / 0.02) + 1, Gam1)[0])
log("     box gaps L = 10, 20, 40, 80: " + ", ".join("%.5f" % g for g in gc))
dw_stab = abs(gaps[(4.0, 3201)] - gaps[(3.5, 2801)]) / lam_num
fails = (gc[-1] / gc[0] < 0.1) and abs(cond_tail) < 1e-3
check(fails and dw_stab < 1e-4,
      "E2 control fails as it should: W'' - W'^2/2 = %.1e at x = 100 (-> 0, no drift to -inf); box gap falls "
      "%.0fx from L = 10 to 80 (double-well gap stable to %.1e)" % (cond_tail, gc[0] / gc[-1], dw_stab))

# ================================================================ E3 control
naive = Gam1 * rho
check(naive > lam_num,
      "E3 control fails as it should: naive bound Gam*rho_outside = %.4f exceeds the true gap %.4f "
      "(the exp(-osc) factor is needed; Bakry-Emery alone gives nothing, inf W'' = -4)" % (naive, lam_num))


# ================================================================ 2-D chain
def chain2d(Wfun, x1, x2, G, Qfun_psi=None, q=0.0, bad=False):
    """SQRA reversible part + antisymmetric stream-function circulation. Returns sparse generator L
    (functions: (Lg)_x = sum_y k_xy (g_y - g_x)), masses m, reversible-only generator Lr, stats."""
    h = x1[1] - x1[0]
    assert abs((x2[1] - x2[0]) - h) < 1e-12
    n1, n2 = len(x1), len(x2)
    X1, X2 = np.meshgrid(x1, x2, indexing='ij')
    Wn = Wfun(X1, X2)
    W0 = Wn.min()
    pin = np.exp(-(Wn - W0))
    m = pin * h * h
    C1, C2 = np.meshgrid(x1[:-1] + h / 2, x2[:-1] + h / 2, indexing='ij')
    P = np.zeros((n1 + 1, n2 + 1))
    P[1:n1, 1:n2] = q * np.exp(-(Wfun(C1, C2) - W0))
    # horizontal edges (i,j)->(i+1,j); vertical (i,j)->(i,j+1); net flux across a face = 2 j
    jh = -0.5 * (P[1:n1, 1:n2 + 1] - P[1:n1, 0:n2])          # shape (n1-1, n2)
    jv = 0.5 * (P[1:n1 + 1, 1:n2] - P[0:n1, 1:n2])           # shape (n1, n2-1)
    if bad:  # not divergence-free: uniform push along +x1
        jh = 0.5 * q * np.sqrt(pin[:-1, :] * pin[1:, :])
    sh = G[0] * np.sqrt(pin[:-1, :] * pin[1:, :])
    sv = G[1] * np.sqrt(pin[:, :-1] * pin[:, 1:])
    shp, svp = np.maximum(sh, np.abs(jh)), np.maximum(sv, np.abs(jv))
    nmod = int((shp > sh).sum() + (svp > sv).sum())
    mass_mod = 0.0
    if nmod:
        mass_mod = (m[:-1, :][shp > sh].sum() + m[:, :-1][svp > sv].sum()) / m.sum()
    idx = np.arange(n1 * n2).reshape(n1, n2)
    rows, cols, vals, rr, rc, rv = [], [], [], [], [], []
    for (a_, b_, s_, j_) in [(idx[:-1, :], idx[1:, :], shp, jh), (idx[:, :-1], idx[:, 1:], svp, jv)]:
        a_, b_, s_, j_ = a_.ravel(), b_.ravel(), s_.ravel(), j_.ravel()
        mf = m.ravel()
        rows += [a_, b_]; cols += [b_, a_]; vals += [(s_ + j_) / mf[a_], (s_ - j_) / mf[b_]]
        rr += [a_, b_]; rc += [b_, a_]; rv += [s_ / mf[a_], s_ / mf[b_]]
    N = n1 * n2

    def build(r, c, v):
        K = sp.csr_matrix((np.concatenate(v), (np.concatenate(r), np.concatenate(c))), shape=(N, N))
        return K - sp.diags(np.asarray(K.sum(axis=1)).ravel())
    L = build(rows, cols, vals)
    Lr = build(rr, rc, rv)
    div = np.zeros((n1, n2))
    div[:-1, :] += jh; div[1:, :] -= jh; div[:, :-1] += jv; div[:, 1:] -= jv
    return L, m.ravel(), Lr, dict(nmod=nmod, mass_mod=mass_mod, div=np.abs(div).max() / max(np.abs(P).max(), 1e-300),
                                  minrate=min(v.min() for v in vals), N=N)


def rev_gap(Lr, m, k=2):
    Mh = sp.diags(np.sqrt(m)); Mi = sp.diags(1 / np.sqrt(m))
    S = -(Mh @ Lr @ Mi)
    S = 0.5 * (S + S.T)
    ev = spla.eigsh(S.tocsc(), k=k, sigma=-1e-3, which='LM', return_eigenvectors=False)
    return np.sort(ev)[1]


def nonrev_gap_dense(L):
    ev = np.linalg.eigvals(L.toarray())
    ev = ev[np.argsort(np.abs(ev))]
    return np.min(-ev[1:].real), ev


# ================================================================ E4
log("E4 2-D nonreversible, W = x1^4 - 2x1^2 + x2^2 + x1 x2/2, Gamma = I, Q = q[[0,1],[-1,0]]")
W4 = lambda a1, a2: a1 ** 4 - 2 * a1 ** 2 + a2 ** 2 + 0.5 * a1 * a2
h4 = 0.1
x1 = np.arange(-2.0, 2.0 + 1e-9, h4)
x2 = np.arange(-3.6, 3.6 + 1e-9, h4)
L0, m4, Lr4, st0 = chain2d(W4, x1, x2, (1.0, 1.0), q=0.0)
lam_rev = rev_gap(Lr4, m4)
res = {}
for q in [1.0, 3.0]:
    tq = time.time()
    Lq, mq, Lrq, st = chain2d(W4, x1, x2, (1.0, 1.0), q=q)
    inv = np.abs(mq @ Lq).max() / np.abs(Lq).max() / mq.max()
    lam_rev_q = rev_gap(Lrq, mq)
    lam_nr, ev = nonrev_gap_dense(Lq)
    # numerical form: Re<-Lg, g>_m = E_sym(g) for random g
    g = rng.standard_normal(len(mq))
    lhs = -(mq * g) @ (Lq @ g)
    rhs = -(mq * g) @ (Lrq @ g)
    res[q] = (lam_nr, lam_rev_q, inv, st, abs(lhs - rhs) / abs(rhs), ev)
    log("     q = %.0f: N = %d, divergence %.1e, invariance residual %.1e, edges with |j| > s: %d (mass %.1e), "
        "reversible gap (same s') %.5f, nonreversible min Re gap %.5f, max |Im| %.3f, Dirichlet-form identity %.1e "
        "(%.1f s)" % (q, st['N'], st['div'], inv, st['nmod'], st['mass_mod'], lam_rev_q, lam_nr,
                      np.abs(ev.imag).max(), res[q][4], time.time() - tq))
check(all(r[2] < 1e-10 and r[3]['div'] < 1e-12 for r in res.values()),
      "E4a stream-function circulation is divergence-free and keeps pi invariant exactly (q = 1, 3)")
check(all(r[0] >= r[1] * (1 - 1e-8) and r[4] < 1e-10 for r in res.values()),
      "E4b every nonzero eigenvalue has Re(-mu) >= reversible gap: q=1 %.5f >= %.5f, q=3 %.5f >= %.5f "
      "(Q = 0 gap %.5f; circulation accelerates by %.2fx at q=3)"
      % (res[1.0][0], res[1.0][1], res[3.0][0], res[3.0][1], lam_rev, res[3.0][0] / lam_rev))
gaps4 = []
for hh in [0.1, 0.07, 0.05]:
    a1 = np.arange(-2.0, 2.0 + 1e-9, hh); a2 = np.arange(-3.6, 3.6 + 1e-9, hh)
    _, mm, LL, _ = chain2d(W4, a1, a2, (1.0, 1.0), q=0.0)
    gaps4.append(rev_gap(LL, mm))
log("     reversible 2-D gap under refinement h = 0.1, 0.07, 0.05: " + ", ".join("%.6f" % g for g in gaps4))
# Lyapunov in 2-D: LV/V = 1/2 (Lap W - |grad W|^2/2), independent of Q
G1, G2 = np.meshgrid(np.linspace(-8, 8, 801), np.linspace(-8, 8, 801), indexing='ij')
gW1 = 4 * G1 ** 3 - 4 * G1 + 0.5 * G2
gW2 = 2 * G2 + 0.5 * G1
lap = 12 * G1 ** 2 - 4 + 2
r4 = 0.5 * (lap - 0.5 * (gW1 ** 2 + gW2 ** 2))
rad = np.sqrt(G1 ** 2 + G2 ** 2)
Rq = rad[r4 > -1].max()
# first run required sup < 5 (a guessed constant; the claim is only that the sup is finite, attained on |x| <= Rq)
check(r4[rad > Rq + 1e-9].max() <= -1 and Rq < 4 and rad[np.unravel_index(np.argmax(r4), r4.shape)] <= Rq and np.abs(gaps4[2] - gaps4[1]) < np.abs(gaps4[1] - gaps4[0]),
      "E4c Lyapunov V = exp(W/2) for every Q: LV/V = (Lap W - |grad W|^2/2)/2 <= -1 outside radius %.2f, sup %.2f; "
      "the Q term (grad W . Q grad W) vanishes identically; reversible gap converges (%.5f)" % (Rq, r4.max(), gaps4[-1]))
Lb, mb, _, stb = chain2d(W4, x1, x2, (1.0, 1.0), q=1.0, bad=True)
inv_bad = np.abs(mb @ Lb).max() / np.abs(Lb).max() / mb.max()
check(inv_bad > 1e-4,
      "E4d control fails as it should: a non-divergence-free circulation breaks invariance of pi "
      "(residual %.1e vs < 1e-10)" % inv_bad)

# ================================================================ E5 gyrator (doc 61 L5)
log("E5 doc 61 L5 gyrator: k1 = 1, k2 = 1.5, u = 0.6, gamma = 0.4, T1 = 2, T2 = 0.5")
k1, k2, uu, gam2, T1, T2 = 1.0, 1.5, 0.6, 0.4, 2.0, 0.5
K = np.array([[k1, uu], [uu, k2]])
Ao = K / gam2
Go = np.diag([T1, T2]) / gam2
Sig = sla.solve_continuous_lyapunov(-Ao, -2 * Go)     # -Ao S - S Ao^T + 2Go = 0
Bm = -Ao
Qh = Bm @ Sig + Go
Q12 = Qh[0, 1]
Q12_formula = uu * (T1 - T2) / (gam2 * (k1 + k2))
gap_exact = np.linalg.eigvalsh(K).min() / gam2
lam_rev5 = np.sort(np.linalg.eigvals(Go @ np.linalg.inv(Sig)).real)[0]
check(np.allclose(Qh, -Qh.T, atol=1e-12) and abs(Q12 - Q12_formula) < 1e-12 and gap_exact >= lam_rev5,
      "E5a overdamped: Helmholtz Q antisymmetric, Q12 = %.6f = u(T1-T2)/(gamma(k1+k2)) = %.6f; exact OU gap "
      "lambda_min(K)/gamma = %.4f >= reversible gap %.4f (independent of T1, T2)" % (Q12, Q12_formula, gap_exact, lam_rev5))
Sinv = np.linalg.inv(Sig)
W5 = lambda a1, a2: 0.5 * (Sinv[0, 0] * a1 ** 2 + 2 * Sinv[0, 1] * a1 * a2 + Sinv[1, 1] * a2 ** 2)
sd = np.sqrt(np.diag(Sig))
g5 = []
for npts, dense in [(57, True), (85, False), (113, False)]:
    Lb_ = 5.5 * sd.max()
    hh = 2 * Lb_ / (npts - 1)
    a1 = np.arange(-5.5 * sd[0], 5.5 * sd[0] + 1e-9, hh)
    a2 = np.arange(-5.5 * sd[1], 5.5 * sd[1] + 1e-9, hh)
    L5, m5, Lr5, st5 = chain2d(W5, a1, a2, (Go[0, 0], Go[1, 1]), q=Q12)
    if dense:
        lam5, ev5 = nonrev_gap_dense(L5)
    else:
        ev5 = spla.eigs(L5.tocsc(), k=8, sigma=1e-3, which='LM', return_eigenvectors=False)
        ev5 = ev5[np.argsort(np.abs(ev5))]
        lam5 = np.min(-ev5[1:].real)
    g5.append((hh, lam5, st5['nmod']))
    log("     chain h = %.4f, N = %d: nonreversible gap %.5f (exact %.5f), edges with |j| > s: %d"
        % (hh, st5['N'], lam5, gap_exact, st5['nmod']))
errs = [abs(g[1] - gap_exact) for g in g5]
check(errs[-1] < 0.02 * gap_exact and errs[-1] < errs[0],
      "E5a discretised gyrator chain's gap -> exact OU gap: errors %s (independent numerical check of the "
      "Helmholtz circulation normalisation)" % ", ".join("%.1e" % e for e in errs))
A = np.array([[0, 0, -1, 0], [0, 0, 0, -1], [k1, uu, gam2, 0], [uu, k2, 0, gam2]])
D = np.diag([0, 0, 2 * gam2 * T1, 2 * gam2 * T2])
eA = np.linalg.eigvals(A)
Sh = np.sqrt(D)
kal = np.hstack([np.linalg.matrix_power(-A, i) @ Sh for i in range(4)])
rk = np.linalg.matrix_rank(kal)
S4 = sla.solve_continuous_lyapunov(-A, -D)
check(eA.real.min() > 0 and rk == 4 and np.linalg.eigvalsh(0.5 * (S4 + S4.T)).min() > 0,
      "E5b underdamped (noise on momenta only): Re eig(A) min %.4f > 0, Kalman rank %d (hypoelliptic) -> unique "
      "Gaussian NESS, exponential convergence at rate %.4f (overdamped value %.4f; gamma = 0.4 is not overdamped)"
      % (eA.real.min(), rk, eA.real.min(), gap_exact))
Kbad = np.array([[k1, 1.5], [1.5, k2]])
eb = np.linalg.eigvalsh(Kbad)
check(eb.min() < 0,
      "E5c control fails as it should: u = 1.5 > sqrt(k1 k2) gives eig(K) min %.3f < 0 -> unstable, no NESS" % eb.min())

log("ALL CHECKS PASSED (%.1f s)" % (time.time() - t0))
