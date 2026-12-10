#!/usr/bin/env python3
"""helmholtz_divergence_term.py -- the general Helmholtz form of a diffusion.

Answers Codex v4, major comment 1. For dx = f dt + sqrt(2 Gamma) dB (Ito) with steady
density p_ss = exp(-I), the drift is f = (Q - Gamma) grad I - div(Q - Gamma), with Q
antisymmetric and [div A]_i = sum_j d_j A_ij. The divergence term vanishes when Q and
Gamma are constant.

  H1  with state-dependent Q and Gamma, the full form makes p_ss stationary (symbolic).
  H2  constant Q and Gamma: the short form f = (Q - Gamma) grad I is stationary.
  N1  negative control: with state-dependent Q, Gamma the short form is NOT stationary.
  N2  negative control: the divergence term with the opposite sign is NOT stationary.

Output: ../results/helmholtz_divergence_term.out.txt
"""
import os
import sympy as sp

OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "results",
                   "helmholtz_divergence_term.out.txt")
lines = []


def log(s):
    print(s)
    lines.append(s)


def check(name, ok, info=""):
    log("CHECK %s : %s %s" % (name, "OK" if ok else "FAIL", info))
    assert ok, name


x, y = sp.symbols("x y")
X = [x, y]
I = x**2 / 2 + y**4 / 4 + x * y / 3
p = sp.exp(-I)
gradI = sp.Matrix([sp.diff(I, v) for v in X])


def stationary_residual(f, G):
    r = -sum(sp.diff(f[i] * p, X[i]) for i in range(2))
    r += sum(sp.diff(G[i, j] * p, X[i], X[j]) for i in range(2) for j in range(2))
    return sp.simplify(r / p)


def div(M):
    return sp.Matrix([sum(sp.diff(M[i, j], X[j]) for j in range(2)) for i in range(2)])


q = sp.sin(x) * y + x**2
G = sp.Matrix([[1 + x**2 / 5, y / 7], [y / 7, 2 + sp.cos(x) / 3]])
Q = sp.Matrix([[0, q], [-q, 0]])
M = Q - G
r_full = stationary_residual(M * gradI - div(M), G)
check("H1 full form stationary, state-dependent Q and Gamma", r_full == 0, str(r_full))

Gc = sp.Matrix([[sp.Rational(6, 5), sp.Rational(1, 7)], [sp.Rational(1, 7), 2]])
Qc = sp.Matrix([[0, sp.Rational(3, 2)], [-sp.Rational(3, 2), 0]])
r_c = stationary_residual((Qc - Gc) * gradI, Gc)
check("H2 short form stationary, constant Q and Gamma", r_c == 0, str(r_c))

r_short = stationary_residual(M * gradI, G)
check("N1 control: short form fails for state-dependent Q, Gamma", r_short != 0)
r_sign = stationary_residual(M * gradI + div(M), G)
check("N2 control: divergence term with wrong sign fails", r_sign != 0)

log("ALL CHECKS PASSED")
with open(OUT, "w") as fh:
    fh.write("\n".join(lines) + "\n")
