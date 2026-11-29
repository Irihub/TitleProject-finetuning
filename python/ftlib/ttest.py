"""One-sided paired t-test, without scipy.

Port of og-wann-cpp/src/main_car_odin_finetune.cpp (betacf /
regularizedIncompleteBeta / tSurvival / pairedTest), so the (1+lambda)
acceptance rule is the same as the C++ prototype's.
"""
from __future__ import annotations

import math

import numpy as np


def _betacf(a: float, b: float, x: float) -> float:
    MAXIT, EPS, FPMIN = 200, 3e-12, 1e-300
    qab, qap, qam = a + b, a + 1.0, a - 1.0
    c, d = 1.0, 1.0 - qab * x / qap
    d = 1.0 / (d if abs(d) >= FPMIN else FPMIN)
    h = d
    for m in range(1, MAXIT + 1):
        m2 = 2 * m
        aa = m * (b - m) * x / ((qam + m2) * (a + m2))
        d = 1.0 + aa * d; d = d if abs(d) >= FPMIN else FPMIN
        c = 1.0 + aa / c; c = c if abs(c) >= FPMIN else FPMIN
        d = 1.0 / d
        h *= d * c
        aa = -(a + m) * (qab + m) * x / ((a + m2) * (qap + m2))
        d = 1.0 + aa * d; d = d if abs(d) >= FPMIN else FPMIN
        c = 1.0 + aa / c; c = c if abs(c) >= FPMIN else FPMIN
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1.0) < EPS:
            break
    return h


def _reg_inc_beta(a: float, b: float, x: float) -> float:
    if x <= 0.0:
        return 0.0
    if x >= 1.0:
        return 1.0
    bt = math.exp(math.lgamma(a + b) - math.lgamma(a) - math.lgamma(b) + a * math.log(x) + b * math.log(1.0 - x))
    if x < (a + 1.0) / (a + b + 2.0):
        return bt * _betacf(a, b, x) / a
    return 1.0 - bt * _betacf(b, a, 1.0 - x) / b


def t_survival(t: float, df: float) -> float:
    """P(T > t) for Student's t with df degrees of freedom."""
    if df <= 0.0:
        return 0.5
    if t < 0.0:
        return 1.0 - t_survival(-t, df)
    return 0.5 * _reg_inc_beta(df / 2.0, 0.5, df / (df + t * t))


def paired_test(a, b) -> tuple[float, float]:
    """H1: mean(a - b) > 0. Returns (mean difference, one-sided p)."""
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    m = float(d.mean())
    if len(d) < 2:
        return m, 1.0
    se = float(d.std(ddof=1) / math.sqrt(len(d)))
    if se == 0.0:
        return m, 0.0 if m > 0 else 1.0
    return m, t_survival(m / se, len(d) - 1)
