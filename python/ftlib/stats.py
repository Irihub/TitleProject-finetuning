"""Paired comparisons on common episode seeds, and exact rank tests across repetitions."""
from __future__ import annotations

from math import comb

import numpy as np


def paired_summary(a: np.ndarray, b: np.ndarray, n_boot: int = 10000, rng=None) -> dict:
    """Mean of a-b (paired per episode) with a percentile-bootstrap 95% CI."""
    rng = rng or np.random.default_rng(12345)
    d = np.asarray(a, dtype=float) - np.asarray(b, dtype=float)
    idx = rng.integers(0, len(d), size=(n_boot, len(d)))
    boots = d[idx].mean(axis=1)
    return {"mean_diff": float(d.mean()), "se": float(d.std(ddof=1) / np.sqrt(len(d))),
            "ci95": [float(np.percentile(boots, 2.5)), float(np.percentile(boots, 97.5))],
            "frac_better": float(np.mean(d > 0)), "frac_worse": float(np.mean(d < 0))}


# ---------------------------------------------------------------- exact rank tests (no scipy)
# Both use the exact permutation distribution of the (mid)rank sum, so ties are handled. Ties are
# common here: different weights often give bit-identical episodes. Values are rounded first so
# that floating-point noise in a mean does not break a tie.
_DEC = 9


def _midranks2(x: np.ndarray) -> np.ndarray:
    """Twice the midranks (integers) of x."""
    x = np.round(np.asarray(x, dtype=float), _DEC)
    return np.array([int(2 * np.sum(x < v) + np.sum(x == v) + 1) for v in x], dtype=int)


def _two_sided(counts: np.ndarray, obs: int) -> float:
    total = counts.sum()
    return float(min(1.0, 2.0 * min(counts[: obs + 1].sum(), counts[obs:].sum()) / total))


def mann_whitney_exact(x, y) -> dict:
    """Two-sided exact Mann-Whitney for independent samples. min_p: the smallest p these samples
    could have given without ties, 2/C(n1+n2, n1)."""
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    n1, n2 = len(x), len(y)
    if n1 < 2 or n2 < 2:
        return {"test": "Mann-Whitney", "p": None, "min_p": None, "n_used": min(n1, n2)}
    r = _midranks2(np.concatenate([x, y]))
    ways = np.zeros((n1 + 1, int(r.sum()) + 1))      # ways[k, s]: subsets of size k with rank sum s
    ways[0, 0] = 1.0
    for v in r:
        for k in range(n1, 0, -1):
            ways[k, v:] += ways[k - 1, : ways.shape[1] - v].copy()
    return {"test": "Mann-Whitney", "p": _two_sided(ways[n1], int(r[:n1].sum())),
            "min_p": min(1.0, 2.0 / comb(n1 + n2, n1)), "n_used": min(n1, n2)}


def wilcoxon_exact(d, alternative: str = "two-sided") -> dict:
    """Exact Wilcoxon signed-rank on paired differences. Zero differences are dropped (Wilcoxon's
    rule); all zeros gives p = 1. alternative: 'two-sided', 'greater' (median d > 0) or 'less'.
    min_p: the smallest p possible with the n differences before dropping (2/2^n two-sided, 1/2^n one-sided)."""
    d = np.round(np.asarray(d, dtype=float), _DEC)
    n_all = len(d)
    if n_all < 2:
        return {"test": "Wilcoxon", "p": None, "min_p": None, "n_used": n_all}
    nz = d[d != 0]
    k = 2.0 if alternative == "two-sided" else 1.0
    out = {"test": "Wilcoxon", "min_p": min(1.0, k / 2 ** n_all), "n_used": int(len(nz))}
    if len(nz) == 0:
        return {**out, "p": 1.0}
    r = _midranks2(np.abs(nz))
    ways = np.zeros(int(r.sum()) + 1)
    ways[0] = 1.0
    for v in r:
        new = ways.copy()
        new[v:] += ways[: len(ways) - v]
        ways = new
    obs = int(r[nz > 0].sum())                       # (twice the) sum of positive ranks
    if alternative == "greater":
        p = float(ways[obs:].sum() / ways.sum())
    elif alternative == "less":
        p = float(ways[: obs + 1].sum() / ways.sum())
    else:
        p = _two_sided(ways, obs)
    return {**out, "p": p}


# ---------------------------------------------------------------- network-level design (proposal §3.4)
# Repetitions are nested in networks, so the unit of analysis is the network: a method's value on a
# network is the mean of its repetitions, and methods are compared on the same networks (blocks).
#   Friedman (methods x networks)  ->  pairwise Wilcoxon on per-network differences  ->  Holm
#   hierarchical bootstrap CI (networks, then repetitions within each network)
#   TOST equivalence on per-network relative differences (margin = fraction of |M0|)
# References: Friedman 1937; Wilcoxon 1945; Demsar 2006; Benavoli et al. 2016; Holm 1979;
# Davison & Hinkley 1997 (sec. 3.8); Schuirmann 1987.

def _gammaincc(a: float, x: float) -> float:
    """Regularized upper incomplete gamma Q(a, x) (Numerical Recipes 6.2: series / continued fraction)."""
    from math import exp, lgamma, log
    if x <= 0:
        return 1.0
    gln = lgamma(a)
    if x < a + 1:                                   # series for P, return 1 - P
        ap, s, de = a, 1.0 / a, 1.0 / a
        for _ in range(1000):
            ap += 1
            de *= x / ap
            s += de
            if abs(de) < abs(s) * 1e-15:
                break
        return max(0.0, 1.0 - s * exp(-x + a * log(x) - gln))
    b, c, d = x + 1 - a, 1e300, 1.0 / (x + 1 - a)   # continued fraction for Q (Lentz)
    h = d
    for i in range(1, 1000):
        an = -i * (i - a)
        b += 2
        d = an * d + b
        d = 1e-300 if abs(d) < 1e-300 else d
        c = b + an / c
        c = 1e-300 if abs(c) < 1e-300 else c
        d = 1.0 / d
        de = d * c
        h *= de
        if abs(de - 1) < 1e-15:
            break
    return float(exp(-x + a * log(x) - gln) * h)


def chi2_sf(x: float, df: int) -> float:
    return _gammaincc(df / 2.0, x / 2.0)


def _row_midranks(X: np.ndarray) -> np.ndarray:
    X = np.round(np.asarray(X, dtype=float), _DEC)
    return np.array([[np.sum(row < v) + (np.sum(row == v) + 1) / 2.0 for v in row] for row in X])


def friedman(X, n_perm: int = 20000, seed: int = 20240607) -> dict:
    """Friedman test, rows = blocks (networks), columns = treatments (methods). Midranks for ties,
    tie-corrected chi-square statistic. p_perm: Monte Carlo permutation p (ranks permuted within each
    block, which is exact under H0 for any n); p_chi2: the usual chi-square approximation (k-1 df).
    The decision uses p_perm, which stays valid with few networks."""
    X = np.asarray(X, dtype=float)
    n, k = X.shape
    if n < 2 or k < 2:
        return {"test": "Friedman", "n": n, "k": k, "stat": None, "p": None, "p_chi2": None, "p_perm": None}
    R = _row_midranks(X)
    ties = sum(float(np.sum(c ** 3 - c)) for c in (np.unique(np.round(row, _DEC), return_counts=True)[1]
                                                   for row in X))
    denom = 1.0 - ties / (n * (k ** 3 - k))
    S = lambda Rm: float(np.sum((Rm.sum(axis=0) - n * (k + 1) / 2.0) ** 2))   # noqa: E731
    s_obs = S(R)
    stat = 12.0 * s_obs / (n * k * (k + 1)) / denom if denom > 0 else 0.0
    rng = np.random.default_rng(seed)
    idx = np.argsort(rng.random((n_perm, n, k)), axis=2)           # independent permutation per block
    Rp = np.take_along_axis(np.broadcast_to(R, (n_perm, n, k)), idx, axis=2)
    s_perm = np.sum((Rp.sum(axis=1) - n * (k + 1) / 2.0) ** 2, axis=1)
    p_perm = float((1 + np.sum(s_perm >= s_obs - 1e-9)) / (n_perm + 1))
    return {"test": "Friedman", "n": n, "k": k, "stat": stat, "p": p_perm, "p_perm": p_perm,
            "p_chi2": chi2_sf(stat, k - 1), "mean_ranks": R.mean(axis=0).tolist()}


def holm(pvals, alpha: float = 0.05) -> tuple[list, list]:
    """Holm (1979) step-down. Returns (adjusted p-values, reject flags); None p-values are skipped."""
    idx = [i for i, p in enumerate(pvals) if p is not None]
    m = len(idx)
    adj, rej = [None] * len(pvals), [False] * len(pvals)
    running, stop = 0.0, False
    for rank, i in enumerate(sorted(idx, key=lambda i: pvals[i])):
        running = max(running, min(1.0, (m - rank) * pvals[i]))
        adj[i] = running
        if not stop and pvals[i] < alpha / (m - rank):
            rej[i] = True
        else:
            stop = True
    return adj, rej


def hier_boot_diff(groups, n_boot: int = 10000, levels=(0.95,), seed: int = 12345) -> dict:
    """Two-stage (hierarchical) bootstrap of the mean over networks of a per-network difference
    mean(a_reps) - mean(b_reps) (Davison & Hinkley 1997, sec. 3.8).
    groups: one (a, b, paired) per network; a, b: 1-D arrays of repetition values (b may have a single
    value, e.g. the deterministic M0). paired=True resamples the repetitions of a and b jointly (both
    come from the same runs), otherwise independently. Stage 1 resamples networks, stage 2 the
    repetitions inside every drawn network (independently for every draw)."""
    rng = np.random.default_rng(seed)
    n = len(groups)
    point = float(np.mean([np.mean(a) - np.mean(b) for a, b, _ in groups]))
    draws = np.empty((n, n_boot, n))                 # draws[i, s, j]: network i in slot j of resample s
    for i, (a, b, paired) in enumerate(groups):
        a, b = np.asarray(a, float), np.asarray(b, float)
        ia = rng.integers(0, len(a), size=(n_boot, n, len(a)))
        ma = a[ia].mean(axis=2)
        if paired and len(a) == len(b):
            mb = b[ia].mean(axis=2)
        else:
            mb = b[rng.integers(0, len(b), size=(n_boot, n, len(b)))].mean(axis=2)
        draws[i] = ma - mb
    J = rng.integers(0, n, size=(n_boot, n))
    stat = draws[J, np.arange(n_boot)[:, None], np.arange(n)[None, :]].mean(axis=1)
    cis = [(float(np.percentile(stat, 50 * (1 - lv))), float(np.percentile(stat, 50 * (1 + lv)))) for lv in levels]
    return {"diff": point, "ci": cis[0], "cis": cis, "n_nets": n}


def tost_wilcoxon(rel_d, margin: float, alpha: float = 0.05) -> dict:
    """Equivalence by two one-sided tests (Schuirmann 1987) on per-network RELATIVE differences
    (difference / |M0| of that network), with exact one-sided Wilcoxon tests:
    H01: shift <= -margin (rejected if d + margin > 0), H02: shift >= +margin (rejected if d - margin < 0).
    Equivalent when both are rejected at alpha, i.e. p_tost = max(p1, p2) < alpha."""
    d = np.asarray(rel_d, dtype=float)
    p1 = wilcoxon_exact(d + margin, "greater")["p"]
    p2 = wilcoxon_exact(d - margin, "less")["p"]
    if p1 is None or p2 is None:
        return {"p_tost": None, "equivalent": None, "margin": margin}
    p = max(p1, p2)
    return {"p_tost": p, "equivalent": bool(p < alpha), "margin": margin, "p_lower": p1, "p_upper": p2}
