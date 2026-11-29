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


def wilcoxon_exact(d) -> dict:
    """Two-sided exact Wilcoxon signed-rank on paired differences. Zero differences are dropped
    (Wilcoxon's rule); all zeros gives p = 1. min_p: 2/2^n for the n differences before dropping."""
    d = np.round(np.asarray(d, dtype=float), _DEC)
    n_all = len(d)
    if n_all < 2:
        return {"test": "Wilcoxon", "p": None, "min_p": None, "n_used": n_all}
    nz = d[d != 0]
    out = {"test": "Wilcoxon", "min_p": min(1.0, 2.0 / 2 ** n_all), "n_used": int(len(nz))}
    if len(nz) == 0:
        return {**out, "p": 1.0}
    r = _midranks2(np.abs(nz))
    ways = np.zeros(int(r.sum()) + 1)
    ways[0] = 1.0
    for v in r:
        new = ways.copy()
        new[v:] += ways[: len(ways) - v]
        ways = new
    return {**out, "p": _two_sided(ways, int(r[nz > 0].sum()))}
