"""Hardware weight grids (emulated). Shared by M3 and later M2 / M4-HW.

A b-bit unsigned magnitude grid is {0, D, 2D, ..., (L-1)D} with L = 2**b
(ODIN: b = 3, levels 0..7; level 0 = synapse off). The sign stays the
genome's (ODIN keeps it per presynaptic neuron via Dale twins), so only
magnitudes are quantized. The step D is a free design choice
(FINE_TUNING_PLAN §7e): D = w_shared / L0 puts the trained shared weight
exactly on level L0.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def n_levels(bits: int) -> int:
    return 2 ** int(bits)


def rtn(mags: np.ndarray, delta: float, bits: int) -> np.ndarray:
    """Round-to-nearest level, clipped to [0, L-1]."""
    return np.clip(np.rint(np.asarray(mags) / delta), 0, n_levels(bits) - 1).astype(int)


def floor_ceil(mags: np.ndarray, delta: float, bits: int) -> tuple[np.ndarray, np.ndarray]:
    """AdaRound's two choices per synapse: the grid levels just below and above."""
    x = np.asarray(mags) / delta
    top = n_levels(bits) - 1
    return (np.clip(np.floor(x), 0, top).astype(int), np.clip(np.ceil(x), 0, top).astype(int))


def to_mags(levels: np.ndarray, delta: float) -> np.ndarray:
    return np.asarray(levels, dtype=float) * delta


def delta_l0(w_shared: float, l0: int) -> float:
    """Grid step that puts the shared weight exactly on level l0."""
    return float(w_shared) / int(l0)


def candidate_deltas(mags: np.ndarray, w_shared: float, bits: int, n_geom: int = 24) -> np.ndarray:
    """Step sizes tried by the 1-D scale search: the w_shared/L0 rule for every
    L0, max-clipping at several quantiles of |w|, and a geometric grid spanning
    them."""
    top = n_levels(bits) - 1
    m = np.asarray(mags, dtype=float)
    rule = [delta_l0(w_shared, l0) for l0 in range(1, top + 1)]
    quant = [float(np.quantile(m, q)) / top for q in (0.5, 0.75, 0.9, 0.95, 0.99, 1.0)]
    base = np.array([d for d in rule + quant if d > 0])
    geom = np.geomspace(base.min(), base.max(), n_geom)
    return np.unique(np.round(np.concatenate([base, geom]), 12))


def load_weights_json(path: Path, conns: np.ndarray) -> np.ndarray:
    """Magnitudes from an M1 weights_*.json, checked against the server's connection order."""
    d = json.loads(Path(path).read_text())
    c = d["connections"]
    if len(c) != len(conns):
        raise ValueError(f"{path}: {len(c)} connections, server has {len(conns)}")
    for k, (row, (s, t, e)) in enumerate(zip(c, conns)):
        if (row["src"], row["dst"], bool(row["excitatory"])) != (int(s), int(t), bool(e)):
            raise ValueError(f"{path}: connection {k} is {row}, server has {(s, t, e)}")
    return np.array([row["magnitude"] for row in c], dtype=float)


def save_levels_json(path: Path, conns: np.ndarray, levels: np.ndarray, delta: float, bits: int, meta: dict):
    rows = [{"src": int(s), "dst": int(t), "excitatory": bool(e), "level": int(l), "magnitude": float(l * delta)}
            for (s, t, e), l in zip(conns, levels)]
    Path(path).write_text(json.dumps({**meta, "bits": bits, "delta": delta, "connections": rows}, indent=1))
