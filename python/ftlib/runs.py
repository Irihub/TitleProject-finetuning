"""Is a run folder finished? Used by the drivers to decide which runs to skip on resume.

After a power cut, a run that ended a few seconds before the cut can leave summary.json and
holdout_returns.npz on disk but empty or truncated (Linux writes file contents to disk lazily).
So "summary.json exists" is not enough: both files must also be readable.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np


def run_complete(out: Path, need_npz: bool = False) -> bool:
    """True if out/summary.json parses and out/holdout_returns.npz loads (if present; required with need_npz)."""
    try:
        json.loads((out / "summary.json").read_text())
        npz = out / "holdout_returns.npz"
        if need_npz or npz.exists():
            with np.load(npz) as z:
                for k in z.files:
                    z[k]
        return True
    except Exception:
        return False
