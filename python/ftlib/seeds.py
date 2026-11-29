"""Episode-seed ranges for fine-tuning. They are disjoint by construction.

The server's episode seed is an int32 (baseSeed + e <= 2^31 - 1).

  Torres's evaluation (wann_eval_weights): s*10000 + wi*100 + rep  -> < ~1.1e6
  Torres's training: (seed+gen)*10000 + i, then *10000 + ...       -> mostly > 2^31
  TUNE   (optimiser fitness, fresh seeds every generation)        -> [1.0e8, 1.0e9)
  OPT_TUNE (tuning seeds of Optuna trials; rep < 10)               -> [1.0e9, 1.1e9)
  OPT_EVAL (Optuna objective; the "hold-out" of a trial)           -> [1.1e9, 1.2e9)
  VALID  (fixed set, used only to pick a checkpoint)              -> [1.2e9, 1.3e9)
  CALIB  (M3 calibration episodes, one block per repetition;
          Optuna trials use blocks 500..509)                       -> [1.3e9, 1.4e9)
  SELECT (choice of the network rank, select_networks.py)         -> [1.4e9, 1.5e9)
  PILOT_HOLD (hold-out of the --pilot runs; not for final results) -> [1.5e9, 1.6e9)
  HOLD   (fixed set, final report; never seen by tuning, pilots
          or Optuna)                                               -> [1.6e9, 1.7e9)
  PILOT  (sigma0 sensitivity pilot etc.)                          -> [1.8e9, 1.9e9)

Seed sets. Every method script takes --seed-set {final,pilot,optuna} (--pilot = --seed-set pilot):
  final   TUNE + HOLD             the definitive runs
  pilot   PILOT + PILOT_HOLD      pilots and smoke tests
  optuna  OPT_TUNE + OPT_EVAL     Optuna trials (python/optuna_tune.py); M3 calibration blocks 500+
VALID is shared by all sets: it only picks checkpoints and never reports a result.
For backward compatibility the `pilot` argument of every function also accepts a bool.
"""

TUNE_BASE = 100_000_000
REP_STRIDE = 10_000_000      # 90 repetitions max
GEN_STRIDE = 1_000           # up to 10,000 generations, < 1000 episodes per generation
OPT_TUNE_BASE = 1_000_000_000
OPT_EVAL_BASE = 1_100_000_000
VALID_BASE = 1_200_000_000
CALIB_BASE = 1_300_000_000
CALIB_REP_STRIDE = 100_000   # < 100k calibration episodes per repetition
OPT_CALIB_OFFSET = 500       # Optuna trials use calibration blocks 500..509
SELECT_BASE = 1_400_000_000
PILOT_HOLD_BASE = 1_500_000_000   # every run up to 2026-11-25 used this range
HOLD_BASE = 1_600_000_000
PILOT_BASE = 1_800_000_000

SEED_SETS = ("final", "pilot", "optuna")


def seed_set(pilot) -> str:
    """Normalise a seed-set argument: True -> 'pilot', False/None -> 'final', or a set name."""
    if pilot is True:
        return "pilot"
    if pilot is False or pilot is None:
        return "final"
    if pilot not in SEED_SETS:
        raise ValueError(f"unknown seed set {pilot!r}; expected one of {SEED_SETS}")
    return pilot


def resolve_args(args) -> str:
    """For the method scripts: --seed-set wins, else --pilot."""
    s = getattr(args, "seed_set", None)
    if s and getattr(args, "pilot", False) and s != "pilot":
        raise SystemExit("--pilot conflicts with --seed-set " + s)
    return seed_set(s or bool(getattr(args, "pilot", False)))


def calib_seed(rep: int, pilot=False) -> int:
    if not 0 <= rep < 1000:
        raise ValueError("rep must be in [0,1000)")
    if seed_set(pilot) == "optuna":
        if rep >= 10:
            raise ValueError("optuna supports rep < 10")
        rep += OPT_CALIB_OFFSET
    return CALIB_BASE + rep * CALIB_REP_STRIDE


def tune_seed(rep: int, gen: int, pilot=False) -> int:
    if not (0 <= rep < 90 and 0 <= gen < 10_000):
        raise ValueError("rep must be in [0,90) and gen in [0,10000)")
    s = seed_set(pilot)
    if s in ("pilot", "optuna") and rep >= 10:
        raise ValueError(f"{s} supports rep < 10")
    base = {"final": TUNE_BASE, "pilot": PILOT_BASE, "optuna": OPT_TUNE_BASE}[s]
    return base + rep * REP_STRIDE + gen * GEN_STRIDE


def valid_seed() -> int:
    return VALID_BASE


def select_seed() -> int:
    return SELECT_BASE


def hold_seed(pilot=False) -> int:
    """Definitive runs use HOLD; --pilot runs and Optuna trials must never touch it."""
    return {"final": HOLD_BASE, "pilot": PILOT_HOLD_BASE, "optuna": OPT_EVAL_BASE}[seed_set(pilot)]
