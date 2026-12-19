#!/usr/bin/env python3
"""Optuna hyper-parameter search for the fine-tuning methods. It can be stopped at any time and resumed.

One STUDY = one method variant on one task (and one hardware target for M2/M3/M4-hw).
One TRIAL = one hyper-parameter set, run on EVERY network (all WANN seeds of the selected rank,
configs/networks.json) x --reps repetitions (default 10), with small tuning budgets.
Trial objective = mean over those runs of mean(method - M0) on the trial's evaluation episodes
(OPT_EVAL seeds, ftlib/seeds.py). Trials never touch the definitive tuning or hold-out seeds.

Studies (--studies, comma-separated; 'all' = every one, in this order):
  m1:cmaes  m1:slres  m1:slres_paired  m4:wann               stage A (full precision)
  m2:cmawm  m2:cat  m4:hw  m4:catcma_hw                      stage B, once per --targets (odin, spinnaker2)
  m2:cat = categorical search over the hardware levels (CatCMAwM, one categorical variable per connection,
  no order between levels; added 2026-12-14, the hardware-stage method of the proposal next to m2:cmawm).
  m4:wann, m4:hw and m4:catcma_hw are kept as extra studies (not in the proposal; user decision 2026-12-14).
  m4:catcma_hw = M4-CatCMA (m4_catcma.py), hardware stage only (user decision 2026-12-08): grouping and
  the k level values searched together on the full level grid; k itself is tuned (2 .. 2^bits).
  M3 has no study any more (user decision 2026-12-17): its only knob, the calibration episodes, made no
  difference beyond noise in the 10k campaign, so tools/final_runs.py runs it with fixed settings
  (--m3-calib-eps 20) on every M1 engine. The m3 code paths below are kept only to read old roots.
Tasks run in --tasks order; within a task, the studies run in the order above.

Search spaces (space() below). Only knobs of each method; what DEFINES the method in the
proposal stays fixed (M4-grid: three shared weights, grouped by source neuron; M3: floor/ceil rounding):
  m1    sigma0 (log-uniform), K = episodes per candidate, lambda multiplier {0.5, 1, 1.5, 2};
        slres and slres_paired also q*
  m2    sigma0 in levels, K, lambda multiplier, margin multiplier
  m2 cat  p_change (log-uniform 0.01-0.5: initial probability of leaving the trained level), K,
          lambda multiplier (the categorical margin is the library's fixed formula)
  m4    random groupings tried, candidates confirmed; hw also "level 0 allowed". M4 has the same episode
        budget as M1/M2 (screening + confirmation); the screening episodes per candidate follow from it.
  m4 catcma_hw  sigma0 (M2's range, levels), K, lambda multiplier, k = number of distinct levels
                (integer 2 .. 2^bits: 8 on ODIN, 16 on SpiNNaker 2; source grouping fixed)
Trials per study: 10 x d (d = tuned hyper-parameters; Loeppky, Sacks & Welch 2009), sampled with TPE:
  m1:cmaes 30, m1:slres 40, m1:slres_paired 40, m2:cmawm 40, m2:cat 30, m4:wann 20, m4:hw 30, m4:catcma_hw 40.
  slres_paired is SLR-ES with our paired success rule; its re-evaluations count towards the budget.
Tuning budget per run: 10,000 episodes for every task and for M1, M2 and M4 (5 % of the definitive 200,000);
--budget B changes it. A study folder keeps the setup it was started with: the driver stops if best.json shows other fixed
arguments or another search space (e.g. other lambda multipliers), so another budget or space needs
another --results folder.
The result of M1/M2 is the best-validation checkpoint (as in the proposal), so the objective uses it.

THREADS. Every run is one method process with its own C++ evaluation server using --threads T
OpenMP threads; --parallel P runs at the same time. Total = P x T hardware threads (default
8 x 8 = 64), plus P mostly idle Python processes and this driver. Nothing else starts threads
(BLAS is pinned to 1). --estimate prints the expected duration of each study for that P x T.

STOP / RESUME (a peer needs the cluster):
  * immediately:      Ctrl+C, or  kill $(cat results_optuna/driver.pid),  or  touch results_optuna/STOP_NOW
                      All running runs are killed at once (whole process groups, servers included).
                      The interrupted trial is marked FAIL and re-queued with the same parameters.
  * after the trial:  touch results_optuna/STOP
  * resume:           run the same command again. Finished runs are cached per parameter set, so
                      an interrupted trial only re-does the runs that had not finished. Studies
                      that already have their trials are skipped. Even after `kill -9`, the next
                      start marks the orphaned trial FAIL and re-queues it.
  STOP / STOP_NOW are deleted when a new driver starts.

Usage (from finetuning/, WSL / Linux; needs `pip install --user optuna`):
  python3 python/optuna_tune.py --estimate                                   # durations, nothing runs
  python3 python/optuna_tune.py --studies all --tasks disc_mc,acrobot,car --parallel 8 --threads 8
  python3 python/optuna_tune.py --studies m1:cmaes --tasks car
  python3 python/optuna_tune.py --best                                       # best parameters per study
  python3 python/optuna_tune.py --smoke --studies all --tasks disc_mc        # tiny pipeline check

Outputs: results_optuna/<study>/{journal.log, trials.csv, best.json, runs/<param-hash>/net<SS>_rep<r>/}
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
FT_ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from ftlib.evaluator import load_network_registry  # noqa: E402
from ftlib.runs import run_complete  # noqa: E402

# m4_step: M4-HW keeps every m4_step-th level. SpiNNaker 2 uses the coarse grid of even levels {2..14}
# (7^3 tuples, as for ODIN) instead of 15^3 (user decision 2026-12-03; the full grid may be run later).
TARGETS = {"odin": {"bits": 3, "l0": 4, "m4_step": 1}, "spinnaker2": {"bits": 4, "l0": 8, "m4_step": 2}}
STAGE_A = ["m1:cmaes", "m1:slres", "m1:slres_paired", "m4:wann"]
STAGE_B = ["m2:cmawm", "m2:cat", "m4:hw", "m4:catcma_hw"]     # no m3 study (fixed settings, final_runs.py)

# Small per-trial budgets ("small trials in terms of episodes"). Per run, per task.
# --budget overrides the M1/M2/M4 budget of every task (e.g. 20000).
TRIAL = {
    "budget":      {"car": 10_000, "disc_mc": 10_000, "acrobot": 10_000},  # M1/M2/M4 episodes (5 % of 200k)
    "val_eps":     {"car": 50, "disc_mc": 30, "acrobot": 30},              # M1/M2 checkpoint validation
    "val_every":   5,
    "obj_eps":     100,                       # objective episodes per candidate (M0 and the method)
    "m4_confirm":  100,                       # M4 confirmation episodes per candidate (inside the budget)
    "m3_val_eps":  30,
}
# Smoke: M4's budget must cover its confirmation (up to 13 x 3) and >= 1 episode per candidate (<= 2,528).
SMOKE = {"budget": {"car": 300, "disc_mc": 300, "acrobot": 300}, "val_eps": {"car": 3, "disc_mc": 3, "acrobot": 3},
         "val_every": 2, "obj_eps": 5, "m4_confirm": 3, "m4_budget": 3_000, "m3_val_eps": 3}
# Trials per study = 10 x d, d = number of tuned hyper-parameters: the n = 10d rule for the size of an
# initial computer experiment fitted with a surrogate model (Loeppky, Sacks & Welch 2009, Technometrics
# 51(4):366-376). TPE also models the objective as a function of the hyper-parameters. The M3 space has
# 5 values, so its grid is run exhaustively instead (5 < 10 x 1).
TRIALS_PER_HP = 10


def n_hparams(method: str, variant: str) -> int:
    if method == "m4" and variant == "catcma_hw":
        return 4                                   # sigma0, K, lambda multiplier, k
    if method == "m2" and variant == "cat":
        return 3                                   # p_change, K, lambda multiplier
    return {"m1": 4 if variant.startswith("slres") else 3, "m2": 4, "m3": 1,
            "m4": 3 if variant == "hw" else 2}[method]

# Episodes/s per OpenMP thread, measured in the pilot on the user PC (16 threads, WSL, 2026-11-24).
# select_networks.py measures them on the selected networks; those values are used when present.
RATE = {"car": 10.5, "disc_mc": 260.0, "acrobot": 125.0}


# ----------------------------------------------------------------------------- search spaces
def space(trial, method: str, variant: str, task: str, target: str | None) -> dict:
    if method == "m1":
        p = {"sigma0": trial.suggest_float("sigma0", 0.02, 1.0, log=True),
             "eps": trial.suggest_categorical("eps", [5, 10, 20]),
             "popsize_mult": trial.suggest_categorical("popsize_mult", LAMBDA_MULTS)}
        if variant.startswith("slres"):
            p["slres_qstar"] = trial.suggest_float("slres_qstar", 0.05, 0.5)
        return p
    if method == "m2" and variant == "cat":
        # p_change plays sigma0's role: how far from M0 the search starts. 0.01 is about the library's margin
        # floor (about 1 % of the mass off the mode for ~40 connections); 0.5 = half the connections leave M0.
        return {"p_change": trial.suggest_float("p_change", 0.01, 0.5, log=True),
                "eps": trial.suggest_categorical("eps", [5, 10, 20]),
                "popsize_mult": trial.suggest_categorical("popsize_mult", LAMBDA_MULTS)}
    if method == "m2":
        s = TARGETS[target]["l0"] / 4.0          # SpiNNaker 2 levels are half as wide as ODIN's
        return {"sigma0": trial.suggest_float("sigma0", 0.1 * s, 2.0 * s, log=True),
                "eps": trial.suggest_categorical("eps", [5, 10, 20]),
                "popsize_mult": trial.suggest_categorical("popsize_mult", LAMBDA_MULTS),
                "margin_mult": trial.suggest_float("margin_mult", 0.1, 10.0, log=True)}
    if method == "m3":
        return {"calib_eps": trial.suggest_categorical("calib_eps", M3_CALIB)}
    if method == "m4" and variant == "catcma_hw":       # values in levels: M2's sigma0 range
        s = TARGETS[target]["l0"] / 4.0
        return {"sigma0": trial.suggest_float("sigma0", 0.1 * s, 2.0 * s, log=True),
                "eps": trial.suggest_categorical("eps", [5, 10, 20]),
                "popsize_mult": trial.suggest_categorical("popsize_mult", LAMBDA_MULTS),
                # number of distinct levels: from 2 up to every level of the hardware (no k fixed a priori)
                "k": trial.suggest_int("k", 2, 2 ** TARGETS[target]["bits"])}
    if method == "m4":
        # With a fixed budget, more groupings or more confirmed candidates leave fewer screening episodes
        # per candidate, so both are real trade-offs (the screening episodes are no longer a free knob).
        p = {"samples": trial.suggest_categorical("samples", [1, 3, 5]),
             "top": trial.suggest_categorical("top", [3, 5, 10])}
        if variant == "hw":
            p["include_zero"] = trial.suggest_categorical("include_zero", [False, True])
        return p
    raise ValueError(method)


M3_CALIB = [5, 10, 20, 40, 80]
# lambda multipliers (x the library default 4 + floor(3 ln n)); widened from {1, 2} on 2026-12-08 (user):
# 0.5 gives about twice the generations at the small tuning budget, 1.5 fills the gap.
LAMBDA_MULTS = [0.5, 1.0, 1.5, 2.0]
M4_K = 3                      # shared weights in M4-grid (fixed by the proposal); M4-CatCMA tunes k


def grid(method: str, variant: str):
    return {"calib_eps": M3_CALIB} if method == "m3" else None


def to_cli(params: dict) -> list[str]:
    out = []
    for k, v in sorted(params.items()):
        flag = "--" + k.replace("_", "-")
        if isinstance(v, bool):
            out += [flag] if v else []
        else:
            out += [flag, str(v)]
    return out


# ----------------------------------------------------------------------------- study spec
class Spec:
    def __init__(self, method, variant, task, target, cfg, reps, threads):
        self.method, self.variant, self.task, self.target = method, variant, task, target
        self.cfg, self.reps, self.threads = cfg, reps, threads
        self.name = f"{method}_{variant}_{task}" + (f"_{target}" if target else "")

    def fixed_args(self, threads: bool = True) -> list[str]:
        c, t = self.cfg, self.task
        common = ["--task", t, "--seed-set", "optuna", "--hold-eps", str(c["obj_eps"])]
        if threads:                                 # results do not depend on the thread count
            common += ["--threads", str(self.threads)]
        if self.method == "m1":
            return common + ["--engine", self.variant, "--budget", str(c["budget"][t]), "--gens", "10000",
                             "--val-eps", str(c["val_eps"][t]), "--val-every", str(c["val_every"])]
        hw = TARGETS[self.target] if self.target else None
        if self.method == "m2":
            return common + ["--engine", self.variant, "--bits", str(hw["bits"]), "--l0", str(hw["l0"]),
                             "--budget", str(c["budget"][t]), "--gens", "100000",
                             "--val-eps", str(c["val_eps"][t]), "--val-every", str(c["val_every"])]
        if self.method == "m3":
            return common + ["--bits", str(hw["bits"]), "--val-eps", str(c["m3_val_eps"]), "--moves", "adaround"]
        if self.variant == "catcma_hw":       # M4-CatCMA: full level grid on every target; k is a tuned knob
            g = ["--grid", "hw", "--bits", str(hw["bits"]), "--l0", str(hw["l0"])]
            return common + g + ["--grouping", "source", "--budget", str(c["budget"][t]),
                                 "--gens", "10000", "--val-eps", str(c["val_eps"][t]), "--val-every", str(c["val_every"])]
        g = ["--grid", self.variant] + (["--bits", str(hw["bits"]), "--l0", str(hw["l0"]),
                                         "--level-step", str(hw["m4_step"])] if self.variant == "hw" else [])
        budget = c.get("m4_budget", c["budget"][t])     # the same budget as M1/M2 (smoke: larger, see SMOKE)
        return common + g + ["--k", str(M4_K), "--grouping", "source", "--confirm-eps", str(c["m4_confirm"]),
                             "--budget", str(budget)]

    def script(self) -> str:
        if self.variant.startswith("catcma"):
            return "m4_catcma.py"
        return {"m1": "m1_tune.py", "m2": "m2_tune.py", "m3": "m3_quantize.py", "m4": "m4_grid.py"}[self.method]

    def rows(self) -> tuple[str, str]:
        """(method row, M0 row) of holdout_returns.npz."""
        if self.variant.startswith("catcma"):
            return ("M4_bestval", "M0")
        return {"m1": ("M1_bestval", "M0_shared"), "m2": ("M2_bestval", "M0"),
                "m3": ("M3", "M0"), "m4": ("M4", "M0")}[self.method]


def param_hash(spec: Spec, params: dict) -> str:
    key = json.dumps({"p": {k: params[k] for k in sorted(params)}, "f": spec.fixed_args(threads=False)}, sort_keys=True)
    return hashlib.sha1(key.encode()).hexdigest()[:12]


# ----------------------------------------------------------------------------- process control
class Control:
    """Children of all running runs, and the stop flags."""

    def __init__(self, root: Path):
        self.root = root
        self.stop_now = threading.Event()
        self.broken = False
        self.procs: set = set()
        self.lock = threading.Lock()

    def kill_all(self):
        with self.lock:
            for p in list(self.procs):
                if p.poll() is None:
                    try:
                        os.killpg(p.pid, signal.SIGKILL)
                    except (ProcessLookupError, PermissionError):
                        pass

    def request_stop_now(self, why: str):
        if not self.stop_now.is_set():
            print(f"\n*** stop now ({why}): killing all running runs ***", flush=True)
            self.stop_now.set()
        self.kill_all()

    def soft_stop(self) -> bool:
        return (self.root / "STOP").exists()

    def watch(self):
        while not self.stop_now.is_set():
            if (self.root / "STOP_NOW").exists():
                self.request_stop_now("STOP_NOW file")
            time.sleep(2)


class Interrupted(Exception):
    pass


def run_one(ctl: Control, cmd: list[str], out: Path) -> int:
    out.mkdir(parents=True, exist_ok=True)
    if ctl.stop_now.is_set():
        return -1
    with open(out / "log.txt", "w") as log:
        p = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=FT_ROOT, start_new_session=True)
        with ctl.lock:
            ctl.procs.add(p)
        if ctl.stop_now.is_set():
            ctl.kill_all()
        try:
            rc = p.wait()
        finally:
            with ctl.lock:
                ctl.procs.discard(p)
    return rc


def run_diff(out: Path, rows: tuple[str, str]) -> float:
    z = np.load(out / "holdout_returns.npz")
    return float(np.mean(z[rows[0]] - z[rows[1]]))


# ----------------------------------------------------------------------------- one study
def make_storage(optuna, path: Path):
    try:
        from optuna.storages.journal import JournalFileBackend
        backend = JournalFileBackend(str(path))
    except ImportError:                               # optuna < 4
        backend = optuna.storages.JournalFileStorage(str(path))
    return optuna.storages.JournalStorage(backend)


def _no_threads(args: list[str]) -> list[str]:
    out, skip = [], False
    for x in args:
        if skip:
            skip = False
        elif x == "--threads":
            skip = True
        else:
            out.append(x)
    return out


def m1_source_of(spec: Spec, root: Path) -> Path | None:
    """M3 only: the runs folder of the best trial of the M1 study it quantizes (None if missing)."""
    try:
        return Path(json.loads((root / f"m1_{spec.variant}_{spec.task}" / "best.json").read_text())["runs_dir"])
    except (OSError, ValueError, KeyError):
        return None


class _SpaceProbe:
    """Stands in for an Optuna trial and records every suggest_* call: the search space, as data."""

    def __init__(self):
        self.space = {}

    def suggest_float(self, name, low, high, log=False):
        self.space[name] = ["float", low, high, bool(log)]
        return low

    def suggest_int(self, name, low, high):
        self.space[name] = ["int", low, high]
        return low

    def suggest_categorical(self, name, choices):
        self.space[name] = ["categorical", list(choices)]
        return choices[0]


def space_signature(spec: Spec) -> dict:
    probe = _SpaceProbe()
    space(probe, spec.method, spec.variant, spec.task, spec.target)
    return json.loads(json.dumps(probe.space))       # JSON round trip, as stored in best.json


def check_same_setup(spec: Spec, sdir: Path, root: Path):
    """A study folder must not mix setups: e.g. a 10k-episode study resumed with --budget 20000 would
    otherwise count as finished (or mix trials of both budgets). Compares best.json with the current setup."""
    try:
        old = json.loads((sdir / "best.json").read_text())
    except (OSError, ValueError):
        return
    stored = old.get("fixed_args")
    stored_space = old.get("space")
    if stored_space != space_signature(spec):
        was = json.dumps(stored_space) if stored_space is not None else "not recorded (study made before 2026-12-08)"
        raise SystemExit(f"{spec.name} in {sdir} was run with the search space\n  {was}\nbut the current one is\n  "
                         f"{json.dumps(space_signature(spec))}\nUse another --results folder, or move that study folder away.")
    if stored is not None and _no_threads(stored) != spec.fixed_args(threads=False):
        raise SystemExit(f"{spec.name} in {sdir} was run with\n  {' '.join(_no_threads(stored))}\nbut the current "
                         f"setup is\n  {' '.join(spec.fixed_args(threads=False))}\n(e.g. another --budget). Use "
                         f"another --results folder, or move that study folder away.")
    if spec.method == "m3" and old.get("m1_source"):
        cur = m1_source_of(spec, root)
        if cur is not None and cur.name != Path(old["m1_source"]).name:
            raise SystemExit(f"{spec.name} quantized M1 trial {Path(old['m1_source']).name}, but the best M1 trial "
                             f"is now {cur.name}. Move {sdir} away so M3 is re-run on the new M1 result.")


def run_study(spec: Spec, nets: list[int], n_trials: int, a, ctl: Control, root: Path):
    import optuna
    from optuna.trial import TrialState

    sdir = root / spec.name
    check_same_setup(spec, sdir, root)
    sdir.mkdir(parents=True, exist_ok=True)
    storage = make_storage(optuna, sdir / "journal.log")
    g = grid(spec.method, spec.variant)
    # Seed the sampler with the number of trials already stored: a resumed driver must not replay
    # the same random start-up suggestions (that would repeat already finished trials).
    n_prev = len(optuna.create_study(study_name=spec.name, storage=storage, direction="maximize",
                                     load_if_exists=True).trials)
    sampler = (optuna.samplers.GridSampler(g, seed=n_prev) if g else
               optuna.samplers.TPESampler(seed=n_prev, multivariate=True, n_startup_trials=max(5, n_trials // 3)))
    study = optuna.create_study(study_name=spec.name, storage=storage, direction="maximize",
                                sampler=sampler, load_if_exists=True)
    if g:
        n_trials = int(np.prod([len(v) for v in g.values()]))

    # --- recover from an interrupted driver (also after kill -9) ---
    trials = study.get_trials(deepcopy=False)
    for t in trials:
        if t.state == TrialState.RUNNING:
            storage.set_trial_user_attr(t._trial_id, "interrupted", True)
            storage.set_trial_state_values(t._trial_id, TrialState.FAIL)
    trials = study.get_trials(deepcopy=False)
    alive = {param_hash(spec, t.params) for t in trials if t.state in (TrialState.COMPLETE, TrialState.WAITING)}
    for t in trials:
        if t.state == TrialState.FAIL and t.user_attrs.get("interrupted") and t.params:
            h = param_hash(spec, t.params)
            if h not in alive:
                study.enqueue_trial(t.params, skip_if_exists=False)
                alive.add(h)
                print(f"  re-queued interrupted trial {t.number}: {t.params}")

    def n_complete():
        return sum(t.state == TrialState.COMPLETE for t in study.get_trials(deepcopy=False))

    src_runs = m1_source_of(spec, root) if spec.method == "m3" else None   # recorded in best.json

    def save_summary():
        """trials.csv and best.json, rebuilt from the journal (the source of truth)."""
        try:
            study.trials_dataframe().to_csv(sdir / "trials.csv", index=False)
            b = study.best_trial
            (sdir / "best.json").write_text(json.dumps(
                {"study": spec.name, "value": b.value, "params": b.params, "trial": b.number,
                 "runs_dir": b.user_attrs.get("runs_dir"), "cli": to_cli(b.params),
                 "fixed_args": spec.fixed_args(), "space": space_signature(spec), "n_nets": len(nets), "reps": spec.reps,
                 "per_net_mean_diff": b.user_attrs.get("per_net_mean_diff"),
                 **({"m1_source": str(src_runs)} if src_runs is not None else {})}, indent=1))
        except ValueError:
            pass

    if n_complete() >= n_trials:
        # Rewritten also here: a power cut right after the last trial can leave best.json empty,
        # and the M3 study reads the M1 best.json.
        save_summary()
        print(f"[{spec.name}] already has {n_complete()}/{n_trials} trials, skipping")
        return study

    if spec.method == "m3" and src_runs is None:
        raise SystemExit(f"{spec.name} needs the M1 study first "
                         f"({root / f'm1_{spec.variant}_{spec.task}' / 'best.json'} missing)")

    rows = spec.rows()
    walls = []
    fails = [0]

    def objective(trial):
        params = space(trial, spec.method, spec.variant, spec.task, spec.target)
        h = param_hash(spec, params)
        rdir = sdir / "runs" / h
        trial.set_user_attr("runs_dir", str(rdir))
        jobs = []
        for ns in nets:
            for rep in range(spec.reps):
                out = rdir / f"net{ns:02d}_rep{rep}"
                cmd = [sys.executable, str(HERE / spec.script())] + spec.fixed_args() + to_cli(params) + \
                      ["--net-seed", str(ns), "--rep", str(rep), "--out", str(out)]
                if spec.method == "m3":
                    cmd += ["--source", str(src_runs / f"net{ns:02d}_rep{rep}" / "weights_bestval.json")]
                jobs.append((out, cmd))
        todo = [(o, c) for o, c in jobs if not run_complete(o, need_npz=True)]   # damaged runs are re-done
        t0 = time.time()
        print(f"[{spec.name}] trial {trial.number}: {params}  ({len(jobs)} runs, {len(jobs) - len(todo)} cached)",
              flush=True)
        with ThreadPoolExecutor(max_workers=a.parallel) as ex:
            rcs = list(ex.map(lambda j: run_one(ctl, j[1], j[0]), todo))
        if ctl.stop_now.is_set():
            trial.set_user_attr("interrupted", True)
            raise Interrupted()
        bad = [str(o) for (o, _), rc in zip(todo, rcs) if rc != 0]
        if bad:
            raise RuntimeError(f"{len(bad)} runs failed, e.g. {bad[0]}/log.txt")
        diffs = {(ns, rep): run_diff(rdir / f"net{ns:02d}_rep{rep}", rows) for ns in nets for rep in range(spec.reps)}
        per_net = {f"net{ns:02d}": float(np.mean([diffs[(ns, r)] for r in range(spec.reps)])) for ns in nets}
        value = float(np.mean(list(diffs.values())))
        se = float(np.std(list(per_net.values()), ddof=1) / math.sqrt(len(nets))) if len(nets) > 1 else float("nan")
        trial.set_user_attr("per_net_mean_diff", per_net)
        trial.set_user_attr("se_over_nets", se)
        wall = time.time() - t0
        trial.set_user_attr("wall_s", wall)
        if todo:
            walls.append(wall)
        left = max(0, n_trials - n_complete() - 1)
        eta = f", ETA of this study ~{np.mean(walls) * left / 3600:.1f} h" if walls else ""
        print(f"[{spec.name}] trial {trial.number} -> {value:+.3f} (SE over nets {se:.3f}) in {wall / 60:.1f} min{eta}",
              flush=True)
        return value

    def after_trial(study, ft):
        if ft.state == TrialState.FAIL and not ft.user_attrs.get("interrupted"):
            fails[0] += 1
            if fails[0] >= 3:
                print(f"[{spec.name}] 3 failed trials: stopping (see the runs' log.txt)", flush=True)
                ctl.broken = True
                study.stop()
                return
        elif ft.state == TrialState.COMPLETE:
            fails[0] = 0
        save_summary()
        if n_complete() >= n_trials:
            study.stop()
        if ctl.soft_stop():
            print("STOP file found: stopping after this trial", flush=True)
            study.stop()

    print(f"\n=== study {spec.name}: {n_trials} trials x {len(nets)} networks x {spec.reps} reps "
          f"= {len(nets) * spec.reps} runs per trial, {a.parallel} x {a.threads} threads", flush=True)
    study.optimize(objective, callbacks=[after_trial], catch=(RuntimeError,))
    return study


# ----------------------------------------------------------------------------- estimate
def est_run_episodes(spec: Spec, n_conn: float) -> float:
    c, t = spec.cfg, spec.task
    lam = 4 + math.floor(3 * math.log(n_conn))
    obj = c["obj_eps"]
    if spec.variant.startswith("catcma"):
        # budget + validation (center and M0) + best uniform network + hold-out of 4 networks.
        # lambda from k + #source neurons (~ half the connections in the selected networks); k = mid-range
        lam = 4 + math.floor(3 * math.log((2 + 2 ** TARGETS[spec.target]["bits"]) / 2 + n_conn / 2))
        b = c["budget"][t]
        gens = b / ((lam + 1) * 10)
        n_uni = 2 ** TARGETS[spec.target]["bits"] - 1 if spec.target else 6
        return b + c["val_eps"][t] * (gens / c["val_every"] + 1) + n_uni * c["val_eps"][t] + 4 * obj
    if spec.method in ("m1", "m2"):
        b = c["budget"][t]
        gens = b / ((lam + 1) * 10)
        val = c["val_eps"][t] * (gens / c["val_every"] + 1)        # center per checkpoint + M0 once
        extra = 0
        if spec.method == "m2":
            extra = (2 ** TARGETS[spec.target]["bits"] - 1) * c["val_eps"][t]   # best uniform level
        return b + val + extra + (3 if spec.method == "m1" else 4) * obj
    if spec.method == "m3":
        return 5 * obj + 2 * (20 + c["m3_val_eps"]) + 2000    # + behaviour replays (~ 2k episode-equivalents)
    # m4: the budget (screening + confirmation) plus the hold-out of M0, M4 and the best diagonal
    return c.get("m4_budget", c["budget"][t]) + 3 * obj


def estimate(specs, a, reg):
    print(f"Estimated machine time with {a.parallel} x {a.threads} = {a.parallel * a.threads} threads "
          f"(rates: the lower of the pilot tuning rate and the configs/selection/ rate, user PC; mullo may differ)\n")
    print(f"{'study':34s} {'trials':>6s} {'runs/trial':>10s} {'episodes/run':>12s} {'h/trial':>8s} {'hours':>7s}")
    tot, by_task = 0.0, {}
    for spec, nets, n_trials in specs:
        sel = FT_ROOT / "configs" / "selection" / f"{spec.task}.json"
        rate, n_conn = RATE[spec.task], 50.0
        if sel.exists():
            d = json.loads(sel.read_text())
            rate = min(rate, d.get("episodes_per_s_per_thread", rate))   # conservative: tuning batches are smaller
        csvp = FT_ROOT / "configs" / "selection" / f"{spec.task}.csv"
        if csvp.exists():
            import csv
            rk = reg[spec.task].get("rank")
            nc = [float(r["n_conn"]) for r in csv.DictReader(open(csvp)) if rk is None or int(r["rank"]) == rk]
            n_conn = float(np.mean(nc)) if nc else n_conn
        g = grid(spec.method, spec.variant)
        nt = int(np.prod([len(v) for v in g.values()])) if g else n_trials
        runs = len(nets) * spec.reps
        eps = est_run_episodes(spec, n_conn)
        h_trial = runs * eps / (rate * a.parallel * a.threads) / 3600
        print(f"{spec.name:34s} {nt:6d} {runs:10d} {eps:12,.0f} {h_trial:8.2f} {h_trial * nt:7.1f}")
        tot += h_trial * nt
        by_task[spec.task] = by_task.get(spec.task, 0) + h_trial * nt
    print(f"\nTotal ≈ {tot:.0f} h ({tot / 24:.1f} days) on {a.parallel * a.threads} threads; per task: "
          + ", ".join(f"{k} {v:.0f} h" for k, v in by_task.items()))


# ----------------------------------------------------------------------------- main
def parse_trials(s: str | None) -> dict:
    if not s:
        return {}
    if "=" not in s:
        return {"*": int(s)}
    return {k: int(v) for k, v in (kv.split("=") for kv in s.split(","))}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--studies", default="all", help="comma list of m1:cmaes, m1:slres, m1:slres_paired, m4:wann, m2:cmawm, m2:cat, m4:hw, m4:catcma_hw; or all")
    ap.add_argument("--tasks", default="disc_mc,acrobot,car")
    ap.add_argument("--targets", default="odin,spinnaker2")
    ap.add_argument("--trials", default=None,
                    help="override the trials per study (default 10 x number of hyper-parameters); one value or per task car=20")
    ap.add_argument("--reps", type=int, default=10, help="repetitions per network in every trial")
    ap.add_argument("--net-seeds", default="all", help="'all' (registry seeds of the selected rank) or e.g. 0,1,2")
    ap.add_argument("--parallel", type=int, default=8, help="P: runs at the same time")
    ap.add_argument("--threads", type=int, default=8, help="T: OpenMP threads per run")
    ap.add_argument("--results", default="results_optuna")
    ap.add_argument("--estimate", action="store_true", help="print the expected duration of every study and exit")
    ap.add_argument("--best", action="store_true", help="print the best parameters of every study and exit")
    ap.add_argument("--smoke", action="store_true", help="tiny budgets, 2 trials, 2 reps, results_optuna_smoke/")
    ap.add_argument("--budget", type=int, default=None,
                    help="M1/M2/M4 episode budget per run for every task (default 10000). A study folder keeps "
                         "the budget it was started with: use a new --results folder for another budget")
    a = ap.parse_args()

    cfg = SMOKE if a.smoke else TRIAL
    if a.budget is not None:
        cfg = {**cfg, "budget": {t: a.budget for t in cfg["budget"]}}
        cfg.pop("m4_budget", None)
    if a.smoke:
        a.results = "results_optuna_smoke" if a.results == "results_optuna" else a.results
        a.reps = min(a.reps, 2)
    root = FT_ROOT / a.results
    reg = load_network_registry()
    trials_map = parse_trials(a.trials)
    names = (STAGE_A + STAGE_B) if a.studies == "all" else a.studies.split(",")

    specs = []
    for task in a.tasks.split(","):
        if a.net_seeds == "all":
            if "seeds" not in reg[task]:
                sys.exit(f"configs/networks.json has no 'seeds' for {task}: run python/tools/select_networks.py --write")
            nets = [int(s) for s in reg[task]["seeds"]]
        else:
            nets = [int(s) for s in a.net_seeds.split(",")]
        if a.smoke:
            nets = nets[:2]
        for nm in (STAGE_A + STAGE_B):           # fixed order (stage A, then stage B)
            if nm not in names:
                continue
            method, variant = nm.split(":")
            stage_b = nm in STAGE_B
            for target in (a.targets.split(",") if stage_b else [None]):
                n_trials = 2 if a.smoke else trials_map.get(task, trials_map.get("*", TRIALS_PER_HP * n_hparams(method, variant)))
                specs.append((Spec(method, variant, task, target, cfg, a.reps, a.threads), nets, n_trials))

    if a.estimate:
        estimate(specs, a, reg)
        return
    if a.best:
        for spec, _, _ in specs:
            b = root / spec.name / "best.json"
            if b.exists():
                d = json.loads(b.read_text())
                print(f"{spec.name:34s} {d['value']:+9.3f}  {' '.join(d['cli'])}")
            else:
                print(f"{spec.name:34s} (no completed trial)")
        return

    try:
        import optuna
    except ImportError:
        sys.exit("optuna is not installed: python3 -m pip install --user optuna")
    optuna.logging.set_verbosity(optuna.logging.WARNING)

    root.mkdir(parents=True, exist_ok=True)
    pidf = root / "driver.pid"
    if pidf.exists():
        # After a power cut / reboot the pid file is stale and its number may now belong to another
        # process (even another user's): only a live process running this script counts.
        try:
            old = int(pidf.read_text())
            cmdline = Path(f"/proc/{old}/cmdline").read_bytes()
            if b"optuna_tune" in cmdline and old != os.getpid():
                sys.exit(f"another driver (pid {old}) is running on {root}; stop it first")
        except (OSError, ValueError):
            pass
    pidf.write_text(str(os.getpid()))
    for f in ("STOP", "STOP_NOW"):
        (root / f).unlink(missing_ok=True)

    ctl = Control(root)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        if sig == signal.SIGHUP and signal.getsignal(sig) == signal.SIG_IGN:
            continue                     # started with nohup: a logout must NOT stop the campaign
        signal.signal(sig, lambda s, _f: ctl.request_stop_now(signal.Signals(s).name))
    threading.Thread(target=ctl.watch, daemon=True).start()

    print(f"{len(specs)} studies; {a.parallel} runs in parallel x {a.threads} threads = "
          f"{a.parallel * a.threads} hardware threads. Stop now: kill {os.getpid()}  |  after this trial: "
          f"touch {root / 'STOP'}", flush=True)
    try:
        for spec, nets, n_trials in specs:
            if ctl.soft_stop() or ctl.stop_now.is_set():
                break
            try:
                run_study(spec, nets, n_trials, a, ctl, root)
            except Interrupted:
                break
            if ctl.broken:
                break
    finally:
        stopped = ctl.stop_now.is_set() or ctl.soft_stop()
        ctl.stop_now.set()
        ctl.kill_all()
        pidf.unlink(missing_ok=True)
    if ctl.broken:
        sys.exit("stopped: a study had 3 failed trials")
    print("stopped; run the same command to resume" if stopped else "done", flush=True)


if __name__ == "__main__":
    main()
