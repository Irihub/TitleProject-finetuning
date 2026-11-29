#!/usr/bin/env python3
"""Run EVERY fine-tuning method once (one repetition by default), then build tables and figures.

This is a pilot suite: its purpose is per-method time estimates and a first look at the results.
It is NOT the experiment. It writes to its own results root (default results_pilot/), so the real
runs in results/ never skip a configuration because a pilot already produced it.

Order (each phase is one or more run_batch.py calls; resumable, finished runs are skipped):
  1. Stage A   M1   engines cmaes, slres, slres_paired            per task
  2. Stage A   M4   grid wann (k = 2, source grouping)
  3. Stage B   for each target (odin, spinnaker2):
               M3   quantize each M1 result (RTN vs behaviour matching)
               M2   engines cmawm, oneplus                         per task
               M4   grid hw (M4-HW)
  4. report.py  -> <results>/report/ (report.md, CSV tables, PNG/PDF figures)

Tasks run in the order disc_mc, acrobot, car (cheapest first), so if time runs out the
cheap tasks are complete.

Pilot settings (per task where it matters; README "Findings so far" explains the choices):
  tuning budget   car 50k, disc_mc 200k, acrobot 200k episodes (car is ~15x slower; its full
                  200k-episode time is extrapolated in the report)
  validation      car 200, others 100 episodes every 10 generations
  hold-out        500 episodes, the same fixed seeds for every method
  M1 sigma0       car 0.35, disc_mc 0.1, acrobot 0.35 (log-weight)
  M2 sigma0       car 1.0, disc_mc 0.3, acrobot 1.0 ODIN levels; x L0/4 for other targets
                  (SpiNNaker 2 levels are half as wide, so the same relative step is 2x levels)
  oneplus         --confirm-eps 100
  M3              --calib-eps 20
  M4              --screen-eps 200 --confirm-eps 300
  seeds           --pilot for every method (the suite never touches the definitive hold-out)

Usage (from finetuning/, in WSL):
  python3 python/run_suite.py                      # full pilot suite, then the report
  python3 python/run_suite.py --smoke              # tiny budgets, results_smoke/ (checks the pipeline, ~5 min)
  python3 python/run_suite.py --reps 1 --tasks disc_mc,acrobot   # add a repetition later
  python3 python/run_suite.py --phases report      # rebuild the report only
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
FT_ROOT = HERE.parent

TASK_ORDER = ["disc_mc", "acrobot", "car"]
M1_ENGINES = "cmaes,slres,slres_paired"
M2_ENGINES = "cmawm,oneplus"
M1_SIGMA = {"car": 0.35, "disc_mc": 0.1, "acrobot": 0.35}
M2_SIGMA_ODIN = {"car": 1.0, "disc_mc": 0.3, "acrobot": 1.0}
L0 = {"odin": 4, "spinnaker2": 8}

PILOT = {"budget": {"car": 50_000, "disc_mc": 200_000, "acrobot": 200_000},
         "val_eps": {"car": 200, "disc_mc": 100, "acrobot": 100}, "val_every": 10,
         "hold_eps": 500, "confirm_eps": 100, "calib_eps": 20, "m3_val_eps": 30,
         "screen_eps": 200, "m4_confirm_eps": 300}
SMOKE = {"budget": {"car": 600, "disc_mc": 600, "acrobot": 600},
         "val_eps": {"car": 5, "disc_mc": 5, "acrobot": 5}, "val_every": 2,
         "hold_eps": 20, "confirm_eps": 5, "calib_eps": 2, "m3_val_eps": 3,
         "screen_eps": 3, "m4_confirm_eps": 5}
ALL_PHASES = ["m1", "m4a", "m3", "m2", "m4hw", "report"]


def parse_map(s: str | None) -> dict:
    return dict((k, int(v)) for k, v in (kv.split("=") for kv in s.split(","))) if s else {}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--smoke", action="store_true", help="tiny budgets into results_smoke/ (pipeline check)")
    ap.add_argument("--results", default=None, help="results root under finetuning/ "
                    "(default results_pilot, or results_smoke with --smoke)")
    ap.add_argument("--tasks", default=",".join(TASK_ORDER))
    ap.add_argument("--targets", default="odin,spinnaker2")
    ap.add_argument("--reps", default="0")
    ap.add_argument("--parallel", type=int, default=1, help="runs at the same time (default 1: clean timings)")
    ap.add_argument("--threads", type=int, default=16, help="OpenMP threads per run")
    ap.add_argument("--budget", default=None, help="override tuning budgets, e.g. car=100000,disc_mc=200000")
    ap.add_argument("--phases", default=",".join(ALL_PHASES), help=f"subset of {ALL_PHASES}")
    ap.add_argument("--dry-run", action="store_true", help="print the run_batch commands of every phase")
    a = ap.parse_args()

    cfg = SMOKE if a.smoke else PILOT
    budget = {**cfg["budget"], **parse_map(a.budget)}
    res = a.results or ("results_smoke" if a.smoke else "results_pilot")
    tasks = [t for t in TASK_ORDER if t in a.tasks.split(",")] + \
            [t for t in a.tasks.split(",") if t not in TASK_ORDER]
    targets = a.targets.split(",")
    phases = a.phases.split(",")
    hold = ["--hold-eps", str(cfg["hold_eps"])]
    t_suite = time.time()
    failures = []

    def batch(title, method, task_list, extra, engines=None, grids=None, target=None, sigma=None):
        cmd = [sys.executable, str(HERE / "run_batch.py"), "--method", method, "--results", res,
               "--tasks", ",".join(task_list), "--reps", a.reps,
               "--parallel", str(a.parallel), "--threads", str(a.threads)]
        if engines:
            cmd += ["--engines", engines]
        if grids:
            cmd += ["--m4-grids", grids]
        if target:
            cmd += ["--target", target]
        if sigma is not None:
            cmd += ["--sigma0", f"{sigma:g}"]
        if a.dry_run:
            cmd += ["--dry-run"]
        cmd += ["--"] + [str(x) for x in extra]
        el = (time.time() - t_suite) / 60
        print(f"\n===== [{time.strftime('%H:%M:%S')} | +{el:.0f} min] {title}", flush=True)
        rc = subprocess.call(cmd, cwd=FT_ROOT)
        if rc != 0:
            failures.append(title)

    def tune_extra(task):
        return ["--budget", budget[task], "--gens", 9999, "--eps", 10, "--val-every", cfg["val_every"],
                "--val-eps", cfg["val_eps"][task], "--pilot"] + hold

    m4_extra = ["--screen-eps", cfg["screen_eps"], "--confirm-eps", cfg["m4_confirm_eps"], "--pilot"] + hold

    if "m1" in phases:
        for t in tasks:
            batch(f"Stage A | M1 ({M1_ENGINES}) | {t}", "m1", [t], tune_extra(t),
                  engines=M1_ENGINES, sigma=M1_SIGMA.get(t))
    if "m4a" in phases:
        batch("Stage A | M4 (wann grid, k=2)", "m4", tasks, m4_extra, grids="wann")
    for tg in targets:
        if "m3" in phases:
            batch(f"Stage B {tg} | M3 vs RTN of each M1 result", "m3", tasks,
                  ["--calib-eps", cfg["calib_eps"], "--val-eps", cfg["m3_val_eps"], "--pilot"] + hold,
                  engines=M1_ENGINES, target=tg)
        if "m2" in phases:
            for t in tasks:
                batch(f"Stage B {tg} | M2 ({M2_ENGINES}) | {t}", "m2", [t],
                      tune_extra(t) + ["--confirm-eps", cfg["confirm_eps"]], engines=M2_ENGINES, target=tg,
                      sigma=M2_SIGMA_ODIN.get(t, 1.0) * L0[tg] / 4)
        if "m4hw" in phases:
            batch(f"Stage B {tg} | M4-HW (k=2)", "m4", tasks, m4_extra, grids="hw", target=tg)

    if "report" in phases and not a.dry_run:
        print(f"\n===== [{time.strftime('%H:%M:%S')}] report", flush=True)
        rc = subprocess.call([sys.executable, str(HERE / "report.py"), "--results", res], cwd=FT_ROOT)
        if rc != 0:
            failures.append("report")

    print(f"\nsuite finished in {(time.time() - t_suite) / 60:.1f} min; "
          f"{'all phases ok' if not failures else 'FAILED: ' + '; '.join(failures)}")
    print(f"results: {FT_ROOT / res}   report: {FT_ROOT / res / 'report' / 'report.md'}")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
