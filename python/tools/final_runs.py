#!/usr/bin/env python3
"""Definitive runs with the best Optuna hyper-parameters of every study, at the full budget.

For every study folder of an Optuna root (best.json), it builds the same runs `run_batch.py` would
(one run per task x network x repetition; the same output folders under --results), with
  * the best trial's parameters (best.json "cli"),
  * the study's fixed arguments (best.json "fixed_args": --gens, --val-eps, --val-every, --moves,
    --confirm-eps, ...), except those that differ in the definitive runs:
      --budget  -> --budget (default 200000; only methods that have a budget: M1, M2, M4)
      --hold-eps -> --hold-eps (default 500, the proposal's hold-out episodes)
      --seed-set optuna -> dropped (definitive runs use the "final" seed ranges)
      --threads -> --threads
and runs them all in ONE pool of --parallel P runs x --threads T (longest runs first, so the
machine stays full).

M3 is NOT tuned with Optuna (user decision 2026-12-17: its only knob, the calibration episodes, made no
difference beyond noise in the 10k campaign). For every M1 study of the root (CMA-ES, SLR-ES, paired
SLR-ES) and every --targets hardware, M3 quantizes the M1 run of the same network and repetition with
--m3-calib-eps (default 20) and --m3-val-eps (default 30) calibration/validation episodes; each M3 run
also evaluates RTN, so RTN comes with it. M3 runs start after every other run has finished. M3 study
folders in an old Optuna root are ignored.

Studies: exactly the studies of the Optuna root (every folder with a best.json), and only them, plus
the M3 runs derived from its M1 studies; --tasks / --targets / --methods narrow the set. A method
without a study in the root does not run.
Before anything runs it checks that the networks of the current configs/networks.json are the ones
the Optuna runs used (same net and override files for every network seed).

Usage (from finetuning/, WSL / Linux):
  python3 python/tools/final_runs.py --optuna results_optuna_10k --dry-run          # what would run + estimate
  nohup python3 python/tools/final_runs.py --optuna results_optuna_10k --reps 0-5 \\
        --parallel 55 --threads 6 > final_runs.log 2>&1 &
  then, for the power re-estimate after 6 repetitions:
  python3 python/tools/power_analysis.py --results results
  and the remaining repetitions with --reps 6-9 (or what the power analysis says).

STOP / RESUME: Ctrl+C, kill $(cat results/final_runs.pid), or touch results/STOP_NOW kills every
running run at once; touch results/STOP lets the running runs finish and starts no new one.
Run the same command again to resume (complete runs are skipped, killed ones are redone).
Provenance: results/final_runs_manifest.json (Optuna root, best trial and parameters of every study).
Timing: results/batch_timing.csv (same format as run_batch.py).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import signal
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

HERE = Path(__file__).resolve().parent
PY = HERE.parent
FT_ROOT = PY.parent
sys.path.insert(0, str(PY))
import run_batch as RB  # noqa: E402
from optuna_tune import Control, run_one  # noqa: E402  (optuna itself is imported lazily there)
from ftlib.evaluator import load_network_registry, resolve_network  # noqa: E402

BITS_TARGET = {v["bits"]: k for k, v in RB.TARGETS.items()}
# set by run_batch.py itself (from the options below) or different in the definitive runs
DROP = {"--task", "--seed-set", "--threads", "--engine", "--bits", "--l0", "--grid", "--level-step", "--k",
        "--grouping", "--budget", "--hold-eps"}
TASK_ORDER = {"car": 0, "acrobot": 1, "disc_mc": 2}


def parse_flags(tokens: list[str]) -> list[tuple[str, str | None]]:
    """['--a', '1', '--flag', '--b', 'x'] -> [('--a','1'), ('--flag',None), ('--b','x')]."""
    out, i = [], 0
    while i < len(tokens):
        t = tokens[i]
        if not t.startswith("--"):
            raise ValueError(f"unexpected token {t!r} in {tokens}")
        if i + 1 < len(tokens) and not tokens[i + 1].startswith("--"):
            out.append((t, tokens[i + 1]))
            i += 2
        else:
            out.append((t, None))
            i += 1
    return out


def flat(pairs) -> list[str]:
    return [x for k, v in pairs for x in ([k] if v is None else [k, v])]


def study_kind(name: str) -> tuple[str, str]:
    """(method, variant) from the study folder name: m1_cmaes_car -> (m1, cmaes),
    m4_catcma_hw_car_odin -> (m4, catcma_hw), m3_cmaes_car_odin -> (m3, cmaes)."""
    method, rest = name.split("_", 1)
    for v in ("slres_paired", "catcma_hw", "cmaes", "slres", "cmawm", "cat", "oneplus", "wann", "hw"):
        if rest.startswith(v + "_"):
            return method, v
    raise ValueError(f"unknown study {name}")


def study_plan(d: Path, a) -> dict:
    """The run_batch command line of one study, from its best.json."""
    b = json.loads((d / "best.json").read_text())
    method, variant = study_kind(d.name)
    fixed = dict(parse_flags(b["fixed_args"]))
    cli = parse_flags(b["cli"])
    task = fixed["--task"]
    target = BITS_TARGET[int(fixed["--bits"])] if "--bits" in fixed else None
    if target and "--l0" in fixed and int(fixed["--l0"]) != RB.TARGETS[target]["l0"]:
        raise SystemExit(f"{d.name}: L0 {fixed['--l0']} is not the {target} preset")
    rb = ["--method", method, "--tasks", task, "--net-seeds", "all", "--reps", a.reps,
          "--parallel", str(a.parallel), "--threads", str(a.threads), "--results", a.results]
    if target:
        rb += ["--target", target]
    if method in ("m1", "m2", "m3"):
        rb += ["--engines", variant]
    else:
        rb += ["--m4-grids", variant, "--m4-grouping", fixed.get("--grouping", "source")]
        if variant == "catcma_hw":
            rb += ["--catcma-k", dict(cli)["--k"]]
            cli = [(k, v) for k, v in cli if k != "--k"]
        else:
            rb += ["--m4-k", fixed["--k"]]
            if "--level-step" in fixed:
                rb += ["--m4-level-step", fixed["--level-step"]]
    extra = flat(cli) + flat([(k, v) for k, v in parse_flags(b["fixed_args"]) if k not in DROP])
    if "--budget" in fixed:
        extra += ["--budget", str(a.budget)]
    extra += ["--hold-eps", str(a.hold_eps)]
    return {"study": d.name, "method": method, "variant": variant, "task": task, "target": target,
            "value": b["value"], "trial": b["trial"], "params": b["params"], "optuna_budget":
            int(fixed["--budget"]) if "--budget" in fixed else None, "runs_dir": b.get("runs_dir"),
            "argv": rb + ["--"] + extra, "dir": d}


def m3_plan(m1: dict, target: str, a) -> dict:
    """M3 (and RTN) of the M1 runs of study `m1` on one hardware target: fixed settings, no Optuna."""
    rb = ["--method", "m3", "--tasks", m1["task"], "--net-seeds", "all", "--reps", a.reps,
          "--parallel", str(a.parallel), "--threads", str(a.threads), "--results", a.results,
          "--target", target, "--engines", m1["variant"]]
    extra = ["--calib-eps", str(a.m3_calib_eps), "--val-eps", str(a.m3_val_eps), "--moves", "adaround",
             "--hold-eps", str(a.hold_eps)]
    params = {"calib_eps": a.m3_calib_eps}
    return {"study": f"m3_{m1['variant']}_{m1['task']}_{target} (fixed)", "method": "m3", "variant": m1["variant"],
            "task": m1["task"], "target": target, "value": None, "trial": None, "params": params,
            "optuna_budget": None, "runs_dir": None, "argv": rb + ["--"] + extra, "dir": None}


def best_trial_runs(p: dict) -> list[dict]:
    """summary.json of the best trial's runs (stored under <study>/runs/<id>/netSS_repR/)."""
    if p["dir"] is None:                         # M3: no Optuna study
        return []
    rid = Path(p["runs_dir"] or "").name
    root = p["dir"] / "runs" / rid
    return [json.loads(s.read_text()) for s in sorted(root.glob("net*_rep*/summary.json"))] if rid else []


def check_networks(p: dict, runs: list[dict], reg: dict) -> str | None:
    seen = {}
    for s in runs:
        seen.setdefault(int(s["net_seed"]), s)
    for ns, s in seen.items():
        cur = resolve_network(p["task"], ns, reg)
        for key in ("net", "override"):
            if key in s and Path(str(s[key])).as_posix() != Path(str(cur[key])).as_posix():
                return f"net seed {ns}: Optuna used {key} {s[key]}, configs/networks.json gives {cur[key]}"
    return None


def cost_per_run(p: dict, runs: list[dict], a) -> float | None:
    """Expected thread-seconds of one definitive run: the best trial's mean, scaled to the budget."""
    ts = [s["wall_seconds_total"] * s.get("server_threads", 1) for s in runs if "wall_seconds_total" in s]
    if not ts:
        return None
    scale = a.budget / p["optuna_budget"] if p["optuna_budget"] else 1.0
    return sum(ts) / len(ts) * scale


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--optuna", required=True, help="Optuna root (relative to finetuning/ or absolute)")
    ap.add_argument("--results", default="results", help="results root of the definitive runs (relative to finetuning/)")
    ap.add_argument("--budget", type=int, default=200_000, help="tuning episodes per run (M1, M2, M4)")
    ap.add_argument("--hold-eps", type=int, default=500)
    ap.add_argument("--m3-calib-eps", type=int, default=20, help="M3 calibration episodes (fixed, not tuned)")
    ap.add_argument("--m3-val-eps", type=int, default=30, help="M3 behaviour-validation episodes")
    ap.add_argument("--reps", default="0-5", help="repetitions per network, e.g. 0-5, then 6-9")
    ap.add_argument("--parallel", type=int, default=55)
    ap.add_argument("--threads", type=int, default=6)
    ap.add_argument("--tasks", default="car,disc_mc,acrobot")
    ap.add_argument("--targets", default="odin,spinnaker2")
    ap.add_argument("--methods", default="m1,m2,m3,m4", help="filter, e.g. m1 or m2,m3")
    ap.add_argument("--dry-run", action="store_true", help="print the plan and the estimate; run nothing")
    ap.add_argument("--show-commands", action="store_true", help="with --dry-run: also every run's command line")
    ap.add_argument("--skip-net-check", action="store_true")
    a = ap.parse_args()

    oroot = Path(a.optuna) if Path(a.optuna).is_absolute() else FT_ROOT / a.optuna
    tasks, targets, methods = a.tasks.split(","), a.targets.split(","), a.methods.split(",")
    reg = load_network_registry()
    plans, m1_plans = [], []
    for d in sorted(x for x in oroot.iterdir() if (x / "best.json").exists()):
        if d.name.startswith("m3_"):             # M3 is not tuned any more (old roots): see m3_plan
            continue
        p = study_plan(d, a)
        if p["method"] == "m1" and p["task"] in tasks:
            m1_plans.append(p)                   # M3's sources, even when --methods leaves M1 out
        if p["task"] not in tasks or p["method"] not in methods or (p["target"] and p["target"] not in targets):
            continue
        plans.append(p)
    n_studies = len(plans)
    if "m3" in methods:
        plans += [m3_plan(m1, t, a) for m1 in m1_plans for t in targets]
    print(f"{n_studies} studies from {oroot} + {len(plans) - n_studies} fixed M3 sets\n")

    jobs, total_ts, problems = [], 0.0, []
    print(f"{'study':34s} {'trial':>5s} {'value':>10s} {'runs':>5s} {'h/run':>6s}  parameters")
    for p in plans:
        runs = best_trial_runs(p)
        if not a.skip_net_check and p["dir"] is not None:     # M3 uses the networks of its M1 runs
            if not runs:
                problems.append(f"{p['study']}: no runs of the best trial found to check the networks "
                                f"(--skip-net-check to go on)")
            elif (err := check_networks(p, runs, reg)):
                problems.append(f"{p['study']}: {err}")
        _, res, js = RB.build_jobs(p["argv"], quiet=True)
        c = cost_per_run(p, runs, a)
        p["jobs"] = js
        p["cost"] = c
        total_ts += (c or 0.0) * len(js)
        jobs += [(p, out, cmd) for out, cmd in js]
        prm = " ".join(f"{k}={v:.4g}" if isinstance(v, float) else f"{k}={v}" for k, v in p["params"].items())
        trial = f"{p['trial']:5d}" if p["trial"] is not None else "    -"
        value = f"{p['value']:10.4g}" if p["value"] is not None else "         -"
        hrun = f"{c / a.threads / 3600:6.2f}" if c is not None else "     -"
        print(f"{p['study']:34s} {trial} {value} {len(js):5d} {hrun}  {prm}")
    if problems:
        sys.exit("network check failed:\n  " + "\n  ".join(problems))

    P, T = a.parallel, a.threads
    longest = max((p["cost"] or 0) / T for p in plans if p["jobs"]) if any(p["jobs"] for p in plans) else 0
    print(f"\n{len(jobs)} runs to do, {P} in parallel x {T} threads = {P * T} hardware threads. "
          f"Estimate (best-trial wall time x budget ratio, same P x T as the Optuna runs): "
          f"{total_ts / (P * T) / 3600:.1f} h of full machine, longest single run {longest / 3600:.1f} h "
          f"(M3 not included: no Optuna trial to time it; minutes per run).")
    if a.dry_run:
        for p in plans:
            print(f"\n# {p['study']}\npython3 python/run_batch.py " + " ".join(p["argv"]))
            if a.show_commands:
                for out, cmd in p["jobs"]:
                    print("   ", " ".join(cmd))
        return

    res = FT_ROOT / a.results
    res.mkdir(parents=True, exist_ok=True)
    pidf = res / "final_runs.pid"
    if pidf.exists():
        try:
            old = int(pidf.read_text())
            if b"final_runs" in Path(f"/proc/{old}/cmdline").read_bytes() and old != os.getpid():
                sys.exit(f"another final_runs driver (pid {old}) is running on {res}; stop it first")
        except (OSError, ValueError):
            pass
    pidf.write_text(str(os.getpid()))
    for f in ("STOP", "STOP_NOW"):
        (res / f).unlink(missing_ok=True)
    man = res / "final_runs_manifest.json"
    old_man = json.loads(man.read_text()) if man.exists() else {}
    old_man.setdefault("launches", []).append({
        "time": time.strftime("%Y-%m-%d %H:%M:%S"), "optuna_root": str(oroot), "budget": a.budget,
        "hold_eps": a.hold_eps, "reps": a.reps, "parallel": P, "threads": T,
        "studies": {p["study"]: {"trial": p["trial"], "value": p["value"], "params": p["params"],
                                 "run_batch": p["argv"]} for p in plans}})
    man.write_text(json.dumps(old_man, indent=1))

    ctl = Control(res)
    for sig in (signal.SIGINT, signal.SIGTERM, signal.SIGHUP):
        if sig == signal.SIGHUP and signal.getsignal(sig) == signal.SIG_IGN:
            continue                     # started with nohup: a logout must NOT stop the campaign
        signal.signal(sig, lambda s, _f: ctl.request_stop_now(signal.Signals(s).name))
    threading.Thread(target=ctl.watch, daemon=True).start()

    timing_csv = res / "batch_timing.csv"
    lock = threading.Lock()
    counts = {"ok": 0, "failed": 0, "skipped": 0}

    def run(job):
        p, out, cmd = job
        if ctl.stop_now.is_set() or ctl.soft_stop():
            counts["skipped"] += 1
            return
        t0 = time.time()
        rc = run_one(ctl, cmd, out)
        wall = time.time() - t0
        if ctl.stop_now.is_set():
            return
        print(f"[{'ok' if rc == 0 else f'FAILED rc={rc}'}] {out}  ({wall:.0f}s)", flush=True)
        with lock:
            counts["ok" if rc == 0 else "failed"] += 1
            new = not timing_csv.exists()
            with open(timing_csv, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["run_dir", "method", "rc", "wall_s", "parallel", "threads", "finished"])
                w.writerow([out.relative_to(res).as_posix(), p["method"], rc, round(wall, 2), P, T,
                            time.strftime("%Y-%m-%d %H:%M:%S")])

    # longest first (LPT); M3 needs the M1 runs it quantizes, so it goes in a second phase
    def key(j):
        p = j[0]
        return (-(p["cost"] or 0), TASK_ORDER.get(p["task"], 9), p["study"], str(j[1]))
    phase1 = sorted([j for j in jobs if j[0]["method"] != "m3"], key=key)
    phase2 = sorted([j for j in jobs if j[0]["method"] == "m3"], key=key)
    print(f"Stop now: kill {os.getpid()}  |  no new runs: touch {res / 'STOP'}", flush=True)
    try:
        for name, ph in (("phase 1 (M1, M2, M4)", phase1), ("phase 2 (M3)", phase2)):
            if not ph or ctl.stop_now.is_set() or ctl.soft_stop():
                continue
            print(f"--- {name}: {len(ph)} runs", flush=True)
            with ThreadPoolExecutor(max_workers=P) as ex:
                list(ex.map(run, ph))
    finally:
        stopped = ctl.stop_now.is_set() or ctl.soft_stop()
        ctl.stop_now.set()
        ctl.kill_all()
        pidf.unlink(missing_ok=True)
    print(f"{'stopped; run the same command to resume' if stopped else 'done'}: "
          f"{counts['ok']} ok, {counts['failed']} failed", flush=True)


if __name__ == "__main__":
    main()
