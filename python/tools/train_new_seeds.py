#!/usr/bin/env python3
"""Train extra WANN seeds of the selected configuration (rank) of each task, exactly as Torres's phase 3 did.

Why: the comparison needs 30 networks per task and phase 3 left 11 per rank (seeds 0-10), so seeds
11-29 of the SAME rank are trained (teacher's recommendation, 2026-12-18). The rank is not re-chosen.

How Torres's phase 3 trained a network (og-wann-cpp/screening_full.py, run_phase3):
    OMP_NUM_THREADS=T ./build/wann_<task> -d p/<task>_snn.json \\
        -p screening_full/<run_key>/p3_configs/rank<RR>_seed<SS>.json \\
        -o full_p3_<run_key>/rank<RR>_seed<SS>  -s <RR*10000 + SS*100>
All seeds of one rank share one identical config (checked here); only -s changes. This script does the
same for the new seed indices:
  * config  = the rank's existing config, unchanged, written as rank<RR>_seed<SS>.json
              (the fine-tuning code finds a network's config by that name). If configs/networks.json
              has "weight_vals" for the task (acrobot *_discrete: the networks were evolved with
              {0.5,...,3.0}, not the current compiled {0.5,1,2,3,5,8}), "alg_weight_vals" is added,
              so the new seeds evolve with the same shared-weight list as the old ones.
  * output  = og-wann-cpp/log/full_p3_<run_key>/rank<RR>_seed<SS>_*  (same layout as the old seeds)
  * seed    = RR*10000 + SS*100 (no collision with any existing phase-3 run)
Budget = the base config's (car: maxGen 512 x popSize 480 with early_stop_patience 100 from the config;
Mountain Car / Acrobot: 1024 x 192), as for the original networks.

It only ADDS files in og-wann-cpp: it never overwrites an existing network or a differing config.
A run of this script leaves <prefix>_train_started.json / _train_done.json next to the outputs;
a seed with outputs but without them (e.g. Torres's seeds 0-10) is never touched.

REPRODUCIBILITY CHECK (run this first; minutes): --repro-test re-trains seed 0 of each task's rank for
--repro-gens generations (default 3) into og-wann-cpp/log/reprotest_<run_key>/ and compares its
_stats.out rows with Torres's original rows. They must be identical; otherwise the current og-wann-cpp
build does not train like the one that produced the networks (ask Cristobal for the commit/settings).

Usage (from finetuning/, on mullo; og-wann-cpp built, binaries in og-wann-cpp/build/):
  python3 python/tools/train_new_seeds.py --repro-test --omp 16                 # 1. check (3 short runs)
  python3 python/tools/train_new_seeds.py --dry-run                             # 2. plan, estimate, commands
  nohup python3 python/tools/train_new_seeds.py --parallel 19 --omp 16 > train_new_seeds.log 2>&1 &
  python3 python/tools/select_networks.py --keep-rank --write                   # 3. register seeds 0-29
STOP: Ctrl+C or kill <pid> (all runs are killed). RESUME: the same command (finished seeds are skipped,
interrupted ones restart from scratch).
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ftlib.evaluator import WANN_ROOT, load_network_registry  # noqa: E402

# Episodes/s per OpenMP thread (fine-tuning pilot on the user PC, optuna_tune.RATE): for the estimate only.
RATE = {"car": 10.5, "disc_mc": 260.0, "acrobot": 125.0}
CAR_EARLY_STOP_FRACTION = 292 / 512          # median generations of the 11 original car seeds / maxGen


def parse_seeds(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        else:
            out.append(int(part))
    return out


def rank_config(task: str, entry: dict) -> dict:
    """The selected rank's phase-3 config (identical for all its seeds; refuses otherwise)."""
    rk, r = entry["run_key"], int(entry["rank"])
    d = WANN_ROOT / "screening_full" / rk / "p3_configs"
    old = [d / f"rank{r:02d}_seed{s:02d}.json" for s in entry["seeds"]]
    cfgs = {p.name: json.loads(p.read_text()) for p in old}
    first = next(iter(cfgs.values()))
    if any(c != first for c in cfgs.values()):
        sys.exit(f"{task}: the configs of rank {r} differ between seeds ({d}); not safe to copy one")
    cfg = dict(first)
    if entry.get("weight_vals"):
        cfg["alg_weight_vals"] = [float(x) for x in entry["weight_vals"]]
    return cfg


def git_commit() -> str | None:
    try:
        return subprocess.run(["git", "-C", str(WANN_ROOT), "rev-parse", "HEAD"], capture_output=True,
                              text=True, timeout=10).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def plan(task: str, entry: dict, seed_idx: list[int], a) -> list[dict]:
    rk, r = entry["run_key"], int(entry["rank"])
    cfg = rank_config(task, entry)
    exe = Path(a.exe_dir) / f"wann_{task}" if a.exe_dir else WANN_ROOT / "build" / f"wann_{task}"
    base = entry["base"]
    jobs = []
    for s in seed_idx:
        if a.repro_test:
            prefix = f"reprotest_{rk}/rank{r:02d}_seed{s:02d}"
            cfg_rel = f"log/reprotest_{rk}/rank{r:02d}_seed{s:02d}_config.json"
            c = {**cfg, "maxGen": a.repro_gens}
        else:
            prefix = f"full_p3_{rk}/rank{r:02d}_seed{s:02d}"
            cfg_rel = f"screening_full/{rk}/p3_configs/rank{r:02d}_seed{s:02d}.json"
            c = cfg
        run_seed = r * 10000 + s * 100
        cmd = [str(exe), "-d", base, "-p", cfg_rel, "-o", prefix, "-s", str(run_seed)]
        jobs.append({"task": task, "run_key": rk, "rank": r, "seed_idx": s, "run_seed": run_seed,
                     "prefix": prefix, "cfg_rel": cfg_rel, "cfg": c, "cmd": cmd, "exe": exe})
    return jobs


def state(job) -> str:
    """done / partial (ours, interrupted) / foreign (outputs not made by this script) / new."""
    log = WANN_ROOT / "log"
    if (log / f"{job['prefix']}_train_done.json").exists():
        return "done"
    if (log / f"{job['prefix']}_train_started.json").exists():
        return "partial"
    if (log / f"{job['prefix']}_stats.out").exists() or (log / f"{job['prefix']}_best.out").exists():
        return "foreign"
    return "new"


def write_config(job) -> None:
    p = WANN_ROOT / job["cfg_rel"]
    if p.exists():
        if json.loads(p.read_text()) != job["cfg"]:
            raise SystemExit(f"{p} exists with another content; refusing to overwrite it")
        return
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(job["cfg"], indent=2))


def estimate(jobs, a) -> None:
    th = 0.0
    for t in sorted({j["task"] for j in jobs}):
        e = load_network_registry()[t]
        b = json.loads((WANN_ROOT / e["base"]).read_text())
        gens = a.repro_gens if a.repro_test else b["maxGen"]
        eps = gens * b["popSize"] * b["alg_nVals"] * b["alg_nReps"]
        typ = eps * (CAR_EARLY_STOP_FRACTION if t == "car" and not a.repro_test else 1.0)
        n = sum(1 for j in jobs if j["task"] == t)
        th_t = n * typ / RATE[t] / 3600
        th += th_t
        print(f"  {t:8s} {n:3d} runs x {eps / 1e6:5.2f} M episodes max"
              + (f" (~{typ / 1e6:.2f} M typical, early stop)" if typ != eps else "")
              + f"  ~{th_t:8.1f} thread-hours")
    P, T = a.parallel, a.omp
    print(f"  total ~{th:.1f} thread-hours; with {P} x {T} = {P * T} threads: ~{th / (P * T):.1f} h "
          f"(rough: per-thread rates of the fine-tuning pilot on the user PC; training parallelises over "
          f"individuals, popSize 192-480, so --omp above that is wasted)")


def compare_repro(job) -> bool:
    new = WANN_ROOT / "log" / f"{job['prefix']}_stats.out"
    old = WANN_ROOT / "log" / f"full_p3_{job['run_key']}/rank{job['rank']:02d}_seed{job['seed_idx']:02d}_stats.out"
    if not new.exists() or not old.exists():
        print(f"  {job['task']}: cannot compare ({new if not new.exists() else old} missing)")
        return False
    rn = [l.strip() for l in new.read_text().splitlines() if l.strip()]
    ro = [l.strip() for l in old.read_text().splitlines() if l.strip()][:len(rn)]
    same = rn == ro and len(rn) > 0
    print(f"  {job['task']}: {len(rn)} generations compared with {old.relative_to(WANN_ROOT)}: "
          + ("IDENTICAL" if same else "DIFFERENT"))
    if not same:
        for i, (x, y) in enumerate(zip(rn, ro)):
            if x != y:
                print(f"    first difference at row {i + 1}:\n      new: {x}\n      old: {y}")
                break
    return same


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", default="car,disc_mc,acrobot")
    ap.add_argument("--seeds", default="11-29", help="new seed indices of the selected rank (default 11-29)")
    ap.add_argument("--parallel", type=int, default=19, help="training runs at the same time")
    ap.add_argument("--omp", type=int, default=16, help="OpenMP threads per run")
    ap.add_argument("--exe-dir", default=None, help="folder of wann_<task> (default og-wann-cpp/build)")
    ap.add_argument("--repro-test", action="store_true",
                    help="re-train seed 0 for --repro-gens generations and compare with the original stats")
    ap.add_argument("--repro-gens", type=int, default=3)
    ap.add_argument("--dry-run", action="store_true", help="print the plan, the estimate and the commands; write nothing")
    a = ap.parse_args()

    reg = load_network_registry()
    jobs = []
    for t in a.tasks.split(","):
        e = reg[t]
        if "rank" not in e or "seeds" not in e:
            sys.exit(f"configs/networks.json has no rank/seeds for {t}")
        idx = [0] if a.repro_test else parse_seeds(a.seeds)
        if not a.repro_test and set(idx) & set(int(s) for s in e["seeds"]):
            sys.exit(f"{t}: seeds {sorted(set(idx) & set(e['seeds']))} are already registered networks")
        jobs += plan(t, e, idx, a)

    for j in jobs:
        if not j["exe"].exists() and not a.dry_run:
            sys.exit(f"{j['exe']} not found: build og-wann-cpp first")
    st = {id(j): ("new" if a.repro_test else state(j)) for j in jobs}
    foreign = [j for j in jobs if st[id(j)] == "foreign"]
    if foreign:
        sys.exit("outputs not made by this script already exist (refusing to overwrite): "
                 + ", ".join(j["prefix"] for j in foreign))
    todo = [j for j in jobs if st[id(j)] != "done"]
    print(f"og-wann-cpp {WANN_ROOT} (commit {git_commit()})")
    print(f"{'task':8s} {'rank':>4s} {'seed':>4s} {'-s':>6s}  state    prefix")
    for j in jobs:
        print(f"{j['task']:8s} {j['rank']:4d} {j['seed_idx']:4d} {j['run_seed']:6d}  {st[id(j)]:8s} {j['prefix']}")
    for t in sorted({j["task"] for j in jobs}):
        extra = [k for k in next(j for j in jobs if j["task"] == t)["cfg"] if k in ("alg_weight_vals", "maxGen")]
        print(f"  {t}: config = rank's phase-3 config" + (f" + {', '.join(extra)}" if extra else " (unchanged)"))
    print(f"\n{len(todo)} runs to do:")
    estimate(todo, a)
    if a.dry_run:
        print("\ncommands (cwd og-wann-cpp, OMP_NUM_THREADS=%d):" % a.omp)
        for j in todo:
            print("  " + " ".join(j["cmd"]))
        return

    procs, lock, stop = {}, threading.Lock(), threading.Event()

    def kill_all(*_):
        stop.set()
        with lock:
            for p in procs.values():
                try:
                    os.killpg(p.pid, signal.SIGKILL)
                except (OSError, AttributeError):
                    p.kill()
    for sig in (signal.SIGINT, signal.SIGTERM):
        signal.signal(sig, kill_all)

    def run(j):
        if stop.is_set():
            return
        log = WANN_ROOT / "log"
        (log / j["prefix"]).parent.mkdir(parents=True, exist_ok=True)
        write_config(j)
        meta = {"task": j["task"], "run_key": j["run_key"], "rank": j["rank"], "seed_idx": j["seed_idx"],
                "run_seed": j["run_seed"], "cmd": j["cmd"], "omp": a.omp, "og_wann_cpp_commit": git_commit(),
                "config": j["cfg_rel"], "started": time.strftime("%Y-%m-%d %H:%M:%S")}
        (log / f"{j['prefix']}_train_started.json").write_text(json.dumps(meta, indent=1))
        env = {**os.environ, "OMP_NUM_THREADS": str(a.omp)}
        t0 = time.time()
        with open(log / f"{j['prefix']}_train_stdout.txt", "w") as out:
            p = subprocess.Popen(j["cmd"], cwd=WANN_ROOT, env=env, stdout=out, stderr=subprocess.STDOUT,
                                 start_new_session=True)
            with lock:
                procs[id(j)] = p
            rc = p.wait()
            with lock:
                procs.pop(id(j), None)
        wall = time.time() - t0
        if stop.is_set():
            return
        if rc == 0:
            (log / f"{j['prefix']}_train_done.json").write_text(
                json.dumps({**meta, "wall_s": round(wall, 1), "finished": time.strftime("%Y-%m-%d %H:%M:%S")}, indent=1))
        print(f"[{'ok' if rc == 0 else f'FAILED rc={rc}'}] {j['prefix']}  ({wall / 60:.1f} min)", flush=True)

    # longest first (car), so the short tasks fill the machine at the end
    order = {"car": 0, "acrobot": 1, "disc_mc": 2}
    todo.sort(key=lambda j: (order.get(j["task"], 9), j["seed_idx"]))
    print(f"\nrunning {len(todo)} runs, {a.parallel} at a time x {a.omp} threads  (stop: kill {os.getpid()})", flush=True)
    with ThreadPoolExecutor(max_workers=a.parallel) as ex:
        list(ex.map(run, todo))
    if stop.is_set():
        print("stopped; run the same command to resume")
        return
    if a.repro_test:
        print("\nreproducibility check (new run vs Torres's original, row by row):")
        ok = all([compare_repro(j) for j in todo])
        print("ALL IDENTICAL: the current build trains like the original runs." if ok else
              "NOT identical: do not train new seeds before finding out why (og-wann-cpp commit / settings).")


if __name__ == "__main__":
    main()
