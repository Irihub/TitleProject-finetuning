#!/usr/bin/env python3
"""Launch many M1 / M2 / M3 / M4 runs: every (task, engine-or-grid, rep), with P runs in parallel.

--method m1 (default): each run is one `m1_tune.py` process with its own evaluation server using
--threads T OpenMP threads, so the batch occupies about P x T hardware threads.
A run whose summary.json already exists is skipped, so re-running the same
command resumes an interrupted batch.

Example: 3 tasks x 2 engines x 5 reps = 30 runs, 4 at a time, 16 threads each (64 threads):
  python3 python/run_batch.py --tasks car,disc_mc,acrobot --engines cmaes,slres \
      --reps 0-4 --parallel 4 --threads 16 \
      --sigma0 car=0.35,disc_mc=0.1,acrobot=0.35 -- --budget 200000 --gens 10000 --eps 10

--method m3: quantize the M1 results. Rep r of M3 quantizes rep r of M1 (paired), with
calibration seeds of block r. The source is --m3-source (default: the best-validation
checkpoint, results/m1/{task}/{engine}_rep{rep}/weights_bestval.json):
  python3 python/run_batch.py --method m3 --tasks car,disc_mc --engines cmaes --reps 0-4       --parallel 4 --threads 8 -- --bits 3 --calib-eps 20 --hold-eps 500

--method m2: hardware-precision search; --engines cmawm,cat,oneplus; --sigma0 is in LEVELS (cmawm; cat takes -- --p-change):
  python3 python/run_batch.py --method m2 --tasks car,disc_mc --engines cmawm,oneplus --reps 0-4       --parallel 4 --threads 16 --sigma0 car=1.0,disc_mc=0.3 -- --budget 200000 --gens 100000

--method m4: the multi-weight grid, per (task, grid, rep); --engines is ignored:
  python3 python/run_batch.py --method m4 --tasks car,disc_mc,acrobot --m4-grids wann,hw --m4-k 3       --reps 0-4 --parallel 4 --threads 8 -- --budget 200000 --confirm-eps 100 --hold-eps 500
  (M4 has the same episode budget as M1/M2: screening + confirmation; the screening episodes per candidate follow from it)
  M4-CatCMA (m4_catcma.py, learned grouping), hardware stage only: grid catcma_hw (full level grid).
  k comes from the Optuna study m4:catcma_hw of each task and target (--catcma-k, per task); --sigma0
  in levels (grid catcma, stage A, still works but is not part of the proposal):
  python3 python/run_batch.py --method m4 --tasks car,disc_mc --m4-grids catcma_hw --target odin \
      --catcma-k car=5,disc_mc=4 --net-seeds all --reps 0-9 --parallel 8 --threads 8 -- --budget 200000 --gens 10000

--target odin|spinnaker2 sets the hardware grid for m2/m3/m4 (odin: 3 bits, L0 = 4;
spinnaker2: 4 bits, L0 = 8, M4-HW on the coarse grid of even levels). Output folders carry the bits
(e.g. cmawm_4b_rep0, hw4bs2_k3_... where s2 = every 2nd level):
  python3 python/run_batch.py --method m2 --target spinnaker2 --tasks car --engines cmawm --reps 0-4 ...

--net-seeds: run every configuration on several networks, the WANN seeds of the rank chosen by
tools/select_networks.py (configs/networks.json "rank"/"seeds"). "all" = every seed listed there.
Runs = tasks x engines x net-seeds x reps; output results/<method>/<task>/net<SS>/<run>/:
  python3 python/run_batch.py --tasks car --engines cmaes --net-seeds all --reps 0-9 --parallel 8 --threads 8 ...
Without --net-seeds the single network of the registry ("net") is used, as before.

Everything after `--` is passed unchanged to every run.
Logs: results/<method>/<task>/<run>/log.txt
"""
from __future__ import annotations

import argparse
import itertools
import csv
import subprocess
import sys
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ftlib.evaluator import load_network_registry  # noqa: E402
from ftlib.runs import run_complete  # noqa: E402

HERE = Path(__file__).resolve().parent
FT_ROOT = HERE.parent

# Hardware weight grids (HARDWARE_PORTING.md). Magnitude levels 0..2^bits-1; the sign stays the
# connection's own (fixed by the topology), so it costs no level.
#   odin:       3-bit magnitude 0..7, sign per source (twins); L0 = 4 -> headroom 7/4 = 1.75 x w0.
#   spinnaker2: py-spinnaker2 `izhikevich` synapse word = 4-bit magnitude 0..15 + 1 sign bit
#               (SynapseWordSpec weight=4, synapse_type=1); L0 = 8 -> headroom 15/8 = 1.875 x w0.
# m4_step: M4-HW keeps every m4_step-th level; SpiNNaker 2 uses the coarse grid of even levels {2..14}
# (7^3 tuples, as for ODIN) instead of 15^3 (user decision 2026-12-03; override with --m4-level-step 1).
TARGETS = {"odin": {"bits": 3, "l0": 4, "m4_step": 1}, "spinnaker2": {"bits": 4, "l0": 8, "m4_step": 2}}


def parse_reps(s: str) -> list[int]:
    out = []
    for part in s.split(","):
        if "-" in part:
            a, b = part.split("-")
            out += list(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def parse_map(s: str | None) -> dict:
    if not s:
        return {}
    if "=" not in s:
        return {"*": s}
    return dict(kv.split("=") for kv in s.split(","))


def build_jobs(argv: list[str], quiet: bool = False):
    """Parse a run_batch command line (without the program name) and return (args, results root,
    [(out_dir, cmd)]) for the runs not yet complete. Used by main() and tools/final_runs.py."""
    extra = []
    if "--" in argv:
        i = argv.index("--")
        argv, extra = argv[:i], argv[i + 1:]
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--method", default="m1", choices=["m1", "m2", "m3", "m4"])
    ap.add_argument("--m4-grids", default="wann,hw",
                    help="m4 only: wann, hw (m4_grid.py), catcma, catcma_hw (m4_catcma.py); used instead of --engines")
    ap.add_argument("--m4-k", type=int, default=3, help="m4 only: number of groups (proposal: 3)")
    ap.add_argument("--catcma-k", default=None,
                    help="catcma grids only: number of groups, one value or per task (car=5,disc_mc=4), from the "
                         "Optuna study m4:catcma_hw; default --m4-k")
    ap.add_argument("--m4-grouping", default="source", choices=["source", "edge"])
    ap.add_argument("--target", default=None, choices=sorted(TARGETS),
                    help="hardware preset for m2/m3/m4: sets the magnitude bits and L0 (overrides --m4-bits/--m3-bits/--l0)")
    ap.add_argument("--l0", type=int, default=4, help="m2 and m4 hw grid: level equal to the trained shared weight")
    ap.add_argument("--m4-bits", type=int, default=3, help="m2 and m4 hw grid: magnitude bits")
    ap.add_argument("--m4-level-step", type=int, default=None,
                    help="m4 hw grid: keep every s-th level (default: the --target preset, else 1)")
    ap.add_argument("--m3-source", default="{results}/m1/{task}/{netdir}{engine}_rep{rep}/weights_bestval.json",
                    help="m3 only: source weights template (relative to finetuning/)")
    ap.add_argument("--results", default="results",
                    help="results root, relative to finetuning/ (pilots use their own, e.g. results_pilot)")
    ap.add_argument("--m3-bits", type=int, default=3, help="m3 only: magnitude bits")
    ap.add_argument("--tasks", default="car,disc_mc,acrobot")
    ap.add_argument("--engines", default="cmaes,slres")
    ap.add_argument("--reps", default="0-4", help="e.g. 0-4 or 0,2,5")
    ap.add_argument("--net-seeds", default=None,
                    help="networks: 'all' (every seed of the selected rank) or e.g. 0-10; default: the registry's single net")
    ap.add_argument("--parallel", type=int, default=1, help="P: runs at the same time")
    ap.add_argument("--threads", type=int, default=8, help="T: OpenMP threads per run")
    ap.add_argument("--sigma0", default=None, help="one value, or per task: car=0.35,disc_mc=0.1")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    if a.target:
        a.m4_bits = a.m3_bits = TARGETS[a.target]["bits"]
        a.l0 = TARGETS[a.target]["l0"]
    if a.m4_level_step is None:
        a.m4_level_step = TARGETS[a.target]["m4_step"] if a.target else 1

    RES = FT_ROOT / a.results
    sig = parse_map(a.sigma0)
    ck = parse_map(a.catcma_k)
    jobs = []
    variants = (a.m4_grids if a.method == "m4" else a.engines).split(",")
    reg = load_network_registry()

    def net_list(task):
        if not a.net_seeds:
            return [None]
        if a.net_seeds == "all":
            if "seeds" not in reg[task]:
                sys.exit(f"configs/networks.json has no 'seeds' for {task}: run python/tools/select_networks.py --write")
            return [int(s) for s in reg[task]["seeds"]]
        return parse_reps(a.net_seeds)

    combos = [(task, eng, ns, rep) for task in a.tasks.split(",") for eng in variants
              for ns in net_list(task) for rep in parse_reps(a.reps)]
    for task, eng, ns, rep in combos:
        netdir = f"net{ns:02d}/" if ns is not None else ""
        def td(m, task=task, netdir=netdir):
            return RES / m / task / netdir
        if a.method == "m4" and eng.startswith("catcma"):
            # M4-CatCMA (m4_catcma.py): learned grouping + values; full level grid on every target
            hwc = eng == "catcma_hw"
            kc = int(ck.get(task, ck.get("*", a.m4_k)))
            out = td("m4") / f"{f'catcmahw{a.m4_bits}b' if hwc else 'catcma'}_k{kc}_{a.m4_grouping}_rep{rep}"
            cmd = [sys.executable, str(HERE / "m4_catcma.py"), "--task", task, "--grid", "hw" if hwc else "wann",
                   "--k", str(kc), "--grouping", a.m4_grouping, "--bits", str(a.m4_bits), "--l0", str(a.l0),
                   "--rep", str(rep), "--threads", str(a.threads), "--out", str(out)]
            s = sig.get(task, sig.get("*"))
            if s:
                cmd += ["--sigma0", s]
        elif a.method == "m4":
            step = a.m4_level_step if eng == "hw" else 1
            gname = {"hw": f"hw{a.m4_bits}b" + (f"s{step}" if step > 1 else "")}.get(eng, eng)
            out = td("m4") / f"{gname}_k{a.m4_k}_{a.m4_grouping}_rep{rep}"
            cmd = [sys.executable, str(HERE / "m4_grid.py"), "--task", task, "--grid", eng, "--k", str(a.m4_k),
                   "--grouping", a.m4_grouping, "--bits", str(a.m4_bits), "--l0", str(a.l0), "--rep", str(rep),
                   "--level-step", str(step), "--threads", str(a.threads), "--out", str(out)]
        elif a.method in ("m1", "m2"):
            if a.method == "m1":
                out = td("m1") / f"{eng}_rep{rep}"
            else:
                out = td("m2") / f"{eng}_{a.m4_bits}b_rep{rep}"
            cmd = [sys.executable, str(HERE / f"{a.method}_tune.py"), "--task", task, "--engine", eng,
                   "--rep", str(rep), "--threads", str(a.threads), "--out", str(out)]
            if a.method == "m2":
                cmd += ["--bits", str(a.m4_bits), "--l0", str(a.l0)]
            s = sig.get(task, sig.get("*"))
            if s:
                cmd += ["--sigma0", s]
        else:
            src = FT_ROOT / a.m3_source.format(task=task, engine=eng, rep=rep, results=a.results, netdir=netdir)
            out = td("m3") / f"{src.parent.name}-{src.stem.replace('weights_', '')}_{a.m3_bits}b_rep{rep}"
            cmd = [sys.executable, str(HERE / "m3_quantize.py"), "--task", task, "--source", str(src),
                   "--rep", str(rep), "--bits", str(a.m3_bits), "--threads", str(a.threads), "--out", str(out)]
        if ns is not None:
            cmd += ["--net-seed", str(ns)]
        if run_complete(out):                     # a run damaged by a power cut is re-done
            if not quiet:
                print(f"skip (done): {out}")
            continue
        jobs.append((out, cmd + extra))
    return a, RES, jobs


def main():
    a, RES, jobs = build_jobs(sys.argv[1:])
    print(f"{len(jobs)} runs, {a.parallel} in parallel x {a.threads} threads "
          f"= ~{a.parallel * a.threads} hardware threads")
    if a.dry_run:
        for _, c in jobs:
            print(" ".join(c))
        return

    # One row per finished run: wall time as seen by the batch (with P runs sharing the machine).
    timing_csv = RES / "batch_timing.csv"
    lock = threading.Lock()

    def run(job):
        out, cmd = job
        out.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        with open(out / "log.txt", "w") as log:
            rc = subprocess.call(cmd, stdout=log, stderr=subprocess.STDOUT, cwd=FT_ROOT)
        wall = time.time() - t0
        print(f"[{'ok' if rc == 0 else f'FAILED rc={rc}'}] {out}  ({wall:.0f}s)", flush=True)
        with lock:
            new = not timing_csv.exists()
            with open(timing_csv, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["run_dir", "method", "rc", "wall_s", "parallel", "threads", "finished"])
                w.writerow([out.relative_to(RES).as_posix(), a.method, rc, round(wall, 2), a.parallel,
                            a.threads, time.strftime("%Y-%m-%d %H:%M:%S")])
        return rc

    with ThreadPoolExecutor(max_workers=a.parallel) as ex:
        rcs = list(ex.map(run, jobs))
    print(f"done: {sum(r == 0 for r in rcs)}/{len(rcs)} ok")


if __name__ == "__main__":
    main()
