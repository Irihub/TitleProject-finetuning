#!/usr/bin/env python3
"""Choose, per task, the network configuration (rank) with the best performance ACROSS ITS SEEDS.

Torres's phase 3 trained every rank (hyper-parameter configuration) with ~11 WANN seeds, which
gives one network per (rank, seed). Fine-tuning is run on ALL the seeds of one rank, the rank
whose seeds perform best on average. A rank is never chosen by its best single network.

Each network is evaluated with its own training-best shared weight (the .wi file, i.e. M0) on the
same --eps fresh episodes (SELECT seed range, ftlib/seeds.py, disjoint from tuning, validation,
Optuna and hold-out). The rank score is the mean over its seeds of the per-seed mean return.

Evaluation only: it trains nothing. Cost: (#ranks x #seeds) x --eps episodes per task
(car: 33 x 200 = 6,600 episodes, ~1 min on 16 threads).

  python3 python/tools/select_networks.py                       # print the table, write configs/selection/
  python3 python/tools/select_networks.py --write               # ... and store rank + seeds in configs/networks.json
  python3 python/tools/select_networks.py --tasks disc_mc --run-key <new_run_key> --write   # a new network family
  python3 python/tools/select_networks.py --tasks acrobot --run-key acrobot_small_rate_argmax_discrete \
          --weight-vals 0.5,1,1.5,2,2.5,3 --write        # a family evolved with another shared-weight list

Outputs: configs/selection/<task>.csv (one row per network) and <task>.json (rank summary).
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ftlib import seeds                                                             # noqa: E402
from ftlib.evaluator import FT_ROOT, EvalServer, list_phase3_networks, network_paths  # noqa: E402

REG_PATH = FT_ROOT / "configs" / "networks.json"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--tasks", default="car,disc_mc,acrobot")
    ap.add_argument("--run-key", default=None, help="override the registry's run_key (one task only)")
    ap.add_argument("--weight-vals", default=None,
                    help="the shared-weight list the family was evolved with, if it is not the task's compiled "
                         "WEIGHT_VALS (acrobot *_discrete: 0.5,1,1.5,2,2.5,3). With --run-key and without this "
                         "option the compiled list is used.")
    ap.add_argument("--eps", type=int, default=200, help="episodes per network")
    ap.add_argument("--reward", default="original", choices=["original", "shaped"])
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--write", action="store_true", help="store run_key, rank and seeds in configs/networks.json")
    a = ap.parse_args()
    tasks = a.tasks.split(",")
    if a.run_key and len(tasks) != 1:
        ap.error("--run-key needs exactly one task")
    raw = json.loads(REG_PATH.read_text())
    col = 1 if a.reward == "original" else 0
    sel_dir = FT_ROOT / "configs" / "selection"
    sel_dir.mkdir(parents=True, exist_ok=True)

    for task in tasks:
        entry = dict(raw[task])
        if a.run_key:
            entry["run_key"] = a.run_key
            entry.pop("weight_vals", None)                 # a weight list belongs to its family
        if a.weight_vals:
            entry["weight_vals"] = [float(x) for x in a.weight_vals.split(",")]
        wv = entry.get("weight_vals")
        rk = entry["run_key"]
        nets = list_phase3_networks(rk, entry)
        if not nets:
            sys.exit(f"{task}: no phase-3 networks found for run_key {rk}")
        print(f"\n== {task} ({rk}): {len(nets)} networks, {a.eps} episodes each, {a.reward} reward"
              + (f", weight list {wv}" if wv else ""), flush=True)
        rows = []
        for r, s in nets:
            p = network_paths(rk, r, s, entry)
            t0 = time.perf_counter()
            with EvalServer(task, p["net"], entry["base"], p["override"], p["wi"], a.threads, weight_vals=wv) as srv:
                R = srv.shared([srv.shared_weight], a.eps, seeds.select_seed())[col][0]
                eps_s = srv.episodes_per_second()
                rows.append({"task": task, "run_key": rk, "rank": r, "seed": s, "wi": p["wi"],
                             "shared_weight": srv.shared_weight, "n_conn": srv.n_conn,
                             "mean": float(R.mean()), "sd": float(R.std(ddof=1)), "eps": a.eps,
                             "episodes_per_s": eps_s, "threads": srv.threads,
                             "wall_s": time.perf_counter() - t0})
            print(f"  rank{r:02d} seed{s:02d}  w={rows[-1]['shared_weight']:<4g} n_conn={rows[-1]['n_conn']:4d}  "
                  f"mean={rows[-1]['mean']:9.2f}  sd={rows[-1]['sd']:8.2f}  ({eps_s:.0f} ep/s)", flush=True)

        with open(sel_dir / f"{task}.csv", "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        ranks = {}
        for r in sorted({x["rank"] for x in rows}):
            v = np.array([x["mean"] for x in rows if x["rank"] == r])
            ranks[r] = {"n_seeds": int(v.size), "mean_over_seeds": float(v.mean()),
                        "se_over_seeds": float(v.std(ddof=1) / np.sqrt(v.size)) if v.size > 1 else float("nan"),
                        "min": float(v.min()), "max": float(v.max()),
                        "seeds": [x["seed"] for x in rows if x["rank"] == r]}
        best = max(ranks, key=lambda r: ranks[r]["mean_over_seeds"])
        print(f"  {'rank':>6} {'seeds':>5} {'mean over seeds':>16} {'SE':>8} {'min':>9} {'max':>9}")
        for r, d in ranks.items():
            print(f"  {r:6d} {d['n_seeds']:5d} {d['mean_over_seeds']:16.2f} {d['se_over_seeds']:8.2f} "
                  f"{d['min']:9.2f} {d['max']:9.2f}{'   <- selected' if r == best else ''}")
        summary = {"task": task, "run_key": rk, "weight_vals": wv, "selected_rank": best, "eps_per_network": a.eps,
                   "base_seed": seeds.select_seed(), "reward": a.reward, "date": time.strftime("%Y-%m-%d"),
                   "ranks": {str(r): d for r, d in ranks.items()},
                   "episodes_per_s_per_thread": float(np.mean([x["episodes_per_s"] / x["threads"]
                                                               for x in rows if x["rank"] == best]))}
        (sel_dir / f"{task}.json").write_text(json.dumps(summary, indent=1))
        if a.write:
            raw[task]["run_key"] = rk
            if wv:
                raw[task]["weight_vals"] = wv
            else:
                raw[task].pop("weight_vals", None)
            raw[task]["rank"] = best
            raw[task]["seeds"] = ranks[best]["seeds"]
            raw[task]["selection"] = f"configs/selection/{task}.json"
            # The single-network fields (used when no --net-seed is given) must belong to the same family.
            # If they point into another run_key, replace them with the best seed of the selected rank.
            if f"full_p3_{rk}/" not in raw[task].get("net", ""):
                top = max((x for x in rows if x["rank"] == best), key=lambda x: x["mean"])
                p = network_paths(rk, best, top["seed"], entry)
                raw[task].update({"net": p["net"], "override": p["override"], "wi": p["wi"]})
                print(f"  single-network fields now point to rank {best} seed {top['seed']} of {rk}")
            REG_PATH.write_text(json.dumps(raw, indent=2) + "\n")
            print(f"  wrote {REG_PATH.name}: {task} rank {best}, seeds {ranks[best]['seeds']}")


if __name__ == "__main__":
    main()
