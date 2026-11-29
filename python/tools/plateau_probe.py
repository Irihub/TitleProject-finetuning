#!/usr/bin/env python3
"""How flat is the fitness landscape around M0? For each log-space step size sigma,
perturb all magnitudes (x = log w0 + sigma*z) and count how many perturbed networks
give episodes that are BIT-IDENTICAL to M0 on the same seeds, plus the mean
reward change. Evaluation only.

  python3 python/tools/plateau_probe.py --task car --threads 16
"""
import argparse, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ftlib import seeds
from ftlib.evaluator import EvalServer

ap = argparse.ArgumentParser()
ap.add_argument("--task", required=True)
ap.add_argument("--n-pert", type=int, default=32)
ap.add_argument("--eps", type=int, default=10)
ap.add_argument("--sigmas", default="0.001,0.003,0.01,0.03,0.1,0.35")
ap.add_argument("--threads", type=int, default=None)
a = ap.parse_args()
rng = np.random.default_rng(0)
with EvalServer.from_registry(a.task, threads=a.threads) as srv:
    n, w0 = srv.n_conn, srv.shared_weight
    base = seeds.PILOT_BASE + 50_000_000
    print(f"task={a.task} n_conn={n} w0={w0}  ({a.n_pert} perturbations x {a.eps} episodes per sigma)")
    print("sigma    identical_eps  identical_nets  mean_delta   sd_M0_eps")
    for s in [float(v) for v in a.sigmas.split(",")]:
        X = np.log(w0) + s * rng.standard_normal((a.n_pert, n))
        mags = np.vstack([np.full(n, w0), np.exp(X)])
        R = srv.per_synapse(mags, a.eps, base)[1]
        same = R[1:] == R[0]
        print(f"{s:<8g} {same.mean():12.2f}  {same.all(1).mean():13.2f}  {(R[1:].mean(1)-R[0].mean()).mean():+10.2f}  {R[0].std(ddof=1):9.2f}")
    print(f"throughput {srv.episodes_per_second():.1f} episodes/s on {srv.threads} threads")
