#!/usr/bin/env python3
"""M1 — per-synapse continuous tuning, full precision (stage A).

Search space: one magnitude per enabled connection, optimised as
x = log(w), starting at x0 = log(w_shared) (the M0 network). The sign of each
connection stays the genome's. Magnitudes are clipped to [w_min, w_max] when
evaluated.

Per generation: lambda offspring plus the current mean ("center") are evaluated
on the SAME K fresh episode seeds (common random numbers). Fitness is the mean
episode reward. Every --val-every generations, the center is evaluated on a
FIXED validation seed set, which is used only to pick a checkpoint (M0 is
evaluated on it once per run: same network, same seeds, same episodes). At the
end, M0, the final center and the best-validation center are evaluated on
held-out seeds that tuning never used.

Example (from finetuning/):
  python3 python/m1_tune.py --task disc_mc --engine cmaes --rep 0 --gens 30 --eps 10 --threads 16

Outputs in results/m1/<task>/<engine>_rep<rep>/:
  trace.csv      one row per generation
  summary.json   settings, timings, held-out comparison
  weights_*.json per-connection magnitudes (src, dst, excitatory, magnitude)
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

# The Python side is single-threaded on purpose. Without this, numpy's BLAS may
# start one thread per hardware thread (576 on mullo) for CMA-ES's
# eigendecomposition. Episodes are parallelised only by the C++ server.
for _v in ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ[_v] = "1"

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ftlib import seeds                                     # noqa: E402
from ftlib.budget import budget_exhausted, episodes_this_gen  # noqa: E402
from ftlib.engines import default_popsize, make_engine                       # noqa: E402
from ftlib.evaluator import FT_ROOT, EvalServer, resolve_network  # noqa: E402
from ftlib.stats import paired_summary                      # noqa: E402


def save_weights(path: Path, srv: EvalServer, mags: np.ndarray, meta: dict):
    conns = [{"src": int(s), "dst": int(t), "excitatory": bool(e), "magnitude": float(m)}
             for (s, t, e), m in zip(srv.conns, mags)]
    path.write_text(json.dumps({**meta, "connections": conns}, indent=1))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=["car", "disc_mc", "acrobot"])
    ap.add_argument("--engine", default="cmaes", choices=["cmaes", "slres", "slres_paired", "rmes", "r1es"],
                    help="slres_paired = SLR-ES with the paired success rule (our noise fix; +~50%% episodes)")
    ap.add_argument("--rep", type=int, default=0, help="repetition: optimiser seed and tuning seed stream")
    ap.add_argument("--gens", type=int, default=50)
    ap.add_argument("--budget", type=int, default=None,
                    help="stop after this many tuning episodes (validation/hold-out not counted)")
    ap.add_argument("--eps", type=int, default=10, help="episodes per candidate per generation (K)")
    ap.add_argument("--popsize", type=int, default=None, help="lambda (default 4+3ln n)")
    ap.add_argument("--sigma0", type=float, default=0.35, help="initial step size in log-weight space")
    ap.add_argument("--popsize-mult", type=float, default=1.0,
                    help="lambda = round(mult x (4+3ln n)) when --popsize is not given (Optuna knob)")
    ap.add_argument("--slres-qstar", type=float, default=0.3, help="slres*: target success rate q* (paper: 0.3)")
    ap.add_argument("--w-min", type=float, default=1e-3)
    ap.add_argument("--w-max", type=float, default=None, help="default: 2 x max shared-weight value")
    ap.add_argument("--reward", default="original", choices=["original", "shaped"])
    ap.add_argument("--val-every", type=int, default=10)
    ap.add_argument("--val-eps", type=int, default=30)
    ap.add_argument("--hold-eps", type=int, default=100)
    ap.add_argument("--threads", type=int, default=None,
                    help="OpenMP threads of this run's evaluation server (default: $FT_THREADS, else 8)")
    ap.add_argument("--random-ties", action="store_true",
                    help="rmes/r1es: break fitness ties at random (default: pypop7 behaviour)")
    ap.add_argument("--pilot", action="store_true", help="use the pilot tuning and hold-out seed ranges")
    ap.add_argument("--seed-set", default=None, choices=["final", "pilot", "optuna"],
                    help="episode-seed ranges (ftlib/seeds.py); default final, or pilot with --pilot")
    ap.add_argument("--net-seed", type=int, default=None,
                    help="WANN seed of the network within the selected rank (configs/networks.json); "
                         "default: the single network of the registry")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    args.seed_set = seeds.resolve_args(args)

    out = Path(args.out) if args.out else FT_ROOT / "results" / "m1" / args.task / (f"net{args.net_seed:02d}" if args.net_seed is not None else "") / f"{args.engine}_rep{args.rep}"
    out.mkdir(parents=True, exist_ok=True)
    reg = resolve_network(args.task, args.net_seed)
    t_start = time.perf_counter()

    with EvalServer.from_registry(args.task, threads=args.threads, net_seed=args.net_seed) as srv:
        n = srv.n_conn
        w0 = float(srv.shared_weight)
        w_max = args.w_max or 2.0 * float(srv.weight_vals.max())
        col = 1 if args.reward == "original" else 0

        def to_mags(X):
            return np.clip(np.exp(X), args.w_min, w_max)

        def evaluate(X, n_eps, base_seed):
            r = srv.per_synapse(to_mags(X), n_eps, base_seed)[col]
            return r                                        # (n_cand, n_eps)

        x0 = np.full(n, np.log(w0))
        lam = args.popsize or (max(2, round(args.popsize_mult * default_popsize(n))) if args.popsize_mult != 1 else None)
        eng = make_engine(args.engine, x0, args.sigma0, lam, seed=args.rep, q_star=args.slres_qstar,
                          lower=np.log(args.w_min), upper=np.log(w_max), random_ties=args.random_ties)
        print(f"[M1] task={args.task} net={reg['net']} n_conn={n} w0={w0} w_max={w_max} "
              f"engine={eng.name} lambda={eng.lam} K={args.eps} threads={srv.threads}", flush=True)

        trace_f = open(out / "trace.csv", "w", newline="")
        trace = csv.writer(trace_f)
        trace.writerow(["gen", "tune_episodes", "wall_s", "gen_s", "center_tune", "pop_mean", "pop_best",
                        "sigma", "val_center", "val_m0", "mag_min", "mag_median", "mag_max", "n_at_wmin"])

        best_val, best_val_x, best_val_gen = -np.inf, x0.copy(), -1
        val_m0 = None
        tune_eps = 0
        gens_done, val_gen, last_k = 0, -1, args.eps

        def validate(gen):
            nonlocal val_m0, best_val, best_val_x, best_val_gen, val_gen
            if val_m0 is None:
                # M0 on the validation seeds, computed once: the same network on the same seeds gives the same
                # episodes, so re-evaluating it at every checkpoint (as before 2026-12-08) only cost time.
                val_m0 = float(evaluate(x0[None], args.val_eps, seeds.valid_seed())[0].mean())
            val_c = float(evaluate(eng.mean[None], args.val_eps, seeds.valid_seed())[0].mean())
            val_gen = gen
            if val_c > best_val:
                best_val, best_val_x, best_val_gen = val_c, eng.mean.copy(), gen
            return val_c, val_m0

        for gen in range(args.gens):
            t_gen = time.perf_counter()
            X = eng.ask()
            lam = X.shape[0]
            # slres_paired: also re-evaluate the previous top-mu on THIS generation's seeds
            Xp = eng.paired_ask() if hasattr(eng, "paired_ask") else None
            rows = [X] + ([Xp] if Xp is not None else []) + [eng.mean[None, :]]
            batch = np.vstack(rows)                            # offspring | prev top-mu | center
            k_gen = episodes_this_gen(args.budget, tune_eps, batch.shape[0], args.eps)   # fewer only at the end
            if k_gen < 1:
                break                                          # not even 1 episode each: budget used up
            R = evaluate(batch, k_gen, seeds.tune_seed(args.rep, gen, args.seed_set))
            fit_all = R.mean(axis=1)
            tune_eps += batch.shape[0] * k_gen
            gens_done, last_k = gen + 1, k_gen
            fit = np.concatenate([fit_all[:lam], fit_all[-1:]])   # offspring + center (for the trace)
            if Xp is not None:
                eng.tell(X, -fit_all[:lam], loss_center=-fit_all[-1], loss_prev_now=-fit_all[lam:-1])
            else:
                eng.tell(X, -fit_all[:lam], loss_center=-fit_all[-1])

            val_c = ""
            val_m = ""
            # also validate the last generation (the next one would not fit, or this one was shortened)
            last = gen == args.gens - 1 or budget_exhausted(args.budget, tune_eps, batch.shape[0])
            if (gen + 1) % args.val_every == 0 or last:
                val_c, val_m = validate(gen)
            m = to_mags(eng.mean)
            gen_s = time.perf_counter() - t_gen
            trace.writerow([gen, tune_eps, round(time.perf_counter() - t_start, 3), round(gen_s, 3),
                            fit[-1], fit[:-1].mean(), fit[:-1].max(), eng.sigma, val_c, val_m,
                            m.min(), np.median(m), m.max(), int(np.sum(m <= args.w_min * 1.0001))])
            trace_f.flush()
            vs = f"  val center={val_c:.2f} m0={val_m:.2f}" if val_c != "" else ""
            ks = f"  K={k_gen}" if k_gen != args.eps else ""
            print(f"gen {gen:4d}  center={fit[-1]:9.2f}  pop mean={fit[:-1].mean():9.2f} "
                  f"best={fit[:-1].max():9.2f}  sigma={eng.sigma:.3f}{ks}  {gen_s:6.2f}s{vs}", flush=True)
            if last:
                break
        if gens_done and val_gen != gens_done - 1:            # e.g. the next generation's batch was larger
            validate(gens_done - 1)
        trace_f.close()
        tune_wall = time.perf_counter() - t_start

        # ---- held-out comparison (paired seeds) ----------------------------
        final_x = eng.mean.copy()
        H = evaluate(np.vstack([x0, final_x, best_val_x]), args.hold_eps, seeds.hold_seed(args.seed_set))
        rows = {"M0_shared": H[0], "M1_final": H[1], "M1_bestval": H[2]}
        hold = {k: {"mean": float(v.mean()), "std": float(v.std(ddof=1))} for k, v in rows.items()}
        hold["M1_final_vs_M0"] = paired_summary(H[1], H[0])
        hold["M1_bestval_vs_M0"] = paired_summary(H[2], H[0])

        meta = {"task": args.task, "net_seed": args.net_seed, "net": reg["net"], "override": reg.get("override"),
                "shared_weight": w0, "method": "M1", "engine": eng.name, "rep": args.rep}
        save_weights(out / "weights_final.json", srv, to_mags(final_x), {**meta, "which": "final_center"})
        save_weights(out / "weights_bestval.json", srv, to_mags(best_val_x),
                     {**meta, "which": f"best_validation_center(gen {best_val_gen})"})

        eps_s = srv.episodes_per_second()
        summary = {
            **meta, "args": vars(args), "n_conn": n, "lambda": eng.lam, "w_max": w_max,
            "generations_run": gens_done, "tune_episodes": tune_eps, "last_gen_eps": last_k,
            "total_episodes_incl_val_hold": srv.stats.episodes,
            "wall_seconds_total": time.perf_counter() - t_start, "wall_seconds_tuning": tune_wall,
            "server_threads": srv.threads, "server_episodes_per_second": eps_s,
            "best_val": {"gen": best_val_gen, "val_mean": best_val, "val_m0": val_m0},
            "holdout": hold, "final_engine_state": eng.state(),
        }
        np.savez(out / "holdout_returns.npz", **{k: np.asarray(v, dtype=float) for k, v in rows.items()})
        (out / "summary.json").write_text(json.dumps(summary, indent=1))

    print("\n=== held-out ({} episodes, {} reward) ===".format(args.hold_eps, args.reward))
    for k in ("M0_shared", "M1_final", "M1_bestval"):
        print(f"  {k:12s} mean={hold[k]['mean']:9.2f}  sd={hold[k]['std']:8.2f}")
    for k in ("M1_final_vs_M0", "M1_bestval_vs_M0"):
        s = hold[k]
        print(f"  {k:18s} diff={s['mean_diff']:+8.2f}  95% CI [{s['ci95'][0]:+.2f}, {s['ci95'][1]:+.2f}]"
              f"  better/worse={s['frac_better']:.2f}/{s['frac_worse']:.2f}")
    print(f"\nthroughput: {eps_s:.1f} episodes/s on {summary['server_threads']} threads; "
          f"{summary['tune_episodes']} tuning episodes in {tune_wall:.1f}s; results in {out}")


if __name__ == "__main__":
    main()
