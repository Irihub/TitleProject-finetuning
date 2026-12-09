#!/usr/bin/env python3
"""M4-CatCMA: multi-weight WANN fine-tuning with a LEARNED grouping (second M4 engine).

Same network model as m4_grid.py: the topology of the trained single-weight WANN stays frozen,
its connections are split into k groups and every synapse of group j gets the weight u_j (still ONE
weight per synapse, w_e = u_{g(e)}; signs stay the genome's). m4_grid.py draws the grouping at
random and searches the k values exhaustively; here ONE optimiser searches the grouping and the
k values together:

  categorical part  one variable per source neuron (--grouping source; per connection with
                    --grouping edge) with k categories = the group of that neuron's synapses
  value part        --grid wann  k continuous values in log-weight space, bounds [w_min, w_max]
                                 (as M1; --sigma0 in log units, default 0.35)
                    --grid hw    k hardware levels 0..2^b-1 (level 0 = group off, as M2;
                                 delta = w_shared / --l0; --sigma0 in levels, default 1.0). Searched
                                 as continuous level coordinates in [-0.5, 2^b-0.5] and rounded to
                                 the nearest level (as CMAwM samples continuously and rounds).

Optimiser: CatCMA (Hamano et al., GECCO 2024), the `cmaes` package's class CatCMA, which keeps a
margin (minimum probability) on the categorical distribution. Value variables are bounded continuous
ones (CatCMA keeps them in bounds by re-sampling, then clipping). The Gaussian starts with covariance
I and step size --sigma0 (so sigma0 means the same as in M1/M2); the categorical part starts uniform
(1/k).
lambda = 4 + floor(3 ln(k + #categorical variables)) (library default), x --popsize-mult.

Start = M0: the k values start at the trained shared weight (level --l0 on hardware), so the
starting center is exactly the original network whatever the grouping.

Loop (as M1/M2): every generation, lambda candidates and the center are evaluated on the same K
fresh episodes (--eps); the budget counts (lambda + 1) x K. The center is the Gaussian mean
(clipped, or rounded to the nearest level) with the most probable group of every unit.
Checkpointing and reporting are as in M1/M2 (validation outside the budget):
  - every --val-every generations the center is compared with M0 on the fixed validation set;
  - at the start, the best uniform network (every synapse at the same value: the task's
    WEIGHT_VALS on --grid wann, the levels 1..2^b-1 on --grid hw) is picked on that set;
  - at the end, M0, best_uniform, the final center and the best-validation center are compared on
    the hold-out seeds shared with every method (paired).

Examples (from finetuning/):
  python3 python/m4_catcma.py --task disc_mc --grid wann --k 3 --rep 0 --budget 20000 --gens 10000
  python3 python/m4_catcma.py --task car --grid hw --bits 3 --l0 4 --k 3 --rep 0 --budget 20000 --gens 10000

Outputs in results/m4/<task>/[net<SS>/]catcma[hw<b>b]_k<k>_<grouping>_rep<rep>/:
  trace.csv, summary.json, holdout_returns.npz, weights_final.json, weights_bestval.json
  (weights_*.json: the k values, the group of every unit, and every connection's group and magnitude)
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

sys.path.insert(0, str(Path(__file__).resolve().parent))
from ftlib import quant, seeds                                      # noqa: E402
from ftlib.budget import budget_exhausted, episodes_this_gen  # noqa: E402
from ftlib.evaluator import FT_ROOT, EvalServer, resolve_network  # noqa: E402
from ftlib.stats import paired_summary                              # noqa: E402


def grouping_units(conns: np.ndarray, mode: str) -> tuple[np.ndarray, np.ndarray]:
    """(unit ids, unit index of every connection). source: one unit per presynaptic neuron."""
    if mode == "edge":
        return np.arange(len(conns)), np.arange(len(conns))
    src = np.asarray(conns)[:, 0].astype(int)
    units, idx = np.unique(src, return_inverse=True)
    return units, idx


def default_lambda(n_vars: int) -> int:
    return 4 + int(np.floor(3 * np.log(n_vars)))          # CatCMA's own default


class CatEngine:
    """CatCMA over k bounded continuous values + one k-way category per unit.

    top=None: the values are log-weights within `bounds`. top=L: the values are level coordinates in
    [-0.5, L+0.5], rounded to the nearest level 0..L for evaluation (as CMAwM samples continuously and
    rounds)."""

    def __init__(self, k: int, n_units: int, x0: float, sigma0: float, popsize: int, seed: int,
                 bounds: tuple[float, float] | None = None, top: int | None = None):
        from cmaes import CatCMA
        self.k, self.top = k, top
        self.bounds = (-0.5, top + 0.5) if top is not None else tuple(bounds)
        self.opt = CatCMA(mean=np.full(k, float(x0)), sigma=sigma0, cat_num=np.full(n_units, k),
                          bounds=np.array([self.bounds] * k, dtype=float), cov=np.eye(k),
                          population_size=popsize, seed=seed)
        self.lam = self.opt.population_size
        self._sols = None

    def _values(self, x: np.ndarray) -> np.ndarray:
        x = np.clip(np.asarray(x, dtype=float), *self.bounds)
        return np.clip(np.rint(x), 0, self.top) if self.top is not None else x

    def ask(self) -> tuple[np.ndarray, np.ndarray]:
        """(values (lam, k), groups (lam, n_units))."""
        self._sols = [self.opt.ask() for _ in range(self.lam)]          # (x, one-hot c) pairs
        vals = np.array([self._values(x) for x, _ in self._sols], dtype=float)
        groups = np.array([np.argmax(c, axis=1) for _, c in self._sols], dtype=int)
        return vals, groups

    def tell(self, loss: np.ndarray):
        self.opt.tell([(s, float(v)) for s, v in zip(self._sols, loss)])

    @property
    def q(self) -> np.ndarray:
        return self.opt._q[:, :self.k]

    def center(self) -> tuple[np.ndarray, np.ndarray]:
        """Gaussian mean (clipped; rounded to a level on hardware) and the most probable group per unit."""
        return self._values(self.opt._mean), np.argmax(self.q, axis=1)

    @property
    def sigma(self) -> float:
        """Effective step size sigma x sqrt(mean diag C), in value units (log-weight or levels). The raw
        sigma alone can grow large while C shrinks (seen on the toy problem), so it is not logged."""
        return float(self.opt._sigma * np.sqrt(np.mean(np.diag(self.opt._C))))

    def state(self) -> dict:
        return {"sigma_eff": self.sigma, "sigma_raw": float(self.opt._sigma), "lambda": self.lam,
                "mean": np.asarray(self.opt._mean).tolist(), "cat_probs": np.round(self.q, 4).tolist()}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=["car", "disc_mc", "acrobot"])
    ap.add_argument("--grid", default="wann", choices=["wann", "hw"],
                    help="wann: continuous values (stage A); hw: hardware levels (stage B)")
    ap.add_argument("--k", type=int, default=3, help="number of weight groups (proposal: 3)")
    ap.add_argument("--grouping", default="source", choices=["source", "edge"])
    ap.add_argument("--bits", type=int, default=3, help="hw: magnitude bits")
    ap.add_argument("--l0", type=int, default=4, help="hw: level equal to the trained shared weight")
    ap.add_argument("--rep", type=int, default=0, help="repetition: optimiser seed and tuning seed stream")
    ap.add_argument("--gens", type=int, default=50)
    ap.add_argument("--budget", type=int, default=None,
                    help="stop after this many tuning episodes (validation/hold-out not counted)")
    ap.add_argument("--eps", type=int, default=10, help="K: episodes per candidate per generation")
    ap.add_argument("--popsize", type=int, default=None, help="lambda (default 4+3ln(k + #units))")
    ap.add_argument("--popsize-mult", type=float, default=1.0,
                    help="lambda = round(mult x default) when --popsize is not given (Optuna knob)")
    ap.add_argument("--sigma0", type=float, default=None,
                    help="initial step size: log-weight units on --grid wann (default 0.35, as M1), "
                         "levels on --grid hw (default 1.0, as M2)")
    ap.add_argument("--w-min", type=float, default=1e-3, help="wann: lower bound of the values")
    ap.add_argument("--w-max", type=float, default=None, help="wann: upper bound (default 2 x max WEIGHT_VALS)")
    ap.add_argument("--reward", default="original", choices=["original", "shaped"])
    ap.add_argument("--val-every", type=int, default=10)
    ap.add_argument("--val-eps", type=int, default=30)
    ap.add_argument("--hold-eps", type=int, default=100)
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--pilot", action="store_true", help="use the pilot tuning and hold-out seed ranges")
    ap.add_argument("--seed-set", default=None, choices=["final", "pilot", "optuna"],
                    help="episode-seed ranges (ftlib/seeds.py); default final, or pilot with --pilot")
    ap.add_argument("--net-seed", type=int, default=None,
                    help="WANN seed of the network within the selected rank (configs/networks.json); "
                         "default: the single network of the registry")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    args.seed_set = seeds.resolve_args(args)
    if args.k < 2:
        ap.error("--k must be >= 2 (k = 1 is M0)")
    if args.eps >= seeds.GEN_STRIDE:
        ap.error(f"--eps must be < {seeds.GEN_STRIDE} (seed block layout)")
    hw = args.grid == "hw"
    if args.sigma0 is None:
        args.sigma0 = 1.0 if hw else 0.35

    tag = ("catcma" + (f"hw{args.bits}b" if hw else "")) + f"_k{args.k}_{args.grouping}"
    out = Path(args.out) if args.out else (FT_ROOT / "results" / "m4" / args.task /
                                           (f"net{args.net_seed:02d}" if args.net_seed is not None else "") /
                                           f"{tag}_rep{args.rep}")
    out.mkdir(parents=True, exist_ok=True)
    reg = resolve_network(args.task, args.net_seed)
    col = 1 if args.reward == "original" else 0
    t_start = time.perf_counter()

    with EvalServer.from_registry(args.task, threads=args.threads, net_seed=args.net_seed) as srv:
        n, w0 = srv.n_conn, float(srv.shared_weight)
        conns = np.asarray(srv.conns)
        units, unit_of = grouping_units(conns, args.grouping)
        m0 = np.full(n, w0)
        if hw:
            top = quant.n_levels(args.bits) - 1               # levels 0..top; level 0 (group off) allowed, as M2
            delta = quant.delta_l0(w0, args.l0)
            x0, w_max, bounds = float(args.l0), None, None
        else:
            delta, top = None, None
            w_max = args.w_max or 2.0 * float(np.max(srv.weight_vals))
            bounds = (float(np.log(args.w_min)), float(np.log(w_max)))
            x0 = float(np.log(w0))

        def value_mags(vals: np.ndarray) -> np.ndarray:
            """k optimiser values -> k magnitudes."""
            v = np.asarray(vals, dtype=float)
            return v * delta if hw else np.clip(np.exp(v), args.w_min, w_max)

        def net_mags(vals: np.ndarray, groups: np.ndarray) -> np.ndarray:
            """(values, groups) of one or several candidates -> per-synapse magnitudes."""
            V, G = np.atleast_2d(vals), np.atleast_2d(groups)
            U = np.vstack([value_mags(v) for v in V])                 # (c, k)
            return np.take_along_axis(U, G[:, unit_of], axis=1)       # (c, n)

        def ev(M, n_eps, base_seed):
            return srv.per_synapse(np.atleast_2d(M), n_eps, base_seed)[col]

        # best uniform network on the validation set (outside the budget, as M2's best uniform level)
        uni_vals = np.arange(1, top + 1) * delta if hw else np.asarray(srv.weight_vals, dtype=float)
        Ru = ev(np.repeat(uni_vals[:, None], n, axis=1), args.val_eps, seeds.valid_seed())
        best_uni = float(uni_vals[np.argmax(Ru.mean(axis=1))])

        n_vars = args.k + len(units)
        lam = args.popsize or max(2, round(args.popsize_mult * default_lambda(n_vars)))
        eng = CatEngine(args.k, len(units), x0, args.sigma0, lam, args.rep, bounds=bounds, top=top)
        print(f"[M4-CatCMA] task={args.task} net={reg['net']} grid={args.grid} k={args.k} grouping={args.grouping} "
              f"n_conn={n} units={len(units)} w0={w0}" + (f" bits={args.bits} delta={delta:.4g} (level {args.l0} = w0)"
                                                          if hw else f" w_max={w_max}") +
              f" lambda={eng.lam} K={args.eps} sigma0={args.sigma0} threads={srv.threads}", flush=True)
        print("uniform networks on validation: " + "  ".join(f"{u:.4g}:{m:.1f}" for u, m in zip(uni_vals, Ru.mean(axis=1)))
              + f"  -> best uniform {best_uni:.4g}", flush=True)

        trace_f = open(out / "trace.csv", "w", newline="")
        trace = csv.writer(trace_f)
        trace.writerow(["gen", "tune_episodes", "wall_s", "gen_s", "center_tune", "pop_mean", "pop_best", "sigma",
                        "val_center", "val_m0", "center_values", "group_sizes", "mean_max_prob", "n_distinct"])
        v0, g0 = eng.center()
        best_val, best_val_vg, best_val_gen, val_m0 = -np.inf, (v0.copy(), g0.copy()), -1, None
        tune_eps, gen = 0, 0
        gens_done, val_gen, last_k = 0, -1, args.eps
        n_rows = eng.lam + 1

        def validate(gen, cv, cg):
            nonlocal val_m0, best_val, best_val_vg, best_val_gen, val_gen
            if val_m0 is None:
                # M0 on the validation seeds, computed once: the same network on the same seeds gives the same
                # episodes, so re-evaluating it at every checkpoint (as before 2026-12-08) only cost time.
                val_m0 = float(ev(np.atleast_2d(m0), args.val_eps, seeds.valid_seed())[0].mean())
            val_c = float(ev(np.atleast_2d(net_mags(cv, cg)), args.val_eps, seeds.valid_seed())[0].mean())
            val_gen = gen
            if val_c > best_val:
                best_val, best_val_vg, best_val_gen = val_c, (cv.copy(), cg.copy()), gen
            return val_c, val_m0

        for gen in range(args.gens):
            t_gen = time.perf_counter()
            k_gen = episodes_this_gen(args.budget, tune_eps, n_rows, args.eps)   # fewer only at the end
            if k_gen < 1:
                break                                         # not even 1 episode each: budget used up
            V, G = eng.ask()
            cv, cg = eng.center()
            R = ev(np.vstack([net_mags(V, G), net_mags(cv, cg)]), k_gen,
                   seeds.tune_seed(args.rep, gen, args.seed_set))
            fit = R.mean(axis=1)
            tune_eps += n_rows * k_gen
            gens_done, last_k = gen + 1, k_gen
            eng.tell(-fit[:-1])
            cv, cg = eng.center()                             # the center after the update

            val_c = val_m = ""
            # also validate the last generation (the next one would not fit, or this one was shortened)
            last = gen == args.gens - 1 or budget_exhausted(args.budget, tune_eps, n_rows)
            if (gen + 1) % args.val_every == 0 or last:
                val_c, val_m = validate(gen, cv, cg)
            sizes = np.bincount(cg, minlength=args.k)
            used = value_mags(cv)[sizes > 0]
            gen_s = time.perf_counter() - t_gen
            trace.writerow([gen, tune_eps, round(time.perf_counter() - t_start, 3), round(gen_s, 3), fit[-1],
                            fit[:-1].mean(), fit[:-1].max(), eng.sigma, val_c, val_m,
                            ";".join(f"{u:.5g}" for u in value_mags(cv)), ";".join(map(str, sizes)),
                            round(float(eng.q.max(axis=1).mean()), 4), len(np.unique(np.round(used, 9)))])
            trace_f.flush()
            vs = f"  val center={val_c:.2f} m0={val_m:.2f}" if val_c != "" else ""
            print(f"gen {gen:4d}  center={fit[-1]:9.2f}  pop mean={fit[:-1].mean():9.2f} best={fit[:-1].max():9.2f}  "
                  f"sigma={eng.sigma:.3f}  values={np.round(value_mags(cv), 4).tolist()} sizes={sizes.tolist()}  "
                  f"{f'K={k_gen}  ' if k_gen != args.eps else ''}{gen_s:5.2f}s{vs}", flush=True)
            if last:
                break
        if gens_done and val_gen != gens_done - 1:
            validate(gens_done - 1, *eng.center())
        trace_f.close()
        tune_wall = time.perf_counter() - t_start

        final_vg = eng.center()
        names = ["M0", "best_uniform", "M4_final", "M4_bestval"]
        H = ev(np.vstack([m0, np.full(n, best_uni), net_mags(*final_vg), net_mags(*best_val_vg)]),
               args.hold_eps, seeds.hold_seed(args.seed_set))
        rows = dict(zip(names, H))
        hold = {k: {"mean": float(v.mean()), "std": float(v.std(ddof=1))} for k, v in rows.items()}
        for a, b in (("M4_final", "M0"), ("M4_bestval", "M0"), ("M4_bestval", "best_uniform"), ("best_uniform", "M0")):
            hold[f"{a}_vs_{b}"] = paired_summary(rows[a], rows[b])

        meta = {"task": args.task, "net_seed": args.net_seed, "net": reg["net"], "override": reg.get("override"),
                "shared_weight": w0, "method": "M4", "engine": "catcma", "grid": args.grid, "k": args.k,
                "grouping": args.grouping, "rep": args.rep}

        def describe(vg) -> dict:
            vals, groups = vg
            sizes = np.bincount(groups, minlength=args.k)
            d = {"values": value_mags(vals).tolist(), "group_sizes_units": sizes.tolist(),
                 "group_sizes_conns": np.bincount(groups[unit_of], minlength=args.k).tolist(),
                 "n_distinct_used": int(len(np.unique(np.round(value_mags(vals)[sizes > 0], 9))))}
            if hw:
                d["levels"] = [int(v) for v in vals]
            return d

        def save(path: Path, vg, which: str):
            vals, groups = vg
            mags = net_mags(vals, groups)[0]
            g_conn = groups[unit_of]
            rows_ = [{"src": int(s), "dst": int(t), "excitatory": bool(e), "group": int(g), "magnitude": float(m)}
                     | ({"level": int(vals[g])} if hw else {})
                     for (s, t, e), g, m in zip(conns, g_conn, mags)]
            path.write_text(json.dumps({**meta, "which": which, **describe(vg),
                                        **({"bits": args.bits, "delta": delta} if hw else {}),
                                        "unit_groups": {str(int(u)): int(g) for u, g in zip(units, groups)},
                                        "connections": rows_}, indent=1))

        save(out / "weights_final.json", final_vg, "final_center")
        save(out / "weights_bestval.json", best_val_vg, f"best_validation_center(gen {best_val_gen})")
        summary = {
            **meta, "args": vars(args), "n_conn": n, "n_units": int(len(units)), "lambda": eng.lam,
            "delta": delta, "w_max": w_max, "best_uniform_value": best_uni,
            "uniform_val_means": dict(zip([f"{u:.6g}" for u in uni_vals], Ru.mean(axis=1).tolist())),
            "generations_run": gens_done, "tune_episodes": tune_eps, "last_gen_eps": last_k,
            "total_episodes_incl_val_hold": srv.stats.episodes, "wall_seconds_tuning": tune_wall,
            "wall_seconds_total": time.perf_counter() - t_start, "server_threads": srv.threads,
            "server_episodes_per_second": srv.episodes_per_second(),
            "best_val": {"gen": best_val_gen, "val_mean": best_val, "val_m0": val_m0},
            "final": describe(final_vg), "bestval": describe(best_val_vg),
            "holdout": hold, "final_engine_state": eng.state(),
        }
        np.savez(out / "holdout_returns.npz", **{k: np.asarray(v, dtype=float) for k, v in rows.items()})
        (out / "summary.json").write_text(json.dumps(summary, indent=1))

    print(f"\n=== held-out ({args.hold_eps} episodes, {args.reward} reward) ===")
    for k in names:
        print(f"  {k:12s} mean={hold[k]['mean']:9.2f}  sd={hold[k]['std']:8.2f}")
    for k in ("M4_final_vs_M0", "M4_bestval_vs_M0", "M4_bestval_vs_best_uniform"):
        s = hold[k]
        print(f"  {k:27s} diff={s['mean_diff']:+8.2f}  95% CI [{s['ci95'][0]:+.2f}, {s['ci95'][1]:+.2f}]")
    print(f"\nbest-val values {summary['bestval']['values']} (groups of units {summary['bestval']['group_sizes_units']}); "
          f"{tune_eps} tuning episodes in {tune_wall:.1f}s; results in {out}")


if __name__ == "__main__":
    main()
