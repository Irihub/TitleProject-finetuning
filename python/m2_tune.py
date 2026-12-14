#!/usr/bin/env python3
"""M2: per-synapse search directly in hardware precision (stage B, ODIN 3-bit).

Search space: one integer level per enabled connection, 0..2^b-1 (ODIN: 0..7;
level 0 = synapse off). Level l means magnitude l * delta, with
delta = w_shared / --l0, so the start (every synapse at level l0) is exactly
the trained M0 network (FINE_TUNING_PLAN §7e). Signs stay the genome's.

Engines:
  cmawm    CMA-ES with Margin (Hamano et al. 2022; `cmaes` package, class CMAwM).
           It runs CMA-ES on a continuous vector that is rounded for
           evaluation. The margin keeps a minimum probability of moving each
           variable to a neighbouring level. Defaults: lambda = 4+3ln n,
           margin = 1/(n*lambda), sigma0 = --sigma0 levels (default 1).
           Each generation evaluates lambda offspring plus the rounded mean
           ("center") on the same K fresh seeds.
  cat      Categorical search over the same levels (added 2026-12-14): CatCMA with Margin (Hamano et al.,
           GECCO 2025; `cmaes` >= 0.12, class CatCMAwM) with categorical variables only. Every connection is
           one categorical variable whose 2^b categories are the hardware levels, so, unlike cmawm, the
           search assumes NO order between levels (a level's neighbours are not treated as similar).
           Start = M0: each connection's distribution puts 1 - --p-change on level l0 and spreads
           --p-change evenly over the other levels (level 0 included). The center is each connection's
           most probable level. lambda = library default 4+3ln n (x --popsize-mult); the categorical
           margin is the library's fixed formula. Same loop, budget and checkpoints as cmawm.
  oneplus  (1+lambda), a Python port of og-wann-cpp's wann_car_odin_finetune
           with the same defaults:
             - lambda 16; each child changes 1 + Geometric(0.5) synapses, up
               to --max-mut 3 (80 % +-1 level, 10 % to 0, 10 % random level);
             - screen: parent and children on the same K fresh seeds;
             - confirm: the --confirm-top 2 best children that beat the parent
               are re-run with the parent on --confirm-eps 10 FRESH seeds;
             - accept a child only if the one-sided paired t-test gives
               p < alpha/K (alpha 0.05, Bonferroni over the confirmed
               children) AND the gain >= --min-effect 0.002 x |parent|.
           Confirmation episodes count toward --budget.

Checkpointing and reporting are as in M1:
  - Every --val-every generations, the center is compared on a fixed
    validation set; that set is used only to pick a checkpoint.
  - At the start, "best uniform level" (every synapse at the same level
    1..2^b-1) is chosen on the same validation set. It is the strongest
    deployable no-tuning baseline.
  - At the end, M0, best_uniform, the final center and the best-validation
    center are compared on the hold-out seeds shared with every method (paired).

Examples (from finetuning/):
  python3 python/m2_tune.py --task car --engine cmawm --rep 0 --budget 200000 --gens 100000 --eps 10
  python3 python/m2_tune.py --task disc_mc --engine oneplus --rep 0 --budget 50000 --gens 100000

Outputs in results/m2/<task>/<engine>_<bits>b_rep<rep>/:
  trace.csv, summary.json, levels_final.json, levels_bestval.json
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
from ftlib.engines import default_popsize                           # noqa: E402
from ftlib.evaluator import FT_ROOT, EvalServer, resolve_network  # noqa: E402
from ftlib.stats import paired_summary                              # noqa: E402
from ftlib.ttest import paired_test                                 # noqa: E402

CONFIRM_OFFSET = 500     # confirmation seeds: second half of each generation's tune-seed block


class CMAwMEngine:
    def __init__(self, x0, sigma0, top, popsize, seed, margin=None):
        from cmaes import CMAwM
        n = len(x0)
        self.lam = popsize or default_popsize(n)
        self.top = top
        self.opt = CMAwM(mean=np.asarray(x0, dtype=float), sigma=sigma0, bounds=np.tile([0.0, float(top)], (n, 1)),
                         steps=np.ones(n), seed=seed, population_size=self.lam, margin=margin)
        self._tell = None

    def ask(self) -> np.ndarray:
        ev, tl = zip(*(self.opt.ask() for _ in range(self.lam)))
        self._tell = list(tl)
        return np.rint(np.array(ev)).astype(int)

    def tell(self, loss: np.ndarray):
        self.opt.tell(list(zip(self._tell, [float(v) for v in loss])))

    @property
    def center(self) -> np.ndarray:
        return np.clip(np.rint(self.opt._cma._mean), 0, self.top).astype(int)

    @property
    def sigma(self) -> float:
        return float(self.opt._cma._sigma)

    def state(self) -> dict:
        return {"sigma": self.sigma, "margin": float(self.opt.margin), "lambda": self.lam,
                "mean": self.opt._cma._mean.tolist()}


class CatEngine:
    """Every connection = one categorical variable over the levels 0..top (CatCMAwM, categorical part only)."""

    def __init__(self, lv0, top, p_change, popsize, seed):
        from cmaes import CatCMAwM
        n, K = len(lv0), top + 1
        if not 0.0 < p_change < 1.0 - 1.0 / K:
            raise ValueError(f"--p-change must be in (0, {1 - 1 / K:.3f}) so that level l0 stays the most probable")
        q0 = np.full((n, K), p_change / (K - 1))
        q0[np.arange(n), np.asarray(lv0, dtype=int)] = 1.0 - p_change
        self.top = top
        self.opt = CatCMAwM(c_space=[K] * n, population_size=popsize, cat_param=q0, seed=seed)
        self.lam = self.opt.population_size
        self._sols = None

    def ask(self) -> np.ndarray:
        self._sols = [self.opt.ask() for _ in range(self.lam)]
        return np.array([np.argmax(s.c, axis=1) for s in self._sols], dtype=int)   # one-hot -> level

    def tell(self, loss: np.ndarray):
        self.opt.tell([(s, float(v)) for s, v in zip(self._sols, loss)])

    @property
    def q(self) -> np.ndarray:
        return self.opt._q[:, :self.top + 1]

    @property
    def center(self) -> np.ndarray:
        return np.argmax(self.q, axis=1).astype(int)

    @property
    def sigma(self) -> float:
        """Spread: mean probability that a sample takes another level than the connection's most probable one
        (logged in the 'sigma' column; starts at --p-change, shrinks as the distribution concentrates)."""
        return float(np.mean(1.0 - self.q.max(axis=1)))

    def state(self) -> dict:
        return {"spread": self.sigma, "lambda": self.lam, "generation": int(self.opt.generation),
                "margin": float(np.min(self.opt._qmin)), "max_prob": np.round(self.q.max(axis=1), 4).tolist()}


def mutate(rng, lv: np.ndarray, top: int, max_mut: int) -> np.ndarray:
    """Same mutation as wann_car_odin_finetune (levels = top+1)."""
    lv = lv.copy()
    n_mut = 1
    while n_mut < max_mut and rng.random() < 0.5:
        n_mut += 1
    for _ in range(n_mut):
        k = rng.integers(len(lv))
        old = lv[k]
        r = rng.random()
        if r < 0.8:
            nw = old + (1 if rng.random() < 0.5 else -1)
            if nw < 0 or nw > top:
                nw = old + (1 if old == 0 else -1)
        elif r < 0.9:
            nw = 0
        else:
            nw = int(rng.integers(top + 1))
        if nw == old:
            nw = (old + 1) % (top + 1)
        lv[k] = nw
    return lv


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=["car", "disc_mc", "acrobot"])
    ap.add_argument("--engine", default="cmawm", choices=["cmawm", "cat", "oneplus"])
    ap.add_argument("--rep", type=int, default=0)
    ap.add_argument("--bits", type=int, default=3)
    ap.add_argument("--l0", type=int, default=4, help="level equal to the trained shared weight")
    ap.add_argument("--init-level", type=int, default=None, help="start level (default: --l0, i.e. M0)")
    ap.add_argument("--gens", type=int, default=50)
    ap.add_argument("--budget", type=int, default=None, help="stop after this many tuning episodes")
    ap.add_argument("--eps", type=int, default=10, help="K: screening episodes per candidate per generation")
    ap.add_argument("--popsize", type=int, default=None, help="lambda (cmawm: 4+3ln n; oneplus: 16)")
    ap.add_argument("--sigma0", type=float, default=1.0, help="cmawm: initial step size in levels")
    ap.add_argument("--margin", type=float, default=None, help="cmawm: margin (default 1/(n*lambda))")
    ap.add_argument("--margin-mult", type=float, default=1.0, help="cmawm: margin = mult/(n*lambda) if --margin is not given")
    ap.add_argument("--popsize-mult", type=float, default=1.0,
                    help="cmawm, cat: lambda = round(mult x (4+3ln n)) when --popsize is not given")
    ap.add_argument("--p-change", type=float, default=0.1,
                    help="cat: initial probability that a connection samples a level other than l0 (spread "
                         "evenly over the other levels); the role sigma0 has in cmawm")
    ap.add_argument("--max-mut", type=int, default=3, help="oneplus")
    ap.add_argument("--confirm-eps", type=int, default=10, help="oneplus")
    ap.add_argument("--confirm-top", type=int, default=2, help="oneplus")
    ap.add_argument("--alpha", type=float, default=0.05, help="oneplus")
    ap.add_argument("--min-effect", type=float, default=0.002, help="oneplus")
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
    if args.eps > CONFIRM_OFFSET or args.confirm_eps > 1000 - CONFIRM_OFFSET:
        ap.error("--eps and --confirm-eps must each be <= 500 (seed block layout)")

    out = Path(args.out) if args.out else FT_ROOT / "results" / "m2" / args.task / (f"net{args.net_seed:02d}" if args.net_seed is not None else "") / f"{args.engine}_{args.bits}b_rep{args.rep}"
    out.mkdir(parents=True, exist_ok=True)
    reg = resolve_network(args.task, args.net_seed)
    col = 1 if args.reward == "original" else 0
    t_start = time.perf_counter()

    with EvalServer.from_registry(args.task, threads=args.threads, net_seed=args.net_seed) as srv:
        n, w0 = srv.n_conn, float(srv.shared_weight)
        top = quant.n_levels(args.bits) - 1
        delta = quant.delta_l0(w0, args.l0)
        lv0 = np.full(n, args.init_level if args.init_level is not None else args.l0, dtype=int)
        m0 = np.full(n, w0)

        def ev(levels, n_eps, base_seed):
            return srv.per_synapse(quant.to_mags(np.atleast_2d(levels), delta), n_eps, base_seed)[col]

        # best uniform level, chosen on the validation set (never on hold-out)
        uni = np.arange(1, top + 1)
        Ru = ev(np.repeat(uni[:, None], n, axis=1), args.val_eps, seeds.valid_seed())
        best_uni = int(uni[np.argmax(Ru.mean(axis=1))])
        print(f"[M2] task={args.task} engine={args.engine} n_conn={n} w0={w0} bits={args.bits} delta={delta:.4g} "
              f"(level {args.l0} = w0) start level={lv0[0]} threads={srv.threads}")
        print("uniform levels on validation: " + "  ".join(f"{l}:{m:.1f}" for l, m in zip(uni, Ru.mean(axis=1)))
              + f"  -> best uniform level {best_uni}", flush=True)

        rng = np.random.default_rng(args.rep)
        if args.engine == "cmawm":
            lam_c = args.popsize or (max(2, round(args.popsize_mult * default_popsize(n))) if args.popsize_mult != 1 else default_popsize(n))
            margin = args.margin if args.margin is not None else (args.margin_mult / (n * lam_c) if args.margin_mult != 1 else None)
            eng = CMAwMEngine(lv0.astype(float), args.sigma0, top, lam_c, args.rep, margin)
            lam = eng.lam
        elif args.engine == "cat":
            lam_c = args.popsize or (max(2, round(args.popsize_mult * default_popsize(n))) if args.popsize_mult != 1 else None)
            eng = CatEngine(lv0, top, args.p_change, lam_c, args.rep)
            lam = eng.lam
        else:
            eng = None
            lam = args.popsize or 16
            parent = lv0.copy()

        trace_f = open(out / "trace.csv", "w", newline="")
        trace = csv.writer(trace_f)
        trace.writerow(["gen", "tune_episodes", "wall_s", "gen_s", "center_tune", "pop_mean", "pop_best", "sigma",
                        "accepted", "conf_diff", "conf_p", "val_center", "val_m0", "n_zero", "n_changed_vs_m0"])
        best_val, best_val_lv, best_val_gen, val_m0 = -np.inf, lv0.copy(), -1, None
        tune_eps, n_acc, gen = 0, 0, 0
        gens_done, val_gen, last_k = 0, -1, args.eps

        def validate(gen, center):
            nonlocal val_m0, best_val, best_val_lv, best_val_gen, val_gen
            if val_m0 is None:
                # M0 on the validation seeds, computed once: the same network on the same seeds gives the same
                # episodes, so re-evaluating it at every checkpoint (as before 2026-12-08) only cost time.
                val_m0 = float(srv.per_synapse(np.atleast_2d(m0), args.val_eps, seeds.valid_seed())[col][0].mean())
            val_c = float(srv.per_synapse(np.atleast_2d(quant.to_mags(center, delta)), args.val_eps,
                                          seeds.valid_seed())[col][0].mean())
            val_gen = gen
            if val_c > best_val:
                best_val, best_val_lv, best_val_gen = val_c, center.copy(), gen
            return val_c, val_m0

        # one generation's cost (lambda + center, or parent + kids [+ confirmation, oneplus])
        n_rows = lam + 1
        oneplus_max = (lam + 1) * args.eps + (args.confirm_top + 1) * args.confirm_eps
        for gen in range(args.gens):
            t_gen = time.perf_counter()
            s_seed = seeds.tune_seed(args.rep, gen, args.seed_set)
            accepted, cdiff, cp = "", "", ""
            if eng is not None:
                k_gen = episodes_this_gen(args.budget, tune_eps, n_rows, args.eps)   # fewer only at the end
                if k_gen < 1:
                    break                                     # not even 1 episode each: budget used up
                X = eng.ask()
                R = ev(np.vstack([X, eng.center[None]]), k_gen, s_seed)
                fit = R.mean(axis=1)
                tune_eps += (lam + 1) * k_gen
                gens_done, last_k = gen + 1, k_gen
                eng.tell(-fit[:-1])
                center, sigma = eng.center, eng.sigma
                c_fit = fit[-1]
            else:
                # (1+lambda), not in the Optuna studies: hard cap, a generation runs only if its largest
                # possible cost (with confirmation) still fits in the budget
                if args.budget and tune_eps + oneplus_max > args.budget:
                    break
                gens_done = gen + 1
                kids = np.vstack([mutate(rng, parent, top, args.max_mut) for _ in range(lam)])
                R = ev(np.vstack([parent[None], kids]), args.eps, s_seed)
                fit = R.mean(axis=1)[1:]
                p_fit = R[0].mean()
                tune_eps += (lam + 1) * args.eps
                order = [i for i in np.argsort(-fit, kind="stable") if fit[i] > p_fit][:args.confirm_top]
                accepted = 0
                if order:
                    Rc = ev(np.vstack([parent[None], kids[order]]), args.confirm_eps, s_seed + CONFIRM_OFFSET)
                    tune_eps += (len(order) + 1) * args.confirm_eps
                    alpha_k = args.alpha / len(order)
                    best = None
                    for j, i in enumerate(order):
                        d, p = paired_test(Rc[j + 1], Rc[0])
                        if p < alpha_k and d >= args.min_effect * max(abs(Rc[0].mean()), 1e-9) and \
                                (best is None or d > best[1]):
                            best = (i, d, p)
                    if best is not None:
                        parent = kids[best[0]].copy()
                        accepted, cdiff, cp = 1, best[1], best[2]
                        n_acc += 1
                center, sigma, c_fit = parent, float("nan"), p_fit

            val_c = val_m = ""
            # also validate the last generation (the next one would not fit, or this one was shortened)
            if eng is not None:
                last = gen == args.gens - 1 or budget_exhausted(args.budget, tune_eps, n_rows)
            else:
                last = gen == args.gens - 1 or bool(args.budget and tune_eps + oneplus_max > args.budget)
            if (gen + 1) % args.val_every == 0 or last:
                val_c, val_m = validate(gen, center)
            gen_s = time.perf_counter() - t_gen
            trace.writerow([gen, tune_eps, round(time.perf_counter() - t_start, 3), round(gen_s, 3), c_fit,
                            fit.mean(), fit.max(), sigma, accepted, cdiff, cp, val_c, val_m,
                            int(np.sum(center == 0)), int(np.sum(center != lv0))])
            trace_f.flush()
            vs = f"  val center={val_c:.2f} m0={val_m:.2f}" if val_c != "" else ""
            extra = f"sigma={sigma:.3f}" if eng is not None else f"accepted={n_acc}"
            print(f"gen {gen:4d}  center={c_fit:9.2f}  pop mean={fit.mean():9.2f} best={fit.max():9.2f}  {extra}  "
                  f"changed={int(np.sum(center != lv0))} zero={int(np.sum(center == 0))}"
                  f"{f'  K={k_gen}' if eng is not None and k_gen != args.eps else ''}  {gen_s:5.2f}s{vs}",
                  flush=True)
            if last:
                break
        if gens_done and val_gen != gens_done - 1:
            validate(gens_done - 1, eng.center if eng is not None else parent)
        trace_f.close()
        tune_wall = time.perf_counter() - t_start

        final_lv = center.copy()
        names = ["M0", "best_uniform", "M2_final", "M2_bestval"]
        H = srv.per_synapse(np.vstack([m0, quant.to_mags(np.full(n, best_uni), delta),
                                       quant.to_mags(final_lv, delta), quant.to_mags(best_val_lv, delta)]),
                            args.hold_eps, seeds.hold_seed(args.seed_set))[col]
        rows = dict(zip(names, H))
        hold = {k: {"mean": float(v.mean()), "std": float(v.std(ddof=1))} for k, v in rows.items()}
        for a, b in (("M2_final", "M0"), ("M2_bestval", "M0"), ("M2_bestval", "best_uniform"),
                     ("best_uniform", "M0")):
            hold[f"{a}_vs_{b}"] = paired_summary(rows[a], rows[b])

        meta = {"task": args.task, "net_seed": args.net_seed, "net": reg["net"], "override": reg.get("override"), "shared_weight": w0,
                "method": "M2", "engine": args.engine, "rep": args.rep}
        quant.save_levels_json(out / "levels_final.json", srv.conns, final_lv, delta, args.bits,
                               {**meta, "which": "final_center"})
        quant.save_levels_json(out / "levels_bestval.json", srv.conns, best_val_lv, delta, args.bits,
                               {**meta, "which": f"best_validation_center(gen {best_val_gen})"})
        summary = {
            **meta, "args": vars(args), "n_conn": n, "lambda": lam, "delta": delta, "best_uniform_level": best_uni,
            "uniform_val_means": dict(zip(uni.tolist(), Ru.mean(axis=1).tolist())),
            "generations_run": gens_done, "tune_episodes": tune_eps, "last_gen_eps": last_k, "accepted": n_acc if eng is None else None,
            "total_episodes_incl_val_hold": srv.stats.episodes, "wall_seconds_tuning": tune_wall,
            "wall_seconds_total": time.perf_counter() - t_start, "server_threads": srv.threads,
            "server_episodes_per_second": srv.episodes_per_second(),
            "best_val": {"gen": best_val_gen, "val_mean": best_val, "val_m0": val_m0},
            "final_changed_vs_m0": int(np.sum(final_lv != lv0)), "final_zero": int(np.sum(final_lv == 0)),
            "holdout": hold, "final_engine_state": eng.state() if eng is not None else None,
        }
        np.savez(out / "holdout_returns.npz", **{k: np.asarray(v, dtype=float) for k, v in rows.items()})
        (out / "summary.json").write_text(json.dumps(summary, indent=1))

    print(f"\n=== held-out ({args.hold_eps} episodes, {args.reward} reward) ===")
    for k in names:
        print(f"  {k:12s} mean={hold[k]['mean']:9.2f}  sd={hold[k]['std']:8.2f}")
    for k in ("M2_final_vs_M0", "M2_bestval_vs_M0", "M2_bestval_vs_best_uniform"):
        s = hold[k]
        print(f"  {k:27s} diff={s['mean_diff']:+8.2f}  95% CI [{s['ci95'][0]:+.2f}, {s['ci95'][1]:+.2f}]")
    print(f"\nthroughput: {summary['server_episodes_per_second']:.1f} episodes/s on {srv.threads} threads; "
          f"{tune_eps} tuning episodes in {tune_wall:.1f}s; results in {out}")


if __name__ == "__main__":
    main()
