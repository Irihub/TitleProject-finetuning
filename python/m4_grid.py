#!/usr/bin/env python3
"""M4: post-hoc multi-weight WANN (extension of Gadikar et al. 2021).

The topology of the trained single-weight WANN stays frozen. Its connections
are split into k groups, and every synapse of group j gets the weight u_j
(still ONE weight per synapse: w_e = u_{g(e)}). The k-tuple (u_1..u_k) is
searched exhaustively over a value set U:

  --grid wann   U = the task's WEIGHT_VALS                       (stage A, full precision)
  --grid custom U = --values (e.g. a finer set around the shared weight; Mountain Car's
                trained weight 8.0 is the top of WEIGHT_VALS, so the optimum may lie above it)
  --grid hw     U = hardware levels {1..2^b-1} * delta,          (stage B, M4-HW, e.g. ODIN 3-bit)
                delta = w_shared / --l0, so level l0 is exactly the trained weight
                (--include-zero also allows level 0, i.e. switching a whole group off;
                --level-step s keeps every s-th level, e.g. SpiNNaker 2 coarse grid
                --bits 4 --l0 8 --level-step 2 -> levels {2,4,...,14}, 7^3 tuples
                instead of 15^3; L0 must be a multiple of s so the trained weight stays)

Grouping (--grouping):
  source   all outgoing synapses of a presynaptic neuron share a group (neurons
           are hashed into k groups at random). Recommended main variant: it is
           native on chips whose weight or sign is organised per source (ODIN's
           Dale twins; RANC-style axon types).
  edge     every connection is hashed independently (Gadikar's grouping).
--samples groupings are drawn (Gadikar: 2-5, best kept), seeded by --rep.

Selection protocol:
  1. Screen. Every (grouping, tuple) is evaluated on the same common episodes:
     --screen-eps of them, or, with --budget B (the definitive runs and Optuna; the
     same episode budget as M1/M2), (B - confirmation episodes) // candidates.
     Diagonal tuples (u,...,u) are the plain shared-weight networks;
     they are the same for every grouping, so they are evaluated once.
  2. Confirm. The --top best non-diagonal candidates, the 2 best diagonals and
     M0 are re-evaluated on --confirm-eps FRESH episodes. This avoids picking a
     lucky screen winner.
       M4         = the best confirmed candidate overall (it can be a diagonal,
                    which would mean grouping did not help)
       best_diag  = the best confirmed diagonal (best re-selected shared weight)
  3. Hold-out. M0, M4 and best_diag are compared on the held-out seeds shared
     by all methods (paired).

Examples (from finetuning/):
  python3 python/m4_grid.py --task disc_mc --grid wann --k 3 --rep 0
  python3 python/m4_grid.py --task car --grid hw --bits 3 --l0 4 --k 3 --rep 0

Outputs in results/m4/<task>/<grid>_k<k>_<grouping>_rep<rep>/:
  summary.json, screen.csv (one row per candidate), weights_m4.json, groupings.json
"""
from __future__ import annotations

import argparse
import csv
import itertools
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
from ftlib.evaluator import FT_ROOT, EvalServer, resolve_network  # noqa: E402
from ftlib.stats import paired_summary                              # noqa: E402

CHUNK = 256          # candidates per server request (same base seed -> still common episodes)


def draw_grouping(rng, conns: np.ndarray, k: int, mode: str) -> np.ndarray:
    """Group index per connection. Redrawn until every group has >= 1 connection."""
    n = len(conns)
    for _ in range(1000):
        if mode == "edge":
            g = rng.integers(0, k, n)
        else:
            src = np.unique(conns[:, 0])
            gs = dict(zip(src.tolist(), rng.integers(0, k, len(src)).tolist()))
            g = np.array([gs[int(s)] for s in conns[:, 0]])
        if len(np.unique(g)) == k:
            return g
    raise RuntimeError(f"cannot split into {k} non-empty groups with grouping={mode}")


def evaluate(srv, mags: np.ndarray, n_eps: int, base_seed: int, col: int) -> np.ndarray:
    out = []
    for i in range(0, len(mags), CHUNK):
        out.append(srv.per_synapse(mags[i:i + CHUNK], n_eps, base_seed)[col])
    return np.vstack(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=["car", "disc_mc", "acrobot"])
    ap.add_argument("--grid", default="wann", choices=["wann", "hw", "custom"])
    ap.add_argument("--values", default=None, help="custom grid: comma-separated weight values")
    ap.add_argument("--k", type=int, default=3, help="number of weight groups (proposal: 3)")
    ap.add_argument("--grouping", default="source", choices=["source", "edge"])
    ap.add_argument("--samples", type=int, default=3, help="random groupings tried (Gadikar: 2-5)")
    ap.add_argument("--bits", type=int, default=3, help="hw grid: magnitude bits")
    ap.add_argument("--l0", type=int, default=4, help="hw grid: level that equals the trained shared weight")
    ap.add_argument("--include-zero", action="store_true", help="hw grid: allow level 0 (group off)")
    ap.add_argument("--level-step", type=int, default=1,
                    help="hw grid: keep every s-th level (coarse grid; SpiNNaker 2 uses 2). L0 must be a multiple of s")
    ap.add_argument("--budget", type=int, default=None,
                    help="episode budget for screening + confirmation (as M1/M2's tuning budget). The screening "
                         "episodes per candidate are then (budget - confirmation) // candidates, and --screen-eps "
                         "is ignored. The hold-out is outside the budget, as for every method.")
    ap.add_argument("--screen-eps", type=int, default=20, help="screening episodes per candidate (without --budget)")
    ap.add_argument("--top", type=int, default=5, help="non-diagonal candidates sent to confirmation")
    ap.add_argument("--confirm-eps", type=int, default=100)
    ap.add_argument("--pilot", action="store_true", help="use the pilot tuning and hold-out seed ranges")
    ap.add_argument("--seed-set", default=None, choices=["final", "pilot", "optuna"],
                    help="episode-seed ranges (ftlib/seeds.py); default final, or pilot with --pilot")
    ap.add_argument("--net-seed", type=int, default=None,
                    help="WANN seed of the network within the selected rank (configs/networks.json); "
                         "default: the single network of the registry")
    ap.add_argument("--hold-eps", type=int, default=100)
    ap.add_argument("--reward", default="original", choices=["original", "shaped"])
    ap.add_argument("--rep", type=int, default=0, help="repetition: groupings and screening/confirm seeds")
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    args.seed_set = seeds.resolve_args(args)

    if args.level_step < 1 or args.l0 % args.level_step:
        ap.error("--level-step must be >= 1 and divide --l0 (the trained weight must stay on the grid)")
    gname = {"hw": f"hw{args.bits}b" + (f"s{args.level_step}" if args.level_step > 1 else ""),
             "custom": "custom"}.get(args.grid, "wann")
    tag = f"{gname}_k{args.k}_{args.grouping}"
    out = Path(args.out) if args.out else FT_ROOT / "results" / "m4" / args.task / (f"net{args.net_seed:02d}" if args.net_seed is not None else "") / f"{tag}_rep{args.rep}"
    out.mkdir(parents=True, exist_ok=True)
    reg = resolve_network(args.task, args.net_seed)
    col = 1 if args.reward == "original" else 0
    t_start = time.perf_counter()

    with EvalServer.from_registry(args.task, threads=args.threads, net_seed=args.net_seed) as srv:
        n, w0 = srv.n_conn, float(srv.shared_weight)
        if args.grid == "wann":
            U, delta = np.array(srv.weight_vals, dtype=float), None
        elif args.grid == "custom":
            if not args.values:
                ap.error("--grid custom needs --values")
            U, delta = np.array([float(v) for v in args.values.split(",")]), None
        else:
            delta = quant.delta_l0(w0, args.l0)
            lv = np.arange(0 if args.include_zero else args.level_step, quant.n_levels(args.bits), args.level_step)
            U = lv * delta
        rng = np.random.default_rng(1_000_003 + args.rep)
        groupings = [draw_grouping(rng, srv.conns, args.k, args.grouping) for _ in range(args.samples)]

        # Candidate list: diagonals once (grouping -1), then non-diagonal tuples per grouping.
        tuples = list(itertools.product(range(len(U)), repeat=args.k))
        diag = [t for t in tuples if len(set(t)) == 1]
        offdiag = [t for t in tuples if len(set(t)) > 1]
        cands = [(-1, t) for t in diag] + [(s, t) for s in range(len(groupings)) for t in offdiag]
        g0 = np.zeros(n, dtype=int)

        def mags_of(s, t):
            return U[np.array(t)][groupings[s] if s >= 0 else g0]

        M = np.vstack([mags_of(s, t) for s, t in cands])
        n_confirm = min(2, len(diag)) + min(args.top, len(offdiag)) + 1          # 2 diagonals + top + M0
        if args.budget is not None:
            # Same episode budget as M1/M2: screening + confirmation must fit in it. The screening
            # episodes per candidate are what is left after confirmation, split evenly (rounded down).
            left = args.budget - n_confirm * args.confirm_eps
            args.screen_eps = left // len(cands)
            if args.screen_eps < 1:
                ap.error(f"--budget {args.budget} is too small: confirmation takes {n_confirm} x "
                         f"{args.confirm_eps} episodes and {len(cands)} candidates need >= 1 screening episode each")
            # What the rounding leaves over goes to the confirmation (2026-12-08): every confirmed network
            # gets the same extra episodes, so the run uses its budget to within n_confirm - 1 episodes
            # (before: up to 18 % of a 10k budget was left unused). --confirm-eps is the minimum.
            args.confirm_eps += (left - args.screen_eps * len(cands)) // n_confirm
            if max(args.screen_eps, args.confirm_eps) >= seeds.GEN_STRIDE:   # screening = block 0, confirmation = block 1
                ap.error(f"screening ({args.screen_eps}) and confirmation ({args.confirm_eps}) episodes per "
                         f"network must stay below {seeds.GEN_STRIDE} (seed block layout)")
        print(f"[M4] task={args.task} grid={args.grid} U={np.round(U, 4).tolist()} k={args.k} "
              f"grouping={args.grouping} samples={args.samples} candidates={len(cands)} "
              f"screen_eps={args.screen_eps} confirm_eps={args.confirm_eps}"
              + (f" (budget {args.budget})" if args.budget is not None else "") + " "
              f"group sizes={[np.bincount(g, minlength=args.k).tolist() for g in groupings]} "
              f"threads={srv.threads}", flush=True)

        # 1. screening
        t0 = time.perf_counter()
        R = evaluate(srv, M, args.screen_eps, seeds.tune_seed(args.rep, 0, args.seed_set), col)
        scr = R.mean(axis=1)
        screen_s = time.perf_counter() - t0
        with open(out / "screen.csv", "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["grouping", "diagonal"] + [f"u{j + 1}" for j in range(args.k)] + ["screen_mean", "screen_sd"])
            for (s, t), m, r in zip(cands, scr, R):
                w.writerow([s, s < 0] + [float(U[i]) for i in t] + [m, r.std(ddof=1)])
        print(f"screening: {len(cands)} x {args.screen_eps} episodes in {screen_s:.1f}s; "
              f"best diag={scr[:len(diag)].max():.2f}  best non-diag={scr[len(diag):].max():.2f}", flush=True)

        # 2. confirmation on fresh seeds
        nd_idx = len(diag) + np.argsort(-scr[len(diag):], kind="stable")[:args.top]
        d_idx = np.argsort(-scr[:len(diag)], kind="stable")[:2]
        conf_idx = list(d_idx) + list(nd_idx)
        Mc = np.vstack([M[i] for i in conf_idx] + [np.full(n, w0)])
        Rc = evaluate(srv, Mc, args.confirm_eps, seeds.tune_seed(args.rep, 1, args.seed_set), col)
        conf = Rc.mean(axis=1)
        conf_m0 = float(conf[-1])
        best_c = int(np.argmax(conf[:-1]))
        best_d = int(np.argmax(conf[:len(d_idx)]))
        i_m4, i_d = conf_idx[best_c], conf_idx[best_d]

        def label(i):
            s, t = cands[i]
            return {"grouping": int(s), "diagonal": s < 0, "tuple": [float(U[j]) for j in t],
                    "levels": [int(round(U[j] / delta)) for j in t] if delta else None,
                    "screen_mean": float(scr[i])}

        confirm_rows = [{**label(i), "confirm_mean": float(conf[r])} for r, i in enumerate(conf_idx)]
        for row in confirm_rows:
            who = "diag " if row["diagonal"] else "g%d   " % row["grouping"]
            print(f"  confirm  {who} "
                  f"u={row['tuple']}  screen={row['screen_mean']:9.2f}  confirm={row['confirm_mean']:9.2f}")
        print(f"  confirm  M0       u=[{w0}]  confirm={conf_m0:9.2f}")

        # 3. hold-out (paired)
        names = ["M0", "M4", "best_diag"]
        H = srv.per_synapse(np.vstack([np.full(n, w0), M[i_m4], M[i_d]]), args.hold_eps, seeds.hold_seed(args.seed_set))[col]
        rows = dict(zip(names, H))
        hold = {k: {"mean": float(v.mean()), "std": float(v.std(ddof=1))} for k, v in rows.items()}
        for a, b in (("M4", "M0"), ("M4", "best_diag"), ("best_diag", "M0")):
            hold[f"{a}_vs_{b}"] = paired_summary(rows[a], rows[b])

        s_m4 = cands[i_m4][0]
        g_m4 = groupings[s_m4] if s_m4 >= 0 else g0
        meta = {"task": args.task, "net_seed": args.net_seed, "net": reg["net"], "override": reg.get("override"), "shared_weight": w0,
                "method": "M4" if args.grid == "wann" else "M4-HW", "rep": args.rep}
        conns_out = [{"src": int(a), "dst": int(b), "excitatory": bool(e), "group": int(g), "magnitude": float(m)}
                     for (a, b, e), g, m in zip(srv.conns, g_m4, M[i_m4])]
        (out / "weights_m4.json").write_text(json.dumps({**meta, "selected": label(i_m4), "delta": delta,
                                                          "connections": conns_out}, indent=1))
        (out / "groupings.json").write_text(json.dumps([g.tolist() for g in groupings]))
        summary = {
            **meta, "args": vars(args), "n_conn": n, "U": U.tolist(), "delta": delta,
            "n_candidates": len(cands), "selected_m4": label(i_m4), "selected_best_diag": label(i_d),
            "confirm": confirm_rows, "confirm_m0": conf_m0, "holdout": hold,
            "episodes": {"screen": len(cands) * args.screen_eps, "confirm": len(Mc) * args.confirm_eps,
                         "tune": len(cands) * args.screen_eps + len(Mc) * args.confirm_eps,
                         "confirm_eps_per_network": args.confirm_eps, "hold": 3 * args.hold_eps,
                         "budget": args.budget},
            "wall_seconds_screen": screen_s, "wall_seconds_total": time.perf_counter() - t_start,
            "server_threads": srv.threads, "server_episodes_per_second": srv.episodes_per_second(),
        }
        np.savez(out / "holdout_returns.npz", **{k: np.asarray(v, dtype=float) for k, v in rows.items()})
        (out / "summary.json").write_text(json.dumps(summary, indent=1))

    sel = summary["selected_m4"]
    print(f"\nM4 selected: {'diagonal (no grouping gain)' if sel['diagonal'] else 'grouping ' + str(sel['grouping'])} "
          f"u={sel['tuple']}{' levels=' + str(sel['levels']) if sel['levels'] else ''}")
    print(f"held-out ({args.hold_eps} episodes, {args.reward} reward):")
    for k in names:
        print(f"  {k:9s} mean={hold[k]['mean']:9.2f}  sd={hold[k]['std']:8.2f}")
    for k in ("M4_vs_M0", "M4_vs_best_diag", "best_diag_vs_M0"):
        s = hold[k]
        print(f"  {k:16s} diff={s['mean_diff']:+8.2f}  95% CI [{s['ci95'][0]:+.2f}, {s['ci95'][1]:+.2f}]")
    ep = summary["episodes"]
    print(f"episodes: screen {ep['screen']}, confirm {ep['confirm']}, hold {ep['hold']}; "
          f"{summary['wall_seconds_total']:.1f}s total; results in {out}")


if __name__ == "__main__":
    main()
