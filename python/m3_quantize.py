#!/usr/bin/env python3
"""M3: behaviour-matching quantization (adaptive rounding), stage B.

M3 is a post-training quantizer. It takes a full-precision network (an M1
result, or M0) and chooses each synapse's hardware level so that the quantized
network BEHAVES like the full-precision one. It does not maximize reward.
Round-to-nearest (RTN) is the baseline quantizer it is compared against.

Steps:
  1. Record. Run the full-precision ("source") network for --calib-eps
     episodes on calibration seeds (one block per --rep) and store every env
     step's network input, output spikes and action. All configs reset the
     network between env steps, so each step is replayed independently on the
     SAME state (open-loop, as in PTQ calibration).
  2. Grid. b-bit levels {0..2^b-1} * delta. --scale auto picks delta with a 1-D
     search: RTN at each candidate delta, keeping the one whose behaviour is
     closest to the source.
  3. RTN = round-to-nearest at that delta. This is the baseline.
  4. M3 = greedy best-improvement coordinate search over per-synapse rounding,
     starting from RTN. Each round evaluates every single-synapse move and
     applies the best one, until no move improves the objective.
       --moves adaround   each synapse chooses floor or ceil (AdaRound's space)
       --moves pm1        each synapse may move +-1 level from its current level
     The objective is lexicographic:
       (primary, spike distance)
     The primary term is the number of steps whose action differs (discrete
     tasks) or the summed |action difference| (continuous: car). The spike
     distance is |spike count diff| + |first-spike time diff| over the outputs,
     which breaks ties on plateaus. It is deterministic, so no repeated episodes
     are needed.
  5. Report.
     - Behaviour on a separate fixed validation recording (does the match
       generalize?).
     - Episode return on the held-out seeds shared with M1, paired:
       source, RTN, M3 and M0.

Examples (from finetuning/):
  python3 python/m3_quantize.py --task disc_mc --source results/m1/disc_mc/cmaes_rep0/weights_bestval.json --rep 0
  python3 python/m3_quantize.py --task car --source "results/m1/car/cmaes_rep{rep}/weights_bestval.json" --rep 3
  python3 python/m3_quantize.py --task car --source m0 --scale 1.142857   # M0 at the old exporter scale 8/7

Outputs in results/m3/<task>/<source-tag>_<bits>b_rep<rep>/:
  summary.json, trace.csv (one row per accepted move), levels_rtn.json, levels_m3.json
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
from ftlib.evaluator import FT_ROOT, EvalServer, resolve_network  # noqa: E402
from ftlib.stats import paired_summary                              # noqa: E402

SLOT_CALIB, SLOT_VALID = 0, 1


def source_tag(src: str) -> str:
    if src == "m0":
        return "m0"
    p = Path(src)
    return f"{p.parent.name}-{p.stem.replace('weights_', '')}"


class Objective:
    """Behaviour mismatch -> a comparable key (primary, spike distance)."""

    def __init__(self, srv: EvalServer, slot: int, action_kind: str):
        self.srv, self.slot = srv, slot
        self.primary_col = 1 if action_kind == "discrete" else 2     # act_mismatch | act_l1
        self.calls = 0
        self.candidates = 0

    def raw(self, mags: np.ndarray) -> np.ndarray:
        self.calls += 1
        self.candidates += len(np.atleast_2d(mags))
        return self.srv.behaviour(self.slot, mags)

    def keys(self, bm: np.ndarray) -> list[tuple[float, float]]:
        return [(float(r[self.primary_col]), float(r[3] + r[4])) for r in bm]


def describe(bm_row: np.ndarray) -> dict:
    n = bm_row[0]
    return {"n_steps": int(n), "action_mismatch_frac": float(bm_row[1] / n),
            "action_l1_per_step": float(bm_row[2] / n), "count_l1_per_step": float(bm_row[3] / n),
            "first_l1_per_step": float(bm_row[4] / n)}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", required=True, choices=["car", "disc_mc", "acrobot"])
    ap.add_argument("--source", required=True,
                    help="'m0' or a weights_*.json from M1; '{rep}' is replaced by --rep")
    ap.add_argument("--rep", type=int, default=0, help="repetition: selects the calibration-seed block")
    ap.add_argument("--bits", type=int, default=3, help="magnitude bits (ODIN: 3, levels 0..7)")
    ap.add_argument("--scale", default="auto",
                    help="'auto' (1-D search), 'l0:K' (delta = w_shared/K) or a number (delta)")
    ap.add_argument("--moves", default="adaround", choices=["adaround", "pm1"])
    ap.add_argument("--calib-eps", type=int, default=10)
    ap.add_argument("--val-eps", type=int, default=30, help="episodes of the fixed behaviour-validation recording")
    ap.add_argument("--hold-eps", type=int, default=100)
    ap.add_argument("--pilot", action="store_true", help="use the pilot hold-out seed range")
    ap.add_argument("--seed-set", default=None, choices=["final", "pilot", "optuna"],
                    help="episode-seed ranges (ftlib/seeds.py); default final, or pilot with --pilot")
    ap.add_argument("--net-seed", type=int, default=None,
                    help="WANN seed of the network within the selected rank (configs/networks.json); "
                         "default: the single network of the registry")
    ap.add_argument("--max-rounds", type=int, default=1000)
    ap.add_argument("--reward", default="original", choices=["original", "shaped"])
    ap.add_argument("--threads", type=int, default=None)
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    args.seed_set = seeds.resolve_args(args)

    src = args.source.replace("{rep}", str(args.rep))
    tag = source_tag(src)
    out = Path(args.out) if args.out else FT_ROOT / "results" / "m3" / args.task / (f"net{args.net_seed:02d}" if args.net_seed is not None else "") / f"{tag}_{args.bits}b_rep{args.rep}"
    out.mkdir(parents=True, exist_ok=True)
    reg = resolve_network(args.task, args.net_seed)
    col = 1 if args.reward == "original" else 0
    t_start = time.perf_counter()

    with EvalServer.from_registry(args.task, threads=args.threads, net_seed=args.net_seed) as srv:
        n, w0, kind = srv.n_conn, float(srv.shared_weight), srv.info["action_kind"]
        m_src = np.full(n, w0) if src == "m0" else quant.load_weights_json(src, srv.conns)
        m_m0 = np.full(n, w0)
        top = quant.n_levels(args.bits) - 1
        print(f"[M3] task={args.task} source={src} n_conn={n} w0={w0} bits={args.bits} "
              f"action={kind} threads={srv.threads}", flush=True)

        # 1. record the source network's behaviour
        rc = srv.record(SLOT_CALIB, m_src, args.calib_eps, seeds.calib_seed(args.rep, args.seed_set))
        rv = srv.record(SLOT_VALID, m_src, args.val_eps, seeds.valid_seed())
        print(f"calibration: {rc['n_steps']} steps from {args.calib_eps} episodes "
              f"(source return {rc['orig' if col else 'shaped'].mean():.2f}); "
              f"validation: {rv['n_steps']} steps from {args.val_eps} episodes", flush=True)
        obj = Objective(srv, SLOT_CALIB, kind)

        # 2. grid step
        scale_scan = None
        if args.scale == "auto":
            deltas = quant.candidate_deltas(m_src, w0, args.bits)
            bm = obj.raw(np.vstack([quant.to_mags(quant.rtn(m_src, d, args.bits), d) for d in deltas]))
            keys = obj.keys(bm)
            best = min(range(len(deltas)), key=lambda i: keys[i])
            delta = float(deltas[best])
            scale_scan = [{"delta": float(d), "primary": k[0], "spike": k[1]} for d, k in zip(deltas, keys)]
            print(f"scale search: {len(deltas)} deltas in [{deltas.min():.4g}, {deltas.max():.4g}] "
                  f"-> delta={delta:.6g} (w0/delta={w0 / delta:.3f}, max|w|/delta={m_src.max() / delta:.3f})")
        elif args.scale == "max":
            delta = float(m_src.max()) / top
        elif args.scale.startswith("l0:"):
            delta = quant.delta_l0(w0, int(args.scale[3:]))
        else:
            delta = float(args.scale)

        # 3. RTN baseline
        lv_rtn = quant.rtn(m_src, delta, args.bits)
        clipped = int(np.sum(m_src / delta > top + 0.5))
        lo, hi = quant.floor_ceil(m_src, delta, args.bits)
        n_choice = int(np.sum(lo != hi))
        key_rtn = obj.keys(obj.raw(quant.to_mags(lv_rtn, delta)[None]))[0]
        print(f"RTN: key={key_rtn}  zero-level synapses={int(np.sum(lv_rtn == 0))}  clipped at top={clipped}  "
              f"synapses with a floor/ceil choice={n_choice}", flush=True)

        # 4. greedy coordinate search
        lv = lv_rtn.copy()
        key = key_rtn
        trace_f = open(out / "trace.csv", "w", newline="")
        trace = csv.writer(trace_f)
        trace.writerow(["round", "candidates", "primary", "spike", "synapse", "from_level", "to_level", "wall_s"])
        trace.writerow([0, 1, key[0], key[1], "", "", "", round(time.perf_counter() - t_start, 3)])
        rounds = 0
        for rounds in range(1, args.max_rounds + 1):
            moves = []
            for i in range(n):
                if args.moves == "adaround":
                    alt = hi[i] if lv[i] == lo[i] else lo[i]
                    if alt != lv[i]:
                        moves.append((i, alt))
                else:
                    moves += [(i, lv[i] + d) for d in (-1, 1) if 0 <= lv[i] + d <= top]
            if not moves:
                break
            cand = np.repeat(lv[None], len(moves), axis=0)
            for r, (i, l) in enumerate(moves):
                cand[r, i] = l
            ks = obj.keys(obj.raw(quant.to_mags(cand, delta)))
            b = min(range(len(moves)), key=lambda r: ks[r])
            if not ks[b] < key:
                break
            i, l = moves[b]
            trace.writerow([rounds, len(moves), ks[b][0], ks[b][1], i, int(lv[i]), int(l),
                            round(time.perf_counter() - t_start, 3)])
            trace_f.flush()
            print(f"round {rounds:3d}: synapse {i:3d} level {lv[i]} -> {l}  key={ks[b]}  "
                  f"({len(moves)} moves)", flush=True)
            lv[i] = l
            key = ks[b]
        trace_f.close()
        lv_m3 = lv
        search_s = time.perf_counter() - t_start

        # 5. report: behaviour on calibration and validation, then held-out returns
        # RTN_max: textbook RTN (delta = max|w|/(L-1), no clipping), for reference.
        d_max = float(m_src.max()) / top
        mags = {"source": m_src, "RTN_max": quant.to_mags(quant.rtn(m_src, d_max, args.bits), d_max),
                "RTN": quant.to_mags(lv_rtn, delta), "M3": quant.to_mags(lv_m3, delta), "M0": m_m0}
        names = list(mags)
        stack = np.vstack([mags[k] for k in names])
        beh = {}
        for slot, label in ((SLOT_CALIB, "calibration"), (SLOT_VALID, "validation")):
            bm = srv.behaviour(slot, stack)
            beh[label] = {k: describe(bm[j]) for j, k in enumerate(names)}
        H = srv.per_synapse(stack, args.hold_eps, seeds.hold_seed(args.seed_set))[col]
        rows = {k: H[j] for j, k in enumerate(names)}
        hold = {k: {"mean": float(v.mean()), "std": float(v.std(ddof=1))} for k, v in rows.items()}
        for a, b in (("M3", "RTN"), ("RTN", "RTN_max"), ("RTN_max", "source"), ("RTN", "source"),
                     ("M3", "source"), ("RTN", "M0"), ("M3", "M0"), ("source", "M0")):
            hold[f"{a}_vs_{b}"] = paired_summary(rows[a], rows[b])

        meta = {"task": args.task, "net_seed": args.net_seed, "net": reg["net"], "override": reg.get("override"), "shared_weight": w0,
                "method": "M3", "source": src, "rep": args.rep}
        quant.save_levels_json(out / "levels_rtn.json", srv.conns, lv_rtn, delta, args.bits, {**meta, "which": "RTN"})
        quant.save_levels_json(out / "levels_m3.json", srv.conns, lv_m3, delta, args.bits, {**meta, "which": "M3"})
        summary = {
            **meta, "args": vars(args), "n_conn": n, "action_kind": kind, "delta": delta, "delta_rtn_max": d_max,
            "w0_over_delta": w0 / delta, "levels_changed_vs_rtn": int(np.sum(lv_m3 != lv_rtn)),
            "synapses_with_choice": n_choice, "clipped_at_top": clipped, "rounds": rounds,
            "objective": {"rtn": key_rtn, "m3": key}, "behaviour": beh, "holdout": hold,
            "calib_steps": rc["n_steps"], "valid_steps": rv["n_steps"],
            "bm_requests": obj.calls, "bm_candidates": obj.candidates,
            "bm_steps_replayed": srv.stats.bm_steps, "bm_seconds": srv.stats.bm_seconds,
            "wall_seconds_search": search_s, "wall_seconds_total": time.perf_counter() - t_start,
            "server_threads": srv.threads, "scale_scan": scale_scan,
        }
        np.savez(out / "holdout_returns.npz", **{k: np.asarray(v, dtype=float) for k, v in rows.items()})
        (out / "summary.json").write_text(json.dumps(summary, indent=1))

    print(f"\nM3 changed {summary['levels_changed_vs_rtn']} of {n} levels vs RTN in {rounds} rounds "
          f"({obj.candidates} candidate replays, {search_s:.1f}s)")
    print("behaviour (action mismatch fraction | count L1 per step):")
    for label in ("calibration", "validation"):
        print(f"  {label:11s} " + "  ".join(f"{k}={beh[label][k]['action_mismatch_frac']:.3f}|"
                                            f"{beh[label][k]['count_l1_per_step']:.2f}" for k in names))
    print(f"held-out ({args.hold_eps} episodes, {args.reward} reward):")
    for k in names:
        print(f"  {k:7s} mean={hold[k]['mean']:9.2f}  sd={hold[k]['std']:8.2f}")
    for k in ("M3_vs_RTN", "RTN_vs_RTN_max", "RTN_vs_source", "M3_vs_source", "M3_vs_M0"):
        s = hold[k]
        print(f"  {k:15s} diff={s['mean_diff']:+8.2f}  95% CI [{s['ci95'][0]:+.2f}, {s['ci95'][1]:+.2f}]")
    print(f"results in {out}")


if __name__ == "__main__":
    main()
