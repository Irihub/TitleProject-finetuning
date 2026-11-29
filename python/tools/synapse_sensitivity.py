#!/usr/bin/env python3
"""Which synapses can change the episodes at all? (diagnostic, not a method)

For each synapse i, the network is evaluated with only that synapse's magnitude changed
(x0 = removed, x0.5, x2, x4 of the shared weight) on the same pilot seeds as the unchanged
network (M0). A synapse is "inert" if no change gives a single different episode return.

Also prints the graph structure (sources/targets of every synapse, which neurons are
inputs/outputs according to the server info), and optionally compares weight files:
which synapses differ between them, and whether those differences fall on inert synapses.

  python3 python/tools/synapse_sensitivity.py --task car --eps 30
  python3 python/tools/synapse_sensitivity.py --task car --compare results_pilot/m3/car/cmaes_rep0-bestval_3b_rep0/levels_rtn.json \
      results_pilot/m3/car/slres_paired_rep0-bestval_3b_rep0/levels_rtn.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from ftlib import seeds  # noqa: E402
from ftlib.evaluator import EvalServer  # noqa: E402

FT_ROOT = Path(__file__).resolve().parents[2]


def mags_from_file(p: Path, conns) -> np.ndarray:
    d = json.loads(p.read_text())
    m = []
    for c in d["connections"]:
        if "magnitude" in c:
            m.append(float(c["magnitude"]))
        else:
            m.append(float(c["level"]) * float(d["delta"]))
    return np.array(m)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task", default="car")
    ap.add_argument("--eps", type=int, default=30)
    ap.add_argument("--factors", default="0,0.5,2,4")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--compare", nargs="*", default=[], help="weight/level json files (relative to finetuning/)")
    a = ap.parse_args()
    facs = [float(f) for f in a.factors.split(",")]
    seed = seeds.tune_seed(9, 0, pilot=True)

    with EvalServer.from_registry(a.task, threads=a.threads) as srv:
        info = {k: v for k, v in srv.info.items() if k != "conns"}
        print("server info:", json.dumps(info)[:600])
        n, w0, C = srv.n_conn, float(srv.shared_weight), srv.conns
        srcs, dsts = set(C[:, 0]), set(C[:, 1])
        print(f"\n{n} synapses, w0={w0}; neurons that only send: {sorted(srcs - dsts)}; "
              f"only receive: {sorted(dsts - srcs)}")

        base = np.full(n, w0)
        cands = [base]
        for i in range(n):
            for f in facs:
                m = base.copy()
                m[i] = w0 * f
                cands.append(m)
        R = srv.per_synapse(np.vstack(cands), a.eps, seed)[1]
        r0 = R[0]
        print(f"\nM0 on {a.eps} pilot episodes: mean {r0.mean():.2f}")
        print(f"{'syn':>3} {'src':>4} {'dst':>4} {'exc':>3} | " +
              " | ".join(f"x{f:g}: n_diff  dmean" for f in facs))
        inert = []
        k = 1
        for i in range(n):
            cells, any_diff = [], False
            for f in facs:
                r = R[k]
                k += 1
                nd = int(np.sum(r != r0))
                any_diff |= nd > 0
                cells.append(f"{nd:>8d} {r.mean() - r0.mean():+8.1f}")
            if not any_diff:
                inert.append(i)
            s, d, e = C[i]
            print(f"{i:>3} {s:>4} {d:>4} {e:>3} | " + " | ".join(cells) + ("   INERT" if not any_diff else ""))
        live = [i for i in range(n) if i not in inert]
        print(f"\ninert synapses ({len(inert)}/{n}): {inert}")
        print(f"live synapses ({len(live)}/{n}): {live}")

        if a.compare:
            M = [mags_from_file(FT_ROOT / p, C) for p in a.compare]
            for p, m in zip(a.compare, M):
                print(f"\n{p}\n  live-synapse magnitudes: {np.round(m[live], 4).tolist()}")
            if len(M) >= 2:
                diff = np.where(~np.isclose(M[0], M[1]))[0]
                print(f"\nsynapses that differ between the first two files: {len(diff)}; "
                      f"of them live: {[i for i in diff if i in live]}")
                Rc = srv.per_synapse(np.vstack(M), a.eps, seed)[1]
                print("per-episode identical returns between the first two:", bool(np.array_equal(Rc[0], Rc[1])))
            # same files with every inert synapse set back to w0: does anything change?
            for p, m in zip(a.compare, M):
                mm = m.copy()
                mm[inert] = w0
                Rr = srv.per_synapse(np.vstack([m, mm]), a.eps, seed)[1]
                print(f"{Path(p).parent.name}: inert synapses reset to w0 -> identical episodes: "
                      f"{bool(np.array_equal(Rr[0], Rr[1]))}")


if __name__ == "__main__":
    main()
