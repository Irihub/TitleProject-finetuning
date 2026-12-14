#!/usr/bin/env python3
"""Tables and figures for one results root, with the statistics of the proposal (Evaluación de la solución).

Inputs (any mix):
  <results>/m{1,2,3,4}/<task>/<run>/summary.json            single network (pilots)
  <results>/m{1,2,3,4}/<task>/net<SS>/<run>/summary.json     run_batch.py --net-seeds (definitive runs)
  --optuna: <results>/<study>/best.json -> runs/<hash>/net<SS>_rep<r>/   (the best trial of every study)
Each run also has holdout_returns.npz (per-episode returns on the fixed hold-out seeds) and trace.csv.

Statistical design (network x repetition). Repetitions are nested in networks, so the UNIT OF ANALYSIS
IS THE NETWORK: a method's value on a network is the mean, over its repetitions, of the mean hold-out
return; all methods run on the same networks, so comparisons are paired by network. Per block
(task x stage/hardware) the treatments are the baselines (M0 = original shared weight; on hardware also
the best uniform level) and the primary methods. Then:
  1. Friedman test, networks as blocks (Monte Carlo permutation p, exact under H0 for any n).
  2. If Friedman p < alpha: every pair, exact two-sided Wilcoxon signed-rank on the per-network
     differences, Holm correction over the pairs of the block. "Sig." = Holm-rejected AND Friedman p < alpha.
  3. Every difference gets a 95 % CI by hierarchical bootstrap (networks, then repetitions inside each
     network; Davison & Hinkley 1997), --n-boot replicates. Pairs from the same runs (M2 vs best uniform
     level, RTN vs M3) resample their repetitions jointly.
  4. Non-significant pairs: TOST equivalence (Schuirmann 1987), two one-sided exact Wilcoxon tests on the
     per-network differences divided by |M0| of that network, margin --margin (default 2.5 %).
  5. Conclusion per block: best = highest mean among the methods; hypothesis part 1 = some method is
     significantly better than every baseline; part 2 = some pair of methods differs significantly.
     Recommended = among the methods that beat every baseline and are equivalent to the best of them
     (or are that best), the one with the lowest cost in episodes to converge.
Cost in episodes to converge: M1/M2 = tuning episodes when the best-validation checkpoint was found;
M4 grid = screening + confirmation episodes; M4-CatCMA = as M1/M2; RTN = cost of its M1 source; M3 = that + its calibration and
validation episodes; best uniform level = levels x validation episodes; M0 = 0.
Secondary checkpoints (M1/M2 final, RTN with max scale, best shared weight of the M4 grid) are described
but not tested. With a single network the tests need >= 2 networks and only descriptions are given.

Outputs in <out> (default <results>/report/):
  report.md                 all tables, in Markdown
  conclusions.csv           one row per block: Friedman, hypothesis parts, best and recommended method
  holdout.csv               one row per treatment and block: means, between/within-network SD, diff vs M0
  pairwise.csv              every pair of a block: diff, CI, Wilcoxon p, Holm p, Sig., TOST p, equivalent
  per_network.csv           per network and treatment: repetitions, mean, M0
  timing.csv                one row per run: measured cost and estimated cost of the full protocol
  fig_holdout_<task>        forest plot: diff vs M0 with hierarchical 95 % CI, dots = networks
  fig_convergence_<task>    validation gain vs M0 along the tuning budget (M1, M2; median and runs)
  fig_sigma                 M1 step size along the budget (the SLR-ES collapse check)
  fig_timing                estimated hours of the full protocol, per configuration and task

  python3 python/report.py --results results_pilot
  python3 python/report.py --results results --full-reps 10 --full-nets 11
  python3 python/report.py --results results_optuna --optuna --out results_optuna/report
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import Counter, defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
FT_ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from ftlib.stats import friedman, hier_boot_diff, holm, tost_wilcoxon, wilcoxon_exact  # noqa: E402

TASKS = ["car", "disc_mc", "acrobot"]
TASK_LABEL = {"car": "Racing car", "disc_mc": "Mountain Car", "acrobot": "Acrobot"}
BITS_TARGET = {3: "odin", 4: "spinnaker2"}
BLOCKS = ["A", "odin", "spinnaker2"]
BLOCK_LABEL = {"A": "Stage A (full precision)", "odin": "Stage B: ODIN (levels 0..7)",
               "spinnaker2": "Stage B: SpiNNaker 2 (levels 0..15)"}
BASE, METH, SEC = "baseline", "method", "secondary"
M0_LABEL = "M0 (original shared weight)"
UNIFORM_LABEL = "Best uniform level"

# Reference palette (dataviz skill, light mode). Colour follows the entity, never its rank.
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#fcfcfb"
FAMILY_COLOR = {"Baseline": "#8a8984", "M1": "#2a78d6", "RTN": "#eb6834", "M3": "#1baf7a",
                "M2": "#6250d6", "M4": "#e87ba4"}
ENGINE_COLOR = {"cmaes": "#2a78d6", "slres": "#eb6834", "slres_paired": "#1baf7a",
                "cmawm": "#6250d6", "oneplus": "#e87ba4", "cat": "#eb6834"}

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "axes.titlecolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 9, "axes.titlesize": 10, "legend.frameon": False, "legend.fontsize": 8,
    "lines.linewidth": 1.6,
})


# ---------------------------------------------------------------------------- loading
def find_run_dirs(res: Path, optuna: bool) -> list[Path]:
    if optuna:
        dirs = []
        for bj in sorted(res.glob("*/best.json")):
            rd = json.loads(bj.read_text()).get("runs_dir")
            if rd:
                dirs += sorted(p.parent for p in (bj.parent / "runs" / Path(rd).name).glob("*/summary.json"))
        return dirs
    found = {p.parent for pat in ("m[1-4]/*/*/summary.json", "m[1-4]/*/net*/*/summary.json")
             for p in res.glob(pat)}
    return sorted(found)


def read_trace(p: Path):
    if not p.exists():
        return None
    with open(p) as f:
        rows = list(csv.DictReader(f))
    return rows or None


def m3_source_engine(s: dict, name: str) -> str:
    src = str(s.get("args", {}).get("source", s.get("source", "")))
    for pat in (r"/m1_(.+?)_(?:car|disc_mc|acrobot)/", r"/m1/[^/]+/(?:net\d+/)?([^/]+?)_rep\d+/"):
        m = re.search(pat, src)
        if m:
            eng = m.group(1)
            break
    else:
        m = re.match(r"(.+?)_rep\d+-", name)
        eng = m.group(1) if m else name
    return eng + (" final" if "weights_final" in src else "")


def converge_episodes(r) -> float | None:
    """Tuning episodes spent when the best-validation checkpoint was found (M1, M2)."""
    s = r["s"]
    gen = (s.get("best_val") or {}).get("gen")
    tr = read_trace(r["dir"] / "trace.csv")
    if gen is not None and tr:
        rows = [x for x in tr if int(x["gen"]) <= int(gen)]
        if rows:
            return float(rows[-1]["tune_episodes"])
    return float(s["tune_episodes"]) if "tune_episodes" in s else None


def load_runs(dirs: list[Path]) -> list[dict]:
    runs = []
    for d in dirs:
        s = json.loads((d / "summary.json").read_text())
        args = s.get("args", {})
        meth = {"M1": "m1", "M2": "m2", "M3": "m3", "M4": "m4", "M4-HW": "m4"}.get(s.get("method"))
        if meth is None:
            meth = next((p for p in d.parts if re.fullmatch(r"m[1-4]", p)), None)
        task = s.get("task") or args.get("task")
        net = s.get("net_seed", args.get("net_seed"))
        if net is None:
            m = re.search(r"net(\d+)", d.as_posix())
            net = int(m.group(1)) if m else 0
        npz = d / "holdout_returns.npz"
        H = {k: v for k, v in np.load(npz).items()} if npz.exists() else None
        r = {"dir": d, "method": meth, "task": task, "net": int(net), "rep": int(s.get("rep", args.get("rep", 0))),
             "name": d.name, "s": s, "H": H}
        if meth == "m1":
            r.update(block="A", variant=args.get("engine", s.get("engine")))
        elif meth == "m2":
            r.update(block=BITS_TARGET.get(args["bits"], f"{args['bits']}b"), variant=args["engine"])
        elif meth == "m3":
            r.update(block=BITS_TARGET.get(args["bits"], f"{args['bits']}b"), variant=m3_source_engine(s, d.name))
        else:
            hw = args.get("grid") == "hw"
            cat = s.get("engine") == "catcma"                  # M4-CatCMA (m4_catcma.py)
            r.update(block=BITS_TARGET.get(args["bits"], f"{args['bits']}b") if hw else "A",
                     variant=("catcma_hw" if hw else "catcma") if cat else args.get("grid"))
        runs.append(r)
    # cost in episodes to converge (see the module docstring)
    m1cost = {}
    for r in runs:
        s, args = r["s"], r["s"].get("args", {})
        if r["method"] in ("m1", "m2") or str(r.get("variant", "")).startswith("catcma"):
            r["cost"] = converge_episodes(r)
            if r["method"] == "m1":
                m1cost[(r["task"], r["net"], r["rep"], r["variant"])] = r["cost"]
            n_lv = len(s.get("uniform_val_means") or [])
            r["cost_uniform"] = n_lv * args.get("val_eps", 0) if n_lv else None
        elif r["method"] == "m4":
            ep = s.get("episodes", {})
            r["cost"] = float(ep.get("screen", 0) + ep.get("confirm", 0)) if ep else None
    for r in runs:
        if r["method"] == "m3":
            args = r["s"].get("args", {})
            src = m1cost.get((r["task"], r["net"], r["rep"], r["variant"].replace(" final", "")))
            r["cost_rtn"] = src
            r["cost"] = None if src is None else src + args.get("calib_eps", 0) + args.get("val_eps", 0)
    return runs


def holdout_entries(runs):
    """E[(task, block, label, family, role)][(net, rep)] = (mean hold-out return, run id, cost);
    m0[(task, net)] = per-episode returns of the original network."""
    E = defaultdict(dict)
    m0 = {}
    for r in runs:
        H, t, b, v = r["H"], r["task"], r["block"], r["variant"]
        if H is None:
            continue
        ref = H.get("M0_shared", H.get("M0"))
        if ref is not None:
            key = (t, r["net"])
            if key in m0 and len(m0[key]) == len(ref) and not np.allclose(m0[key], ref):
                print(f"WARNING: M0 hold-out returns differ between runs of {t} net {r['net']} ({r['dir']})")
            if key not in m0 or len(ref) > len(m0[key]):
                m0[key] = ref
        rid = str(r["dir"])

        def add(label, family, k, role=METH, cost=None):
            if k in H:
                E[(t, b, label, family, role)].setdefault((r["net"], r["rep"]), (float(np.mean(H[k])), rid, cost))

        if r["method"] == "m1":
            add(f"M1 {v} (best-val)", "M1", "M1_bestval", cost=r["cost"])
            add(f"M1 {v} (final)", "M1", "M1_final", SEC, r["s"].get("tune_episodes"))
        elif r["method"] == "m2":
            add(f"M2 {v} (best-val)", "M2", "M2_bestval", cost=r["cost"])
            add(f"M2 {v} (final)", "M2", "M2_final", SEC, r["s"].get("tune_episodes"))
            add(UNIFORM_LABEL, "Baseline", "best_uniform", BASE, r.get("cost_uniform"))
        elif r["method"] == "m3":
            add(f"RTN of M1 {v}", "RTN", "RTN", cost=r.get("cost_rtn"))
            add(f"M3 of M1 {v}", "M3", "M3", cost=r["cost"])
            add(f"RTN (max scale) of M1 {v}", "RTN", "RTN_max", SEC, r.get("cost_rtn"))
        elif r["variant"] in ("catcma", "catcma_hw"):
            nm = "M4-HW CatCMA" if r["variant"] == "catcma_hw" else "M4 CatCMA"
            add(f"{nm} (best-val)", "M4", "M4_bestval", cost=r["cost"])
            add(f"{nm} (final)", "M4", "M4_final", SEC, r["s"].get("tune_episodes"))
            add("Best uniform level (M4 CatCMA)" if r["variant"] == "catcma_hw" else "Best shared weight (M4 CatCMA)",
                "Baseline", "best_uniform", SEC, r.get("cost_uniform"))
        elif r["variant"] == "hw":
            step = r["s"].get("args", {}).get("level_step", 1)
            add("M4-HW" + (f" (every {step}nd level)" if step == 2 else f" (every {step}th level)" if step > 2 else ""),
                "M4", "M4", cost=r["cost"])
            add("Best uniform level (M4-HW grid)", "Baseline", "best_diag", SEC, r["cost"])
        else:
            add("M4 (wann grid)", "M4", "M4", cost=r["cost"])
            add("Best shared weight (wann grid)", "Baseline", "best_diag", SEC, r["cost"])
    return E, m0


# ---------------------------------------------------------------------------- statistics
FAM_ORDER = list(FAMILY_COLOR)


def treatments(E, m0, task, block):
    """All treatments of a block, baselines first. data: {net: {rep: (mean, run id, cost)}}."""
    out = []
    keys = [k for k in E if k[0] == task and k[1] == block]
    if not keys:
        return out
    nets_m0 = {n for (t, n) in m0 if t == task}
    out.append({"label": M0_LABEL, "family": "Baseline", "role": BASE,
                "data": {n: {-1: (float(np.mean(m0[(task, n)])), "M0", 0.0)} for n in sorted(nets_m0)}})
    role_rank = {BASE: 0, METH: 1, SEC: 2}
    for k in sorted(keys, key=lambda k: (role_rank[k[4]], FAM_ORDER.index(k[3]), k[2])):
        data = defaultdict(dict)
        for (n, rep), v in E[k].items():
            data[n][rep] = v
        out.append({"label": k[2], "family": k[3], "role": k[4], "data": dict(data)})
    return out


def net_mean(tr, n):
    return float(np.mean([v[0] for v in tr["data"][n].values()]))


def boot_groups(ta, tb, nets):
    G = []
    for n in nets:
        A, B = ta["data"][n], tb["data"][n]
        ra, rb = sorted(A), sorted(B)
        paired = ra == rb and all(A[r][1] == B[r][1] for r in ra)
        G.append((np.array([A[r][0] for r in ra]), np.array([B[r][0] for r in rb]), paired))
    return G


def analyse_block(task, block, T, m0, a):
    tested = [t for t in T if t["role"] != SEC]
    nets = sorted(set.intersection(*(set(t["data"]) for t in tested)))
    m0n = {n: float(np.mean(m0[(task, n)])) for n in nets}
    out = {"task": task, "block": block, "nets": nets, "n_nets": len(nets), "rows": [], "pairs": []}
    # Friedman over the tested treatments
    X = np.array([[net_mean(t, n) for t in tested] for n in nets]) if nets else np.zeros((0, len(tested)))
    fr = friedman(X, n_perm=a.n_perm) if len(nets) >= 2 else {"stat": None, "p": None, "p_chi2": None}
    out["friedman"] = fr
    gate = fr.get("p") is not None and fr["p"] < a.alpha
    out["gate"] = gate
    ranks = fr.get("mean_ranks") or [None] * len(tested)
    # one row per treatment (tested and secondary), with diff vs M0
    for t in T:
        tn = [n for n in nets if n in t["data"]]
        reps = [len(t["data"][n]) for n in tn]
        within = [np.std([v[0] for v in t["data"][n].values()], ddof=1) for n in tn if len(t["data"][n]) > 1]
        costs = [v[2] for n in tn for v in t["data"][n].values() if v[2] is not None]
        means = [net_mean(t, n) for n in tn]
        row = {"task": task, "block": block, "label": t["label"], "family": t["family"], "role": t["role"],
               "n_nets": len(tn), "reps_min": min(reps) if reps else 0, "reps_max": max(reps) if reps else 0,
               "mean": float(np.mean(means)) if means else None,
               "sd_between": float(np.std(means, ddof=1)) if len(means) > 1 else None,
               "sd_within": float(np.mean(within)) if within else None,
               "cost": float(np.mean(costs)) if costs else None,
               "mean_rank": ranks[tested.index(t)] if t in tested else None,
               "per_net_diff": {n: net_mean(t, n) - m0n[n] for n in tn}}
        if t["label"] != M0_LABEL and tn:
            hb = hier_boot_diff(boot_groups(t, T[0], tn), n_boot=a.n_boot)
            row["diff"] = hb["diff"]
            if len(tn) > 1 or max(reps) > 1:             # no CI from a single network with a single repetition
                row.update(ci_lo=hb["ci"][0], ci_hi=hb["ci"][1])
        out["rows"].append(row)
    # every pair of tested treatments: B = the earlier one (baselines come first), diff = A - B
    pairs = []
    for i, j in combinations(range(len(tested)), 2):
        tb, ta = tested[i], tested[j]
        d = X[:, j] - X[:, i] if nets else np.zeros(0)
        w = wilcoxon_exact(d) if len(nets) >= 2 else {"p": None, "min_p": None}
        hb = hier_boot_diff(boot_groups(ta, tb, nets), n_boot=a.n_boot) if nets else None
        pr = {"task": task, "block": block, "a": ta["label"], "b": tb["label"], "a_role": ta["role"],
              "b_role": tb["role"], "n_nets": len(nets), "diff": hb["diff"] if hb else None,
              "ci_lo": hb["ci"][0] if hb else None, "ci_hi": hb["ci"][1] if hb else None,
              "p": w["p"], "min_p": w["min_p"]}
        pairs.append(pr)
    adj, rej = holm([p["p"] for p in pairs], a.alpha)
    for pr, pa, rj in zip(pairs, adj, rej):
        pr.update(p_holm=pa, sig=bool(rj and gate))
        pr["tost_p"] = pr["equivalent"] = None
        if not pr["sig"] and len(nets) >= 2 and all(abs(m0n[n]) > 1e-12 for n in nets):
            ia, ib = [t["label"] for t in tested].index(pr["a"]), [t["label"] for t in tested].index(pr["b"])
            rel = (X[:, ia] - X[:, ib]) / np.array([abs(m0n[n]) for n in nets])
            tt = tost_wilcoxon(rel, a.margin, a.alpha)
            pr.update(tost_p=tt["p_tost"], equivalent=tt["equivalent"])
    out["pairs"] = pairs
    m = len([p for p in pairs if p["p"] is not None])
    out["m"] = m
    out["reachable"] = bool(len(nets) >= 2 and m and 2.0 / 2 ** len(nets) < a.alpha / m)
    out.update(conclude(out, tested))
    return out


def conclude(blk, tested):
    """Hypothesis parts, best and recommended method of a block (proposal: Evaluación, Conclusiones)."""
    P = {(p["a"], p["b"]): p for p in blk["pairs"]}
    P.update({(p["b"], p["a"]): {**p, "diff": None if p["diff"] is None else -p["diff"]} for p in blk["pairs"]})
    rows = {r["label"]: r for r in blk["rows"]}
    bases = [t["label"] for t in tested if t["role"] == BASE]
    meths = [t["label"] for t in tested if t["role"] == METH]
    if not meths or blk["n_nets"] < 2:
        return {"best": max(meths, key=lambda l: rows[l]["mean"] or -np.inf) if meths else None,
                "part1": None, "part2": None, "recommended": None,
                "verdict": "needs >= 2 networks" if meths else "no methods"}
    best = max(meths, key=lambda l: rows[l]["mean"])

    def beats(l):
        return all(P[(l, b)]["sig"] and P[(l, b)]["diff"] > 0 for b in bases)

    beaters = [l for l in meths if beats(l)]
    part1 = bool(beaters)
    part2 = any(P[(x, y)]["sig"] for x, y in combinations(meths, 2))
    rec = None
    if part1:
        top = max(beaters, key=lambda l: rows[l]["mean"])
        cands = [l for l in beaters if l == top or (not P[(l, top)]["sig"] and P[(l, top)]["equivalent"])]
        rec = min(cands, key=lambda l: (rows[l]["cost"] if rows[l]["cost"] is not None else np.inf, -rows[l]["mean"]))
    if not part1:
        verdict = "no evidence: no method beats every baseline; use the network without tuning"
    elif part2:
        verdict = "supported: a method beats every baseline and the choice of method matters"
    else:
        verdict = "partially supported: methods beat the baselines but do not differ significantly"
    return {"best": best, "part1": part1, "part2": part2, "recommended": rec, "verdict": verdict}


# ---------------------------------------------------------------------------- timing
def run_label(r):
    tg = "" if r["block"] == "A" else f" [{r['block']}]"
    name = {"m1": f"M1 {r['variant']}", "m2": f"M2 {r['variant']}", "m3": f"M3 (src {r['variant']})",
            "m4": ("M4 CatCMA" if r["block"] == "A" else "M4-HW CatCMA")
                  if str(r["variant"]).startswith("catcma") else ("M4 wann" if r["block"] == "A" else "M4-HW")}[r["method"]]
    return name + tg


def timing_table(runs, res: Path, full_budget: int):
    par = {}
    tc = res / "batch_timing.csv"
    if tc.exists():
        with open(tc) as f:
            for row in csv.DictReader(f):
                par[row["run_dir"]] = int(row["parallel"])
    rows = []
    for r in runs:
        s = r["s"]
        wt = float(s.get("wall_seconds_total", np.nan))
        if r["method"] in ("m1", "m2") or "tune_episodes" in s:       # also M4-CatCMA
            te, wtun = s["tune_episodes"], s["wall_seconds_tuning"]
            est = wtun * full_budget / max(te, 1) + (wt - wtun)
            eps = s.get("total_episodes_incl_val_hold")
        else:
            te = None
            est = wt
            eps = sum(s["episodes"].values()) if r["method"] == "m4" else None
        try:
            rel = r["dir"].relative_to(res).as_posix()
        except ValueError:
            rel = r["dir"].as_posix()
        rows.append({"task": r["task"], "method": r["method"].upper(), "label": run_label(r), "net": r["net"],
                     "rep": r["rep"], "tune_episodes": te, "cost_converge": r.get("cost"), "episodes_total": eps,
                     "wall_s": wt, "threads": s.get("server_threads"),
                     "episodes_per_s": s.get("server_episodes_per_second"),
                     "est_full_run_s": est, "parallel": par.get(rel, 1), "dir": rel})
    return rows


# ---------------------------------------------------------------------------- figures
def save(fig, out: Path, name: str):
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_holdout(blocks, out: Path):
    for task in TASKS:
        bl = [b for b in blocks if b["task"] == task]
        if not bl:
            continue
        labels, ys, y, heads, pts = [], [], 0, [], []
        for b in bl:
            rows = [r for r in b["rows"] if r["role"] != SEC and "diff" in r]
            if not rows:
                continue
            heads.append((y, BLOCK_LABEL.get(b["block"], b["block"]) + f"  ({b['n_nets']} networks)"))
            y += 1
            sig = {p["a"] for p in b["pairs"] if p["b"] == M0_LABEL and p["sig"] and p["diff"] > 0}
            sig |= {p["a"] for p in b["pairs"] if p["b"] == M0_LABEL and p["sig"] and p["diff"] < 0}
            for r in rows:
                pts.append((y, r, r["label"] in sig))
                labels.append(r["label"])
                ys.append(y)
                y += 1
            y += 0.6
        if not pts:
            continue
        fig, ax = plt.subplots(figsize=(7.4, 0.3 * y + 1.0))
        ax.axvline(0, color=MUTED, lw=1, ls="--", zorder=1)
        jit = np.random.default_rng(0)
        for yy, r, sig in pts:
            c = FAMILY_COLOR[r["family"]]
            dn = np.array(list(r["per_net_diff"].values()))
            ax.plot(dn, yy + jit.uniform(-0.18, 0.18, len(dn)), "o", ms=2.6, color=c, alpha=0.35, mew=0, zorder=2)
            if "ci_lo" in r:
                ax.plot([r["ci_lo"], r["ci_hi"]], [yy, yy], color=c, lw=2.2, solid_capstyle="round", zorder=3)
            ax.plot(r["diff"], yy, "o", ms=7, mew=1.5, zorder=4, mfc=c if sig else SURF, mec=SURF if sig else c)
        for yy, h in heads:
            ax.text(0.0, yy, h, transform=ax.get_yaxis_transform(), ha="left", va="center",
                    fontsize=9, fontweight="bold", color=INK)
        ax.set_yticks(ys, labels)
        ax.set_ylim(y - 0.4, -0.8)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("held-out return − M0 (mean over networks; 95 % CI: hierarchical bootstrap)")
        ax.set_title(f"{TASK_LABEL[task]}: every method vs the original network", loc="left")
        fams = [f for f in FAMILY_COLOR if any(r["family"] == f for _, r, _ in pts)]
        h = [Line2D([], [], color=FAMILY_COLOR[f], marker="o", lw=2, ms=6, mec=SURF) for f in fams]
        h += [Line2D([], [], color=MUTED, marker="o", lw=0, ms=6, mfc=MUTED, mec=SURF),
              Line2D([], [], color=MUTED, marker="o", lw=0, ms=6, mfc=SURF, mec=MUTED),
              Line2D([], [], color=MUTED, marker="o", lw=0, ms=3, alpha=0.5, mew=0)]
        ax.legend(h, fams + ["differs from M0 (Holm, Friedman gate)", "not significant", "one network"],
                  loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0)
        save(fig, out, f"fig_holdout_{task}")


def _curves(rs, ycol, base=None):
    cs = []
    for r in rs:
        tr = read_trace(r["dir"] / "trace.csv")
        if not tr:
            continue
        p = [(float(x["tune_episodes"]), float(x[ycol]) - (float(x[base]) if base else 0.0))
             for x in tr if x.get(ycol) not in ("", None) and (base is None or x.get(base) not in ("", None))]
        if p:
            cs.append(np.array(p))
    return cs


def _median_curve(cs, log=False):
    if not cs:
        return None, None
    xmax = min(c[-1, 0] for c in cs)
    grid = np.linspace(min(c[0, 0] for c in cs), xmax, 60)
    Y = np.array([np.interp(grid, c[:, 0], np.log(np.maximum(c[:, 1], 1e-12)) if log else c[:, 1],
                            left=np.nan, right=np.nan) for c in cs])
    med = np.nanmedian(Y, axis=0)
    return grid, (np.exp(med) if log else med)


def fig_convergence(runs, out: Path):
    for task in TASKS:
        panels = [("A", "m1", BLOCK_LABEL["A"] + ": M1"), ("odin", "m2", "ODIN: M2"),
                  ("spinnaker2", "m2", "SpiNNaker 2: M2")]
        panels = [p for p in panels if any(r["task"] == task and r["block"] == p[0] and r["method"] == p[1]
                                           for r in runs)]
        if not panels:
            continue
        fig, axes = plt.subplots(1, len(panels), figsize=(3.6 * len(panels), 3.0), squeeze=False)
        for ax, (block, meth, title) in zip(axes[0], panels):
            ax.axhline(0, color=MUTED, lw=1, ls="--")
            sel = [r for r in runs if r["task"] == task and r["block"] == block and r["method"] == meth]
            for v in sorted({r["variant"] for r in sel}):
                cs = _curves([r for r in sel if r["variant"] == v], "val_center", "val_m0")
                c = ENGINE_COLOR.get(v, INK2)
                for cc in cs:
                    ax.plot(cc[:, 0] / 1000, cc[:, 1], color=c, lw=0.6, alpha=0.15 if len(cs) > 5 else 0.5)
                gx, gy = _median_curve(cs)
                if gx is not None:
                    ax.plot(gx / 1000, gy, color=c, lw=2, label=f"{v} (median of {len(cs)})")
            ax.set_title(title, loc="left")
            ax.set_xlabel("tuning episodes (thousands)")
            ax.legend(loc="best")
        axes[0][0].set_ylabel("validation return − M0")
        fig.suptitle(f"{TASK_LABEL[task]}: validation gain along the budget", x=0.01, ha="left",
                     fontsize=10, color=INK)
        fig.tight_layout()
        save(fig, out, f"fig_convergence_{task}")


def fig_sigma(runs, out: Path):
    tasks = [t for t in TASKS if any(r["task"] == t and r["method"] == "m1" for r in runs)]
    if not tasks:
        return
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.6 * len(tasks), 2.9), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        sel = [r for r in runs if r["task"] == task and r["method"] == "m1"]
        for v in sorted({r["variant"] for r in sel}):
            cs = _curves([r for r in sel if r["variant"] == v], "sigma")
            c = ENGINE_COLOR.get(v, INK2)
            for cc in cs:
                ax.plot(cc[:, 0] / 1000, np.maximum(cc[:, 1], 1e-12), color=c, lw=0.6,
                        alpha=0.15 if len(cs) > 5 else 0.5)
            gx, gy = _median_curve(cs, log=True)
            if gx is not None:
                ax.plot(gx / 1000, gy, color=c, lw=2, label=f"{v} (median of {len(cs)})")
        ax.set_yscale("log")
        ax.set_title(TASK_LABEL[task], loc="left")
        ax.set_xlabel("tuning episodes (thousands)")
        ax.legend(loc="best")
    axes[0][0].set_ylabel("M1 step size σ (log-weight)")
    fig.tight_layout()
    save(fig, out, "fig_sigma")


def fig_timing(cfg_rows, out: Path, full_nets: int, full_reps: int, full_budget: int):
    tasks = [t for t in TASKS if any(r["task"] == t for r in cfg_rows)]
    if not tasks:
        return
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.7 * len(tasks), 4.2), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        rows = sorted((r for r in cfg_rows if r["task"] == task), key=lambda r: r["label"])
        labels = [r["label"] for r in rows]
        vals = [r["full_s"] / 3600 for r in rows]
        yy = np.arange(len(labels))
        ax.barh(yy, vals, height=0.62, color="#2a78d6", edgecolor=SURF, linewidth=1)
        for y_, v in zip(yy, vals):
            ax.text(v, y_, f" {v:.2f} h" if v >= 0.1 else f" {v * 60:.1f} min", va="center",
                    fontsize=7.5, color=INK2)
        ax.set_yticks(yy, labels, fontsize=7.5)
        ax.invert_yaxis()
        ax.grid(axis="y", visible=False)
        ax.set_xlim(0, max(vals) * 1.35 if vals else 1)
        ax.set_title(TASK_LABEL[task], loc="left")
        ax.set_xlabel(f"hours for {full_nets} networks × {full_reps} reps")
    fig.suptitle(f"Estimated machine time of the full protocol, runs one after another "
                 f"(M1/M2 extrapolated to {full_budget // 1000}k tuning episodes)",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    save(fig, out, "fig_timing")


# ---------------------------------------------------------------------------- markdown / csv
def fmt(x, nd=1, sign=False):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "–"
    return f"{x:+.{nd}f}" if sign else f"{x:.{nd}f}"


def fp(p):
    return "–" if p is None else (f"{p:.4f}" if p >= 1e-4 else f"{p:.1e}")


def yn(x):
    return "–" if x is None else ("yes" if x else "no")


def hms(s):
    s = float(s)
    return f"{s / 3600:.2f} h" if s >= 3600 else (f"{s / 60:.1f} min" if s >= 60 else f"{s:.0f} s")


def keps(x):
    return "–" if x is None else (f"{x / 1000:.1f}k" if x >= 1000 else f"{x:.0f}")


def write_csv(path, rows, cols):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results_pilot", help="results root (relative to finetuning/ or absolute)")
    ap.add_argument("--optuna", action="store_true", help="results root is an Optuna root: use every study's best trial")
    ap.add_argument("--out", default=None, help="output folder (default <results>/report)")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--margin", type=float, default=0.025, help="equivalence margin, fraction of |M0| (TOST)")
    ap.add_argument("--n-boot", type=int, default=10_000, help="hierarchical bootstrap replicates")
    ap.add_argument("--n-perm", type=int, default=20_000, help="Friedman permutations")
    ap.add_argument("--full-budget", type=int, default=200_000, help="tuning episodes of a full M1/M2 run")
    ap.add_argument("--full-nets", type=int, default=11, help="networks per task in the full protocol")
    ap.add_argument("--full-reps", type=int, default=10, help="repetitions per network in the full protocol")
    a = ap.parse_args()

    res = FT_ROOT / a.results
    out = Path(a.out) if a.out else res / "report"
    if not out.is_absolute():
        out = FT_ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(find_run_dirs(res, a.optuna))
    if not runs:
        raise SystemExit(f"no summary.json under {res}")
    E, m0 = holdout_entries(runs)
    blocks = []
    for task in TASKS:
        for block in BLOCKS:
            T = treatments(E, m0, task, block)
            if T:
                blocks.append(analyse_block(task, block, T, m0, a))
    trows = timing_table(runs, res, a.full_budget)

    # timing per configuration
    cfg = defaultdict(list)
    for r in trows:
        cfg[(r["task"], r["label"], r["method"])].append(r)
    cfg_rows = []
    for (t, lab, meth), rs in sorted(cfg.items(), key=lambda kv: (TASKS.index(kv[0][0]) if kv[0][0] in TASKS else 9, kv[0][1])):
        per = float(np.mean([r["est_full_run_s"] / r["parallel"] for r in rs]))
        ce = [r["cost_converge"] for r in rs if r["cost_converge"] is not None]
        cfg_rows.append({"task": t, "label": lab, "method": meth, "runs": len(rs),
                         "nets": len({r["net"] for r in rs}), "tune_eps": np.mean([r["tune_episodes"] for r in rs])
                         if rs[0]["tune_episodes"] is not None else None,
                         "converge": float(np.mean(ce)) if ce else None,
                         "measured_s": float(np.mean([r["wall_s"] for r in rs])), "run_full_s": per,
                         "full_s": per * a.full_nets * a.full_reps,
                         "threads": rs[0]["threads"], "eps_per_s": float(np.mean([r["episodes_per_s"] or 0 for r in rs]))})

    fig_holdout(blocks, out)
    fig_convergence(runs, out)
    fig_sigma(runs, out)
    fig_timing(cfg_rows, out, a.full_nets, a.full_reps, a.full_budget)

    # ---------------- CSVs
    write_csv(out / "conclusions.csv",
              [{**{k: b[k] for k in ("task", "block", "n_nets", "m", "reachable", "best", "part1", "part2",
                                     "recommended", "verdict")},
                "friedman_stat": b["friedman"].get("stat"), "friedman_p": b["friedman"].get("p"),
                "friedman_p_chi2": b["friedman"].get("p_chi2")} for b in blocks],
              ["task", "block", "n_nets", "friedman_stat", "friedman_p", "friedman_p_chi2", "m", "reachable",
               "best", "part1", "part2", "recommended", "verdict"])
    write_csv(out / "holdout.csv", [r for b in blocks for r in b["rows"]],
              ["task", "block", "label", "family", "role", "n_nets", "reps_min", "reps_max", "mean", "sd_between",
               "sd_within", "diff", "ci_lo", "ci_hi", "mean_rank", "cost"])
    write_csv(out / "pairwise.csv", [p for b in blocks for p in b["pairs"]],
              ["task", "block", "a", "b", "a_role", "b_role", "n_nets", "diff", "ci_lo", "ci_hi", "p", "min_p",
               "p_holm", "sig", "tost_p", "equivalent"])
    pn = []
    T_all = {(t, b): treatments(E, m0, t, b) for t in TASKS for b in BLOCKS}
    for (t, b), T in T_all.items():
        for tr in T:
            for n, reps in sorted(tr["data"].items()):
                pn.append({"task": t, "block": b, "label": tr["label"], "role": tr["role"], "net": n,
                           "n_reps": len(reps), "mean": float(np.mean([v[0] for v in reps.values()])),
                           "sd_reps": float(np.std([v[0] for v in reps.values()], ddof=1)) if len(reps) > 1 else None,
                           "m0": float(np.mean(m0[(t, n)])) if (t, n) in m0 else None})
    write_csv(out / "per_network.csv", pn, ["task", "block", "label", "role", "net", "n_reps", "mean", "sd_reps", "m0"])
    write_csv(out / "timing.csv", trows, ["task", "method", "label", "net", "rep", "tune_episodes", "cost_converge",
                                          "episodes_total", "wall_s", "threads", "episodes_per_s", "est_full_run_s",
                                          "parallel", "dir"])

    # ---------------- Markdown
    n_nets = {t: len({r["net"] for r in runs if r["task"] == t}) for t in TASKS}
    L = [f"# Fine-tuning report: `{a.results}`" + (" (best Optuna trial of every study)" if a.optuna else ""), ""]
    L += [f"{len(runs)} runs; networks per task: " + ", ".join(f"{TASK_LABEL[t]} {n}" for t, n in n_nets.items() if n)
          + ".", "",
          "**Design.** Unit of analysis = the network (mean of its repetitions); comparisons are paired by network. "
          f"Per block (task × stage/hardware): Friedman test with networks as blocks ({a.n_perm:,} permutations); if "
          f"p < {a.alpha}, every pair with the exact two-sided Wilcoxon signed-rank test on the per-network "
          f"differences, Holm-corrected within the block (**Sig.** = Holm-rejected and Friedman p < {a.alpha}). "
          f"95 % CIs: hierarchical bootstrap, networks then repetitions, {a.n_boot:,} replicates. Pairs that do not "
          f"differ: TOST equivalence with margin ±{a.margin:.1%} of |M0| (exact one-sided Wilcoxon tests). "
          f"Baselines: M0 and, on hardware, the best uniform level. *Italic* rows are secondary checkpoints, not "
          f"tested. Cost = episodes to converge (see `report.py`).", ""]

    # 1. conclusions
    L += ["## 1. Conclusions per task and hardware", "",
          "| Task | Block | Networks | Friedman p | Best method | Beats every baseline | Methods differ | "
          "Recommended | Verdict |", "|---|---|---|---|---|---|---|---|---|"]
    for b in blocks:
        L.append(f"| {TASK_LABEL.get(b['task'], b['task'])} | {BLOCK_LABEL.get(b['block'], b['block'])} | "
                 f"{b['n_nets']} | {fp(b['friedman'].get('p'))} | {b['best'] or '–'} | {yn(b['part1'])} | "
                 f"{yn(b['part2'])} | {b['recommended'] or '–'} | {b['verdict']} |")
    L += ["", "*Beats every baseline* = hypothesis part 1; *Methods differ* = part 2. Recommended = cheapest "
          "method (episodes to converge) among those that beat every baseline and are equivalent to the best of "
          "them.", ""]

    # 2. per task
    L += ["## 2. Held-out return, per task and block", ""]
    for task in TASKS:
        tb = [b for b in blocks if b["task"] == task]
        if not tb:
            continue
        w0 = next((r["s"].get("shared_weight") for r in runs if r["task"] == task), None)
        L += [f"### {TASK_LABEL[task]}", "", f"Original shared weight: {w0}.", ""]
        for b in tb:
            fr = b["friedman"]
            L += [f"#### {BLOCK_LABEL.get(b['block'], b['block'])}", "",
                  f"Networks: {b['n_nets']} ({', '.join(str(n) for n in b['nets'])}). "
                  + (f"Friedman χ² = {fr['stat']:.2f}, permutation p = {fp(fr['p'])} (χ² approx. "
                     f"{fp(fr['p_chi2'])}). Pairs: m = {b['m']}." if fr.get("stat") is not None
                     else "Friedman: needs ≥ 2 networks.")
                  + ("" if b["reachable"] or b["n_nets"] < 2 else
                     f" **With {b['n_nets']} networks no pair can reach the Holm threshold.**"), "",
                  "| Treatment | Mean | SD between nets | SD within net | reps/net | Δ vs M0 | 95 % CI | "
                  "Mean rank | Cost (eps) |", "|---|---|---|---|---|---|---|---|---|"]
            for r in b["rows"]:
                name = r["label"] if r["role"] != SEC else f"*{r['label']}*"
                if r["role"] == BASE:
                    name += " (baseline)"
                reps = f"{r['reps_min']}" if r["reps_min"] == r["reps_max"] else f"{r['reps_min']}–{r['reps_max']}"
                ci = f"[{fmt(r.get('ci_lo'), 2, True)}, {fmt(r.get('ci_hi'), 2, True)}]" if "ci_lo" in r else "–"
                L.append(f"| {name} | {fmt(r['mean'], 2)} | {fmt(r['sd_between'], 2)} | {fmt(r['sd_within'], 2)} | "
                         f"{reps if r['label'] != M0_LABEL else '–'} | {fmt(r.get('diff'), 2, True)} | {ci} | "
                         f"{fmt(r['mean_rank'], 2)} | {keps(r['cost'])} |")
            L += ["", "| A | B | Δ (A − B) | 95 % CI | Wilcoxon p | Holm p | Sig. | TOST p | Equivalent |",
                  "|---|---|---|---|---|---|---|---|---|"]
            for p in b["pairs"]:
                L.append(f"| {p['a']} | {p['b']} | {fmt(p['diff'], 2, True)} | "
                         f"[{fmt(p['ci_lo'], 2, True)}, {fmt(p['ci_hi'], 2, True)}] | {fp(p['p'])} | "
                         f"{fp(p['p_holm'])} | {yn(p['sig']) if p['p'] is not None else '–'} | {fp(p['tost_p'])} | "
                         f"{yn(p['equivalent'])} |")
            L.append("")
        L += [f"![holdout {task}](fig_holdout_{task}.png)", "",
              f"![convergence {task}](fig_convergence_{task}.png)", ""]

    # 3. timing
    L += ["## 3. Time", "",
          f"Means per configuration. *Full run* extrapolates M1/M2 linearly to {a.full_budget:,} tuning episodes "
          f"(the validation cost scales with it; the hold-out does not); M4 runs with its --budget as given and M3 has no budget. *Full protocol* "
          f"= full run × {a.full_nets} networks × {a.full_reps} repetitions, one after another.", "",
          "| Task | Configuration | Runs | Nets | Tuning eps | Eps to converge | Threads | Episodes/s | Measured | "
          "Full run | Full protocol |", "|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in cfg_rows:
        L.append(f"| {TASK_LABEL.get(r['task'], r['task'])} | {r['label']} | {r['runs']} | {r['nets']} | "
                 f"{keps(r['tune_eps'])} | {keps(r['converge'])} | {r['threads'] or ''} | {fmt(r['eps_per_s'], 0)} | "
                 f"{hms(r['measured_s'])} | {hms(r['run_full_s'])} | {hms(r['full_s'])} |")
    measured = sum(r["wall_s"] / r["parallel"] for r in trows)
    by_m, by_t = defaultdict(float), defaultdict(float)
    for r in cfg_rows:
        by_m[r["method"]] += r["full_s"]
        by_t[r["task"]] += r["full_s"]
    L += ["", f"- Machine time of these runs: **{hms(measured)}**.",
          f"- Estimated machine time of the full protocol ({len(cfg_rows)} configurations): "
          f"**{hms(sum(by_m.values()))}**.",
          "  - by method: " + ", ".join(f"{m} {hms(v)}" for m, v in sorted(by_m.items())),
          "  - by task: " + ", ".join(f"{TASK_LABEL.get(t, t)} {hms(v)}" for t, v in by_t.items()),
          "", "![timing](fig_timing.png)", ""]

    # 4. secondary metrics (means over runs)
    def grp(meth):
        g = defaultdict(list)
        for r in runs:
            if r["method"] == meth:
                g[(r["task"], r["block"], r["variant"])].append(r)
        return sorted(g.items())

    L += ["## 4. Secondary metrics (means over networks and repetitions)", "",
          "**M3 behaviour on the validation recording** (fraction of steps with a different action; for car use "
          "the L1 columns, its actions are continuous).", "",
          "| Task | Target | Source | Runs | RTN mismatch | M3 mismatch | RTN count L1/step | M3 count L1/step | "
          "levels changed vs RTN | w0/Δ |", "|---|---|---|---|---|---|---|---|---|---|"]
    for (t, b, v), rs in grp("m3"):
        bv = [r["s"].get("behaviour", {}).get("validation", {}) for r in rs]
        mean = lambda f: float(np.mean([f(x) for x in bv]))  # noqa: E731
        try:
            L.append(f"| {TASK_LABEL.get(t, t)} | {b} | M1 {v} | {len(rs)} | "
                     f"{mean(lambda x: x['RTN']['action_mismatch_frac']):.3f} | "
                     f"{mean(lambda x: x['M3']['action_mismatch_frac']):.3f} | "
                     f"{mean(lambda x: x['RTN']['count_l1_per_step']):.2f} | "
                     f"{mean(lambda x: x['M3']['count_l1_per_step']):.2f} | "
                     f"{np.mean([r['s']['levels_changed_vs_rtn'] for r in rs]):.1f} | "
                     f"{np.mean([r['s']['w0_over_delta'] for r in rs]):.2f} |")
        except (KeyError, TypeError):
            L.append(f"| {TASK_LABEL.get(t, t)} | {b} | M1 {v} | {len(rs)} | (missing behaviour data) ||||||")
    L += ["", "**M2 final networks**", "", "| Task | Target | Engine | Runs | synapses changed vs M0 | at level 0 (off) | "
          "n_conn | most frequent best uniform level |", "|---|---|---|---|---|---|---|---|"]
    for (t, b, v), rs in grp("m2"):
        s = [r["s"] for r in rs]
        lv = Counter(x.get("best_uniform_level") for x in s).most_common(1)[0]
        L.append(f"| {TASK_LABEL.get(t, t)} | {b} | {v} | {len(rs)} | "
                 f"{np.mean([x['final_changed_vs_m0'] for x in s]):.1f} | {np.mean([x['final_zero'] for x in s]):.1f} | "
                 f"{s[0]['n_conn']} | {lv[0]} ({lv[1]}/{len(s)}) |")
    L += ["", "**M4 selections**", "", "| Task | Grid | Runs | diagonal (no grouping gain) | most frequent tuple | "
          "candidates |", "|---|---|---|---|---|---|"]
    cat_rows = []
    for (t, b, v), rs in grp("m4"):
        if str(v).startswith("catcma"):
            cat_rows.append((t, b, v, rs))
            continue
        sel = [r["s"]["selected_m4"] for r in rs]
        tup = Counter(str([round(u, 4) for u in x["tuple"]]) for x in sel).most_common(1)[0]
        L.append(f"| {TASK_LABEL.get(t, t)} | {v} {'' if b == 'A' else b} | {len(rs)} | "
                 f"{sum(bool(x['diagonal']) for x in sel)}/{len(sel)} | {tup[0]} ({tup[1]}/{len(sel)}) | "
                 f"{np.mean([r['s']['n_candidates'] for r in rs]):.0f} |")
    if cat_rows:
        L += ["", "**M4-CatCMA best-validation networks**", "",
              "| Task | Variant | k | Runs | distinct values used (mean) | runs with 1 value (no grouping gain) | "
              "units per group (mean, sorted) | source neurons |", "|---|---|---|---|---|---|---|---|"]
        for t, b, v, rs in cat_rows:
            bv = [r["s"]["bestval"] for r in rs]
            ks = sorted({len(x["group_sizes_units"]) for x in bv})
            gs = (np.mean([sorted(x["group_sizes_units"], reverse=True) for x in bv], axis=0)
                  if len(ks) == 1 else [])                    # mixed k: sizes are not comparable
            L.append(f"| {TASK_LABEL.get(t, t)} | {v} {'' if b == 'A' else b} | {'/'.join(map(str, ks))} | {len(rs)} | "
                     f"{np.mean([x['n_distinct_used'] for x in bv]):.2f} | "
                     f"{sum(x['n_distinct_used'] == 1 for x in bv)}/{len(bv)} | "
                     f"{', '.join(f'{g:.1f}' for g in gs) or 'mixed k'} | {np.mean([r['s']['n_units'] for r in rs]):.0f} |")
    L += ["", "![sigma](fig_sigma.png)", ""]

    (out / "report.md").write_text("\n".join(L), encoding="utf-8")
    print(f"report: {out / 'report.md'}  ({len(runs)} runs, {len(blocks)} blocks; figures and CSVs in {out})")


if __name__ == "__main__":
    main()
