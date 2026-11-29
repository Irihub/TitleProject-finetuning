#!/usr/bin/env python3
"""Tables and figures for one results root (the pilot suite, or the full runs).

Reads every <results>/m{1,2,3,4}/<task>/<run>/summary.json (+ holdout_returns.npz, trace.csv) and
writes <results>/report/:
  report.md              all tables, in Markdown
  timing.csv             one row per run: measured cost and the estimated cost of the full protocol
  holdout.csv            every held-out entry (method x task x stage/target), diff vs M0 with CIs
  comparisons.csv        the planned comparisons of the proposal's evaluation section
  fig_holdout_<task>     forest plot: held-out diff vs M0 with 95 % CI, all methods and stages
  fig_convergence_<task> validation gain vs M0 along the tuning budget (M1, M2)
  fig_sigma              M1 step size along the budget (the SLR-ES collapse check)
  fig_timing             estimated hours of the full protocol, per method and task

Statistics. Every method is evaluated on the same fixed hold-out seeds, so all comparisons are
paired per episode. With several repetitions, the per-episode difference is first averaged over
the repetitions both sides share. CIs are percentile bootstrap (default 10,000 resamples). In
each block of comparisons (one task x stage/target), the "Bonf." column says whether the
Bonferroni-adjusted CI (level 1 - 0.05/m, m = comparisons in the block) excludes 0.
Across repetitions (unit = the mean hold-out return of one repetition) the report adds an exact
two-sided rank test: Wilcoxon signed-rank when both sides come from the same repetition (RTN vs
M3, cost of the hardware) or one side is the fixed baseline M0, Mann-Whitney otherwise. "Sig."
means p < 0.05/m; "n too small" means no data could reach 0.05/m with that many repetitions.

  python3 python/report.py --results results_pilot [--full-budget 200000 --full-reps 5]
"""
from __future__ import annotations

import argparse
import csv
import json
import re
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

HERE = Path(__file__).resolve().parent
FT_ROOT = HERE.parent
sys.path.insert(0, str(HERE))
from ftlib.stats import mann_whitney_exact, wilcoxon_exact  # noqa: E402

TASKS = ["car", "disc_mc", "acrobot"]
TASK_LABEL = {"car": "Racing car", "disc_mc": "Mountain Car", "acrobot": "Acrobot"}
BITS_TARGET = {3: "odin", 4: "spinnaker2"}
TARGETS = ["odin", "spinnaker2"]
BLOCK_LABEL = {"A": "Stage A (full precision)", "odin": "Stage B: ODIN (levels 0..7)",
               "spinnaker2": "Stage B: SpiNNaker 2 (levels 0..15)"}

# Reference palette (dataviz skill, light mode). Colour follows the entity, never its rank.
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#fcfcfb"
FAMILY_COLOR = {"Baseline": "#8a8984", "M1": "#2a78d6", "RTN": "#eb6834", "M3": "#1baf7a",
                "M2": "#6250d6", "M4": "#e87ba4"}
ENGINE_COLOR = {"cmaes": "#2a78d6", "slres": "#eb6834", "slres_paired": "#1baf7a",
                "cmawm": "#6250d6", "oneplus": "#e87ba4"}

plt.rcParams.update({
    "figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "axes.titlecolor": INK, "text.color": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.spines.top": False, "axes.spines.right": False,
    "font.size": 9, "axes.titlesize": 10, "legend.frameon": False, "legend.fontsize": 8,
    "lines.linewidth": 1.6,
})


# ---------------------------------------------------------------------------- loading
def load_runs(res: Path) -> list[dict]:
    runs = []
    for sp in sorted(res.glob("m[1-4]/*/*/summary.json")):
        d = sp.parent
        s = json.loads(sp.read_text())
        npz = d / "holdout_returns.npz"
        H = {k: v for k, v in np.load(npz).items()} if npz.exists() else None
        meth, task, name = d.parent.parent.name, d.parent.name, d.name
        r = {"dir": d, "method": meth, "task": task, "name": name, "rep": int(s.get("rep", 0)), "s": s, "H": H}
        args = s.get("args", {})
        if meth == "m1":
            r.update(block="A", variant=args["engine"])
        elif meth == "m2":
            r.update(block=BITS_TARGET.get(args["bits"], f"{args['bits']}b"), variant=args["engine"])
        elif meth == "m3":
            m = re.match(r"(.+?)_rep\d+-", name)
            r.update(block=BITS_TARGET.get(args["bits"], f"{args['bits']}b"), variant=m.group(1) if m else name)
        else:
            hw = args.get("grid") == "hw"
            r.update(block=BITS_TARGET.get(args["bits"], f"{args['bits']}b") if hw else "A",
                     variant=args.get("grid"))
        runs.append(r)
    return runs


def holdout_entries(runs):
    """(task, block, label, family, primary) -> {rep: per-episode returns}; plus the M0 reference."""
    E = defaultdict(dict)
    m0 = {}
    for r in runs:
        H, t, b, v, rep = r["H"], r["task"], r["block"], r["variant"], r["rep"]
        if H is None:
            continue
        ref = H.get("M0_shared", H.get("M0"))
        if ref is not None:
            if t in m0 and len(m0[t]) == len(ref) and not np.array_equal(m0[t], ref):
                print(f"WARNING: M0 hold-out returns differ between runs of {t} ({r['dir']})")
            if t not in m0 or len(ref) > len(m0[t]):
                m0[t] = ref

        def add(label, family, key, primary=True):
            if key in H:
                E[(t, b, label, family, primary)].setdefault(rep, H[key])

        if r["method"] == "m1":
            add(f"M1 {v} (best-val)", "M1", "M1_bestval")
            add(f"M1 {v} (final)", "M1", "M1_final", primary=False)
        elif r["method"] == "m2":
            add(f"M2 {v} (best-val)", "M2", "M2_bestval")
            add(f"M2 {v} (final)", "M2", "M2_final", primary=False)
            add("Best uniform level", "Baseline", "best_uniform")
        elif r["method"] == "m3":
            add(f"RTN of M1 {v}", "RTN", "RTN")
            add(f"M3 of M1 {v}", "M3", "M3")
            add(f"RTN (max scale) of M1 {v}", "RTN", "RTN_max", primary=False)
        elif r["variant"] == "hw":
            add("M4-HW k=2", "M4", "M4")
        else:
            add("M4 k=2 (wann grid)", "M4", "M4")
            add("Best shared weight (wann grid)", "Baseline", "best_diag")
    return E, m0


# ---------------------------------------------------------------------------- statistics
def boot_ci(d: np.ndarray, levels, n_boot: int, seed: int = 12345):
    rng = np.random.default_rng(seed)
    means = d[rng.integers(0, len(d), size=(n_boot, len(d)))].mean(axis=1)
    return [(float(np.percentile(means, 50 * (1 - lv))), float(np.percentile(means, 50 * (1 + lv))))
            for lv in levels]


def paired(A: dict, B: dict | np.ndarray):
    """Average over shared reps of the per-episode difference A_r - B_r (B may be a fixed array)."""
    reps = sorted(A) if isinstance(B, np.ndarray) else sorted(set(A) & set(B))
    if not reps:
        return None, []
    n = min(len(A[r]) for r in reps)
    if isinstance(B, np.ndarray):
        n = min(n, len(B))
        D = np.stack([A[r][:n] - B[:n] for r in reps])
    else:
        n = min(n, min(len(B[r]) for r in reps))
        D = np.stack([A[r][:n] - B[r][:n] for r in reps])
    return D, reps


# Comparisons whose two sides come from the same repetition r (same network being quantized, or the
# same groupings), so the repetitions are paired.
PAIRED_KINDS = {"1 Quantization", "4 Cost of the hardware"}


def rep_means(A: dict, reps=None) -> np.ndarray:
    return np.array([A[r].mean() for r in (reps if reps is not None else sorted(A))])


def add_rep_test(row: dict, t: dict, m: int):
    """Store a rank test in a row: test, p, min_p, and significance at 0.05/m."""
    alpha = 0.05 / m
    row.update(test=t["test"], p=t["p"], min_p=t["min_p"], n_used=t["n_used"],
               p_sig=None if t["p"] is None else bool(t["p"] < alpha),
               n_too_small=t["min_p"] is None or t["min_p"] >= alpha)


def summarise_block(rows, n_boot):
    """rows: list of dicts with key 'D' (reps x episodes). Adds stats in place (Bonferroni over the block)."""
    m = max(1, sum(1 for r in rows if r["D"] is not None))
    for r in rows:
        D = r.pop("D")
        if D is None:
            continue
        d = D.mean(axis=0)
        (lo, hi), (blo, bhi) = boot_ci(d, [0.95, 1 - 0.05 / m], n_boot)
        r.update(diff=float(d.mean()), ci_lo=lo, ci_hi=hi, bonf_lo=blo, bonf_hi=bhi, m=m,
                 bonf_sig=bool(blo > 0 or bhi < 0), n_eps=len(d), reps=D.shape[0],
                 rep_sd=float(D.mean(axis=1).std(ddof=1)) if D.shape[0] > 1 else None,
                 frac_better=float(np.mean(d > 0)), frac_worse=float(np.mean(d < 0)))
    return rows


def holdout_table(E, m0, n_boot):
    out = []
    for task in TASKS:
        if task not in m0:
            continue
        for block in ["A"] + TARGETS:
            keys = [k for k in E if k[0] == task and k[1] == block]
            keys.sort(key=lambda k: (not k[4], list(FAMILY_COLOR).index(k[3]), k[2]))
            rows = []
            for k in keys:
                D, reps = paired(E[k], m0[task])
                means = [float(E[k][r].mean()) for r in reps]
                rows.append({"task": task, "block": block, "label": k[2], "family": k[3], "primary": k[4],
                             "mean": float(np.mean(means)), "sd": float(np.mean([E[k][r].std(ddof=1) for r in reps])),
                             "D": D, "rt": wilcoxon_exact(D.mean(axis=1))})
            # Bonferroni over the primary rows of the block; non-primary rows get the same m
            prim = summarise_block([r for r in rows if r["primary"]], n_boot)
            m = prim[0]["m"] if prim and "m" in prim[0] else 1
            for r in rows:
                if not r["primary"]:
                    D = r.pop("D")
                    d = D.mean(axis=0)
                    (lo, hi), (blo, bhi) = boot_ci(d, [0.95, 1 - 0.05 / m], n_boot)
                    r.update(diff=float(d.mean()), ci_lo=lo, ci_hi=hi, bonf_lo=blo, bonf_hi=bhi, m=m,
                             bonf_sig=bool(blo > 0 or bhi < 0), n_eps=len(d), reps=D.shape[0], rep_sd=None,
                             frac_better=float(np.mean(d > 0)), frac_worse=float(np.mean(d < 0)))
            for r in rows:
                add_rep_test(r, r.pop("rt"), m)
            if rows:
                out.append({"task": task, "block": block, "m0_mean": float(m0[task].mean()),
                            "m0_sd": float(m0[task].std(ddof=1)), "rows": rows})
    return out


def planned_comparisons(E, n_boot):
    """The comparisons listed in the proposal's evaluation section (04_solucion.tex)."""
    def get(task, block, label):
        for k, v in E.items():
            if k[0] == task and k[1] == block and k[2] == label:
                return v
        return None

    m1_engines = sorted({k[2].split()[1] for k in E if k[3] == "M1"})
    m2_engines = sorted({k[2].split()[1] for k in E if k[3] == "M2"})
    out = []
    for task in TASKS:
        blocks = {"A": [], "odin": [], "spinnaker2": []}
        for e in m1_engines:
            blocks["A"].append(("Per-connection vs few shared weights", f"M1 {e} (best-val)", "M4 k=2 (wann grid)",
                                ("A", "A")))
        for e in m1_engines:
            if e != "cmaes":
                blocks["A"].append(("M1 engine", f"M1 {e} (best-val)", "M1 cmaes (best-val)", ("A", "A")))
        for tg in TARGETS:
            for e in m1_engines:
                blocks[tg].append(("1 Quantization", f"M3 of M1 {e}", f"RTN of M1 {e}", (tg, tg)))
            for e in m1_engines:
                blocks[tg].append(("2 When to quantize", "M2 cmawm (best-val)", f"M3 of M1 {e}", (tg, tg)))
            if "oneplus" in m2_engines:
                blocks[tg].append(("M2 engine", "M2 oneplus (best-val)", "M2 cmawm (best-val)", (tg, tg)))
            blocks[tg].append(("3 Parameters under HW", "M4-HW k=2", "M2 cmawm (best-val)", (tg, tg)))
            for e in m1_engines:
                blocks[tg].append(("4 Cost of the hardware", f"M3 of M1 {e}", f"M1 {e} (best-val)", (tg, "A")))
            blocks[tg].append(("4 Cost of the hardware", "M4-HW k=2", "M4 k=2 (wann grid)", (tg, "A")))
        for block, comps in blocks.items():
            rows = []
            for kind, la, lb, (ba, bb) in comps:
                A, B = get(task, ba, la), get(task, bb, lb)
                if A is None or B is None:
                    continue
                D, reps = paired(A, B)
                if D is None:
                    continue
                rt = (wilcoxon_exact(rep_means(A, reps) - rep_means(B, reps)) if kind in PAIRED_KINDS
                      else mann_whitney_exact(rep_means(A), rep_means(B)))
                rows.append({"task": task, "block": block, "kind": kind, "a": la, "b": lb, "D": D, "rt": rt})
            if rows:
                summarise_block(rows, n_boot)
                for r in rows:
                    add_rep_test(r, r.pop("rt"), r["m"])
                out.append({"task": task, "block": block, "rows": rows})
    return out


# ---------------------------------------------------------------------------- timing
def run_label(r):
    tg = "" if r["block"] == "A" else f" [{r['block']}]"
    name = {"m1": f"M1 {r['variant']}", "m2": f"M2 {r['variant']}", "m3": f"M3 (src {r['variant']})",
            "m4": "M4 wann" if r["block"] == "A" else "M4-HW"}[r["method"]]
    return name + tg


def timing_table(runs, res: Path, full_budget: int, full_reps: int):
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
        if r["method"] in ("m1", "m2"):
            te, wtun = s["tune_episodes"], s["wall_seconds_tuning"]
            est = wtun * full_budget / max(te, 1) + (wt - wtun)
            eps = s.get("total_episodes_incl_val_hold")
        else:
            te = None
            est = wt
            eps = sum(s["episodes"].values()) if r["method"] == "m4" else None
        rel = r["dir"].relative_to(res).as_posix()
        rows.append({"task": r["task"], "method": r["method"].upper(), "label": run_label(r), "rep": r["rep"],
                     "tune_episodes": te, "episodes_total": eps, "wall_s": wt,
                     "threads": s.get("server_threads"),
                     "episodes_per_s": s.get("server_episodes_per_second"),
                     "est_full_run_s": est, "est_full_reps_h": est * full_reps / 3600,
                     "parallel": par.get(rel, 1), "dir": rel})
    return rows


# ---------------------------------------------------------------------------- figures
def save(fig, out: Path, name: str):
    fig.savefig(out / f"{name}.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / f"{name}.pdf", bbox_inches="tight")
    plt.close(fig)


def fig_holdout(tables, out: Path):
    for task in TASKS:
        blocks = [b for b in tables if b["task"] == task]
        if not blocks:
            continue
        labels, ys, y, heads = [], [], 0, []
        pts = []
        for b in blocks:
            rows = [r for r in b["rows"] if r["primary"] and "diff" in r]
            if not rows:
                continue
            heads.append((y, BLOCK_LABEL.get(b["block"], b["block"])))
            y += 1
            for r in rows:
                pts.append((y, r))
                labels.append(r["label"])
                ys.append(y)
                y += 1
            y += 0.6
        if not pts:
            continue
        fig, ax = plt.subplots(figsize=(7.2, 0.27 * y + 1.0))
        ax.axvline(0, color=MUTED, lw=1, ls="--", zorder=1)
        for yy, r in pts:
            c = FAMILY_COLOR[r["family"]]
            ax.plot([r["ci_lo"], r["ci_hi"]], [yy, yy], color=c, lw=2, solid_capstyle="round", zorder=2)
            sig = r["bonf_sig"]
            ax.plot(r["diff"], yy, "o", ms=6.5, mew=1.5, zorder=3,
                    mfc=c if sig else SURF, mec=SURF if sig else c)
        for yy, h in heads:
            ax.text(0.0, yy, h, transform=ax.get_yaxis_transform(), ha="left", va="center",
                    fontsize=9, fontweight="bold", color=INK)
        ax.set_yticks(ys, labels)
        ax.set_ylim(y - 0.4, -0.8)
        ax.grid(axis="y", visible=False)
        ax.set_xlabel("held-out return difference vs M0 (shared weight), 95 % CI")
        b0 = blocks[0]
        ax.set_title(f"{TASK_LABEL[task]}: every method vs the original network "
                     f"(M0 = {b0['m0_mean']:.1f}, {pts[0][1]['n_eps']} episodes)", loc="left")
        fams = [f for f in FAMILY_COLOR if any(r["family"] == f for _, r in pts)]
        h = [Line2D([], [], color=FAMILY_COLOR[f], marker="o", lw=2, ms=6, mec=SURF) for f in fams]
        h += [Line2D([], [], color=MUTED, marker="o", lw=0, ms=6, mfc=MUTED, mec=SURF),
              Line2D([], [], color=MUTED, marker="o", lw=0, ms=6, mfc=SURF, mec=MUTED)]
        ax.legend(h, fams + ["Bonferroni: CI excludes 0", "Bonferroni: not significant"],
                  loc="upper left", bbox_to_anchor=(1.01, 1), borderaxespad=0)
        save(fig, out, f"fig_holdout_{task}")


def read_trace(p: Path):
    if not p.exists():
        return None
    with open(p) as f:
        rows = list(csv.DictReader(f))
    return rows or None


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
            seen = set()
            for r in sorted((r for r in runs if r["task"] == task and r["block"] == block and r["method"] == meth),
                            key=lambda r: (r["variant"], r["rep"])):
                tr = read_trace(r["dir"] / "trace.csv")
                if not tr:
                    continue
                pts = [(float(x["tune_episodes"]), float(x["val_center"]) - float(x["val_m0"]))
                       for x in tr if x.get("val_center") not in ("", None)]
                if not pts:
                    continue
                xs, ys = zip(*pts)
                v = r["variant"]
                ax.plot(np.array(xs) / 1000, ys, color=ENGINE_COLOR.get(v, INK2),
                        lw=1.6 if r["rep"] == 0 else 1.0, alpha=1 if r["rep"] == 0 else 0.6,
                        label=v if v not in seen else None)
                seen.add(v)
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
        seen = set()
        for r in sorted((r for r in runs if r["task"] == task and r["method"] == "m1"),
                        key=lambda r: (r["variant"], r["rep"])):
            tr = read_trace(r["dir"] / "trace.csv")
            if not tr:
                continue
            xs = np.array([float(x["tune_episodes"]) for x in tr]) / 1000
            sg = np.array([float(x["sigma"]) for x in tr])
            v = r["variant"]
            ax.plot(xs, np.maximum(sg, 1e-12), color=ENGINE_COLOR.get(v, INK2),
                    lw=1.6 if r["rep"] == 0 else 1.0, label=v if v not in seen else None)
            seen.add(v)
        ax.set_yscale("log")
        ax.set_title(TASK_LABEL[task], loc="left")
        ax.set_xlabel("tuning episodes (thousands)")
        ax.legend(loc="best")
    axes[0][0].set_ylabel("M1 step size σ (log-weight)")
    fig.tight_layout()
    save(fig, out, "fig_sigma")


def fig_timing(trows, out: Path, full_reps: int, full_budget: int):
    tasks = [t for t in TASKS if any(r["task"] == t for r in trows)]
    if not tasks:
        return
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.7 * len(tasks), 4.2), squeeze=False)
    for ax, task in zip(axes[0], tasks):
        agg = defaultdict(list)
        for r in trows:
            if r["task"] == task:
                agg[r["label"]].append(r["est_full_run_s"])
        labels = sorted(agg, key=lambda l: l)
        vals = [np.mean(agg[l]) * full_reps / 3600 for l in labels]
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
        ax.set_xlabel(f"hours for {full_reps} reps")
    fig.suptitle(f"Estimated cost of the full protocol on this PC "
                 f"(M1/M2 extrapolated to {full_budget // 1000}k tuning episodes)",
                 x=0.01, ha="left", fontsize=10, color=INK)
    fig.tight_layout()
    save(fig, out, "fig_timing")


# ---------------------------------------------------------------------------- markdown / csv
def fmt(x, nd=1):
    return "" if x is None or (isinstance(x, float) and np.isnan(x)) else f"{x:.{nd}f}"


def test_cells(r):
    if r.get("p") is None:
        return f"{r['test']} | – | needs ≥ 2 reps"
    sig = "n too small" if r["n_too_small"] else ("yes" if r["p_sig"] else "no")
    return f"{r['test']} | {r['p']:.4f} | {sig}"


def hms(s):
    s = float(s)
    return f"{s / 3600:.2f} h" if s >= 3600 else (f"{s / 60:.1f} min" if s >= 60 else f"{s:.0f} s")


def write_csv(path, rows, cols):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results_pilot", help="results root under finetuning/")
    ap.add_argument("--full-budget", type=int, default=200_000, help="tuning episodes of a full M1/M2 run")
    ap.add_argument("--full-reps", type=int, default=5)
    ap.add_argument("--n-boot", type=int, default=10_000)
    a = ap.parse_args()

    res = FT_ROOT / a.results
    out = res / "report"
    out.mkdir(parents=True, exist_ok=True)
    runs = load_runs(res)
    if not runs:
        raise SystemExit(f"no summary.json under {res}")
    E, m0 = holdout_entries(runs)
    tables = holdout_table(E, m0, a.n_boot)
    comps = planned_comparisons(E, a.n_boot)
    trows = timing_table(runs, res, a.full_budget, a.full_reps)

    fig_holdout(tables, out)
    fig_convergence(runs, out)
    fig_sigma(runs, out)
    fig_timing(trows, out, a.full_reps, a.full_budget)

    hcols = ["task", "block", "label", "family", "primary", "mean", "sd", "diff", "ci_lo", "ci_hi",
             "bonf_lo", "bonf_hi", "m", "bonf_sig", "frac_better", "frac_worse", "n_eps", "reps", "rep_sd",
             "test", "p", "min_p", "n_used", "p_sig", "n_too_small"]
    write_csv(out / "holdout.csv", [r for b in tables for r in b["rows"]], hcols)
    write_csv(out / "comparisons.csv", [r for b in comps for r in b["rows"]],
              ["task", "block", "kind", "a", "b", "diff", "ci_lo", "ci_hi", "bonf_lo", "bonf_hi", "m",
               "bonf_sig", "frac_better", "frac_worse", "n_eps", "reps", "rep_sd",
               "test", "p", "min_p", "n_used", "p_sig", "n_too_small"])
    tcols = ["task", "method", "label", "rep", "tune_episodes", "episodes_total", "wall_s", "threads",
             "episodes_per_s", "est_full_run_s", "est_full_reps_h", "parallel", "dir"]
    write_csv(out / "timing.csv", trows, tcols)

    L = [f"# Fine-tuning report: `{a.results}`", ""]
    L += [f"{len(runs)} runs. All held-out numbers use the same fixed hold-out seeds (paired). "
          f"CIs: percentile bootstrap, {a.n_boot} resamples. **Bonf.** = the Bonferroni-adjusted CI "
          f"(1 − 0.05/m, m = comparisons in that block) excludes 0; it describes the networks obtained, not the "
          f"variation between repetitions. **Test / p / Sig.** = exact two-sided rank test across repetitions "
          f"(Wilcoxon if paired by repetition or against the fixed M0, Mann–Whitney otherwise), significant if "
          f"p < 0.05/m. 'n too small' = that threshold is unreachable with this number of repetitions. With one "
          f"repetition per method these are pilot numbers, not results.", ""]

    # timing
    L += ["## 1. Time", "",
          f"Measured on this PC. *Full run* extrapolates M1/M2 linearly to {a.full_budget:,} tuning episodes "
          f"(the validation cost scales with it; the hold-out does not). M3 and M4 have no budget, so their "
          f"full run equals the measured one.", ""]
    L += ["| Task | Run | Rep | Tuning eps | Threads | Episodes/s | Measured | Full run | "
          f"× {a.full_reps} reps |", "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted(trows, key=lambda r: (TASKS.index(r["task"]) if r["task"] in TASKS else 9, r["label"], r["rep"])):
        L.append(f"| {TASK_LABEL.get(r['task'], r['task'])} | {r['label']} | {r['rep']} | "
                 f"{r['tune_episodes'] or ''} | {r['threads'] or ''} | {fmt(r['episodes_per_s'], 0)} | "
                 f"{hms(r['wall_s'])} | {hms(r['est_full_run_s'])} | {hms(r['est_full_run_s'] * a.full_reps)} |")
    measured = sum(r["wall_s"] / r["parallel"] for r in trows)
    reps_seen = defaultdict(set)
    for r in trows:
        reps_seen[(r["task"], r["label"])].add(r["rep"])
    per_cfg = defaultdict(list)
    for r in trows:
        per_cfg[(r["task"], r["label"], r["method"])].append(r["est_full_run_s"] / r["parallel"])
    full = sum(np.mean(v) * a.full_reps for v in per_cfg.values())
    by_m = defaultdict(float)
    by_t = defaultdict(float)
    for (t, _, m), v in per_cfg.items():
        by_m[m] += np.mean(v) * a.full_reps
        by_t[t] += np.mean(v) * a.full_reps
    L += ["", f"- Machine time of this suite: **{hms(measured)}**.",
          f"- Estimated machine time of the full protocol ({len(per_cfg)} configurations × {a.full_reps} reps, "
          f"same settings, runs one after another): **{hms(full)}**.",
          "  - by method: " + ", ".join(f"{m} {hms(v)}" for m, v in sorted(by_m.items())),
          "  - by task: " + ", ".join(f"{TASK_LABEL.get(t, t)} {hms(v)}" for t, v in by_t.items()),
          "", "![timing](fig_timing.png)", ""]

    # hold-out
    L += ["## 2. Held-out return of every method", "",
          "Δ = method − M0 on the same episodes. Rows in *italics* are secondary checkpoints "
          "(not counted in m).", ""]
    for task in TASKS:
        tb = [b for b in tables if b["task"] == task]
        if not tb:
            continue
        w0 = next((r["s"].get("shared_weight") for r in runs if r["task"] == task), None)
        L += [f"### {TASK_LABEL[task]}", "", f"M0 (the original network, shared weight {w0}): "
              f"mean {tb[0]['m0_mean']:.2f}, SD {tb[0]['m0_sd']:.2f}.", ""]
        for b in tb:
            L += [f"**{BLOCK_LABEL.get(b['block'], b['block'])}** (m = {b['rows'][0].get('m', '')})", "",
                  "| Method | Mean | SD | Δ vs M0 | 95 % CI | Bonf. | better / worse eps | reps | Test | p | Sig. |",
                  "|---|---|---|---|---|---|---|---|---|---|---|"]
            for r in b["rows"]:
                if "diff" not in r:
                    continue
                name = r["label"] if r["primary"] else f"*{r['label']}*"
                L.append(f"| {name} | {r['mean']:.2f} | {r['sd']:.1f} | {r['diff']:+.2f} | "
                         f"[{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}] | {'yes' if r['bonf_sig'] else 'no'} | "
                         f"{r['frac_better']:.2f} / {r['frac_worse']:.2f} | {r['reps']} | {test_cells(r)} |")
            L.append("")
        L += [f"![holdout {task}](fig_holdout_{task}.png)", "",
              f"![convergence {task}](fig_convergence_{task}.png)", ""]

    # planned comparisons
    L += ["## 3. Planned comparisons (proposal, Evaluación de la solución)", "",
          "Δ = A − B, paired per episode. 1–4 are the stage-B comparisons numbered as in the proposal.", ""]
    for task in TASKS:
        cb = [b for b in comps if b["task"] == task]
        if not cb:
            continue
        L += [f"### {TASK_LABEL[task]}", ""]
        for b in cb:
            L += [f"**{BLOCK_LABEL.get(b['block'], b['block'])}** (m = {b['rows'][0].get('m', '')})", "",
                  "| Comparison | A | B | Δ (A − B) | 95 % CI | Bonf. | Test | p | Sig. |", "|---|---|---|---|---|---|---|---|---|"]
            for r in b["rows"]:
                L.append(f"| {r['kind']} | {r['a']} | {r['b']} | {r['diff']:+.2f} | "
                         f"[{r['ci_lo']:+.2f}, {r['ci_hi']:+.2f}] | {'yes' if r['bonf_sig'] else 'no'} | {test_cells(r)} |")
            L.append("")

    # secondary metrics
    L += ["## 4. Secondary metrics", "", "**M3 behaviour on the validation recording** "
          "(fraction of steps with a different action; for car use the L1 columns, its actions are continuous).", "",
          "| Task | Target | Source | RTN mismatch | M3 mismatch | RTN count L1/step | M3 count L1/step | "
          "levels changed vs RTN | Δ (w0/Δ) |", "|---|---|---|---|---|---|---|---|---|"]
    for r in sorted((r for r in runs if r["method"] == "m3"), key=lambda r: (r["task"], r["block"], r["variant"])):
        bv = r["s"]["behaviour"]["validation"]
        L.append(f"| {TASK_LABEL.get(r['task'], r['task'])} | {r['block']} | M1 {r['variant']} | "
                 f"{bv['RTN']['action_mismatch_frac']:.3f} | {bv['M3']['action_mismatch_frac']:.3f} | "
                 f"{bv['RTN']['count_l1_per_step']:.2f} | {bv['M3']['count_l1_per_step']:.2f} | "
                 f"{r['s']['levels_changed_vs_rtn']} | {r['s']['w0_over_delta']:.2f} |")
    L += ["", "**M2 final networks**", "", "| Task | Target | Engine | synapses changed vs M0 | at level 0 (off) | "
          "n_conn | best uniform level |", "|---|---|---|---|---|---|---|"]
    for r in sorted((r for r in runs if r["method"] == "m2"), key=lambda r: (r["task"], r["block"], r["variant"])):
        s = r["s"]
        L.append(f"| {TASK_LABEL.get(r['task'], r['task'])} | {r['block']} | {r['variant']} | "
                 f"{s['final_changed_vs_m0']} | {s['final_zero']} | {s['n_conn']} | {s['best_uniform_level']} |")
    L += ["", "**M4 selections**", "", "| Task | Grid | Selected | Tuple | Levels | Candidates |",
          "|---|---|---|---|---|---|"]
    for r in sorted((r for r in runs if r["method"] == "m4"), key=lambda r: (r["task"], r["block"])):
        sel = r["s"]["selected_m4"]
        L.append(f"| {TASK_LABEL.get(r['task'], r['task'])} | {r['variant']} {'' if r['block'] == 'A' else r['block']} | "
                 f"{'diagonal (no grouping gain)' if sel['diagonal'] else 'grouping ' + str(sel['grouping'])} | "
                 f"{[round(u, 4) for u in sel['tuple']]} | {sel['levels'] or ''} | {r['s']['n_candidates']} |")
    L += ["", "![sigma](fig_sigma.png)", ""]

    (out / "report.md").write_text("\n".join(L), encoding="utf-8")
    print(f"report: {out / 'report.md'}  ({len(runs)} runs; figures and CSVs in {out})")


if __name__ == "__main__":
    main()
