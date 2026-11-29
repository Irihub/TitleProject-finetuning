#!/usr/bin/env python3
"""Power analysis for the number of repetitions (reps) per method.

The rep-level test of the proposal is Mann-Whitney (two-sided) between the rep outcomes of two
methods, with Bonferroni over the m comparisons of a family. A rep outcome is the method's
held-out mean return. Model: rep outcomes of method A ~ N(mu_A, sigma_rep^2); effect d = delta /
sigma_rep. Power is simulated with the EXACT Mann-Whitney null distribution (no ties).

sigma_rep (the SD between repetitions of the same method) is the unknown:
  * with >= 2 reps per configuration it is estimated directly (pooled SD over configurations);
  * with ONE rep (the pilot) three proxies are used, and reported as low / central / high:
      P1  spread between the M1 engines of a task (stage A, best-val).  Three near-equivalent
          optimisers on the same problem; real engine differences inflate it.
      P2  within-run checkpoint variability: |final - best-val| hold-out difference of every
          M1/M2 run, sigma ~ RMS/sqrt(2). How much the outcome depends on where a run stops.
      P3  SD of the validation gain over the checkpoints of the second half of every M1/M2 run
          (includes validation measurement noise, so it leans high).
    These are proxies, not estimates of sigma_rep; the 80 % upper confidence limit of a pilot SD
    (Browne, 1995) is far above the point value when it rests on so few numbers. Re-run this
    script once more reps exist.

Effects of interest are expressed relative to M0: 1 %, 2.5 % and 5 % of |M0 return|.

  python3 python/tools/power_analysis.py --results results_pilot
Writes <results>/report/power/: power.md, required_n.csv, fig_power.png/.pdf
"""
from __future__ import annotations

import argparse
import csv
import json
from collections import defaultdict
from math import comb
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

FT_ROOT = Path(__file__).resolve().parents[2]
TASKS = ["car", "disc_mc", "acrobot"]
TASK_LABEL = {"car": "Racing car", "disc_mc": "Mountain Car", "acrobot": "Acrobot"}
REL_EFFECTS = [0.01, 0.025, 0.05]
FAMILIES = [4, 12, 30]          # Bonferroni family sizes considered
N_MAX = 30
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#fcfcfb"
RAMP = ["#86b6ef", "#5598e7", "#2a78d6", "#1c5cab", "#104281"]   # sequential blue (ordinal d)


# ------------------------------------------------------------------ exact Mann-Whitney
def u_null_cdf(n1: int, n2: int) -> np.ndarray:
    """P(U <= u) under H0 for u = 0..n1*n2 (no ties)."""
    f = {}

    def cnt(a, b):
        if (a, b) in f:
            return f[(a, b)]
        if a == 0 or b == 0:
            out = np.zeros(a * b + 1, dtype=object)
            out[0] = 1
        else:
            out = np.zeros(a * b + 1, dtype=object)
            x = cnt(a - 1, b)            # largest element in sample 1: adds b to U
            out[b:b + len(x)] += x
            y = cnt(a, b - 1)
            out[:len(y)] += y
        f[(a, b)] = out
        return out

    c = cnt(n1, n2).astype(float)
    return np.cumsum(c) / comb(n1 + n2, n1)


def mw_pvalues(x: np.ndarray, y: np.ndarray, cdf: np.ndarray) -> np.ndarray:
    """Two-sided exact p for each row of x (S, n1), y (S, n2)."""
    n1, n2 = x.shape[1], y.shape[1]
    z = np.concatenate([x, y], axis=1)
    ranks = z.argsort(axis=1).argsort(axis=1) + 1
    u = ranks[:, :n1].sum(axis=1) - n1 * (n1 + 1) // 2
    lo = cdf[u]                                       # P(U <= u)
    hi = 1 - np.concatenate([[0.0], cdf])[u]           # P(U >= u)
    return np.minimum(1.0, 2 * np.minimum(lo, hi))


def min_p(n: int) -> float:
    return 2 / comb(2 * n, n)


def power_table(d_grid, n_grid, alphas, sims, seed=1):
    rng = np.random.default_rng(seed)
    P = np.zeros((len(alphas), len(n_grid), len(d_grid)))
    for j, n in enumerate(n_grid):
        cdf = u_null_cdf(n, n)
        for k, d in enumerate(d_grid):
            p = mw_pvalues(rng.standard_normal((sims, n)) + d, rng.standard_normal((sims, n)), cdf)
            for i, a in enumerate(alphas):
                P[i, j, k] = np.mean(p < a)
    return P


def required_n(P, n_grid, d_grid, i_alpha, d, target=0.8):
    k = int(np.argmin(np.abs(np.asarray(d_grid) - min(d, d_grid[-1]))))
    ok = np.where(P[i_alpha, :, k] >= target)[0]
    return n_grid[ok[0]] if len(ok) else None


# ------------------------------------------------------------------ sigma_rep from data
def load(res: Path):
    runs = []
    for sp in sorted(res.glob("m[1-4]/*/*/summary.json")):
        d = sp.parent
        s = json.loads(sp.read_text())
        npz = d / "holdout_returns.npz"
        runs.append({"dir": d, "method": d.parent.parent.name, "task": d.parent.name, "s": s,
                     "H": dict(np.load(npz)) if npz.exists() else None,
                     "cfg": d.name.rsplit("_rep", 1)[0]})
    return runs


def sigma_estimates(runs):
    out = {}
    for t in TASKS:
        R = [r for r in runs if r["task"] == t and r["H"] is not None]
        if not R:
            continue
        m0 = next(r["H"].get("M0_shared", r["H"].get("M0")) for r in R)
        e = {"m0_mean": float(m0.mean())}
        # direct: >= 2 reps of the same configuration
        by_cfg = defaultdict(list)
        for r in R:
            key = {"m1": "M1_bestval", "m2": "M2_bestval", "m3": "M3", "m4": "M4"}[r["method"]]
            if key in r["H"]:
                by_cfg[(r["method"], r["cfg"])].append(float(r["H"][key].mean()))
        multi = [v for v in by_cfg.values() if len(v) >= 2]
        if multi:
            num = sum((len(v) - 1) * np.var(v, ddof=1) for v in multi)
            den = sum(len(v) - 1 for v in multi)
            e["direct"] = float(np.sqrt(num / den))
            e["direct_df"] = den
        # P1: spread of the M1 engines (rep 0)
        m1 = [float(r["H"]["M1_bestval"].mean()) for r in R
              if r["method"] == "m1" and r["s"]["rep"] == 0]
        if len(m1) >= 2:
            e["P1"] = float(np.std(m1, ddof=1))
        # P2: final vs best-val within runs
        dd = []
        for r in R:
            if r["method"] in ("m1", "m2"):
                k = r["method"].upper()
                dd.append(float(r["H"][f"{k}_final"].mean() - r["H"][f"{k}_bestval"].mean()))
        if dd:
            e["P2"] = float(np.sqrt(np.mean(np.square(dd)) / 2))
        # P3: validation gain over the second half of each run
        sds = []
        for r in R:
            if r["method"] in ("m1", "m2"):
                with open(r["dir"] / "trace.csv") as f:
                    g = [float(x["val_center"]) - float(x["val_m0"]) for x in csv.DictReader(f)
                         if x["val_center"] not in ("", None)]
                g = g[len(g) // 2:]
                if len(g) >= 3:
                    sds.append(np.var(g, ddof=1))
        if sds:
            e["P3"] = float(np.sqrt(np.mean(sds)))
        out[t] = e
    return out


def per_rep_hours(res: Path):
    tc = res / "report" / "timing.csv"
    h = defaultdict(float)
    if tc.exists():
        seen = set()
        with open(tc) as f:
            for row in csv.DictReader(f):
                key = (row["task"], row["label"])
                if key in seen:
                    continue
                seen.add(key)
                h[row["task"]] += float(row["est_full_run_s"]) / float(row["parallel"] or 1) / 3600
    return h


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results_pilot")
    ap.add_argument("--sims", type=int, default=4000)
    a = ap.parse_args()
    res = FT_ROOT / a.results
    out = res / "report" / "power"
    out.mkdir(parents=True, exist_ok=True)
    plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                         "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
                         "legend.frameon": False, "legend.fontsize": 8, "axes.titlesize": 10})

    alphas = [0.05 / m for m in FAMILIES]
    n_grid = list(range(3, N_MAX + 1))
    d_grid = list(np.round(np.arange(0.2, 8.01, 0.1), 2))
    P = power_table(d_grid, n_grid, alphas, a.sims)

    sig = sigma_estimates(load(res))
    hours = per_rep_hours(res)

    L = [f"# Power analysis: number of repetitions (`{a.results}`)", "",
         "Test: two-sided exact Mann–Whitney between the rep outcomes (held-out mean return) of two methods, "
         "Bonferroni over a family of m comparisons, target power 0.80. Rep outcomes modelled as normal with "
         f"SD σ_rep; effect d = Δ/σ_rep. {a.sims} simulations per (n, d).", "",
         "## 1. The floor: the smallest n that can be significant at all", "",
         "With n reps per method, the smallest two-sided p Mann–Whitney can return is 2/C(2n, n), "
         "whatever the effect.", "",
         "| n | min p | significant possible at m = " + " | m = ".join(map(str, FAMILIES)) + " |",
         "|---|---|" + "---|" * len(FAMILIES)]
    for n in range(3, 11):
        L.append(f"| {n} | {min_p(n):.5f} | " + " | ".join("yes" if min_p(n) < 0.05 / m else "**no**"
                                                         for m in FAMILIES) + " |")
    floor = {m: next(n for n in range(2, 40) if min_p(n) < 0.05 / m) for m in FAMILIES}
    L += ["", "Minimum n per family size: " + ", ".join(f"m = {m}: **{floor[m]}**" for m in FAMILIES) + ".", ""]

    L += ["## 2. σ_rep from the pilot", "",
          "| Task | M0 | direct (≥2 reps) | P1 engine spread | P2 checkpoint | P3 validation | low / central / high |",
          "|---|---|---|---|---|---|---|"]
    scen = {}
    for t, e in sig.items():
        if "direct" in e:
            vals = [e["direct"]]
        else:
            vals = [e[k] for k in ("P1", "P2", "P3") if k in e and e[k] > 0]
        if not vals:
            continue
        lo, mid, hi = min(vals), float(np.median(vals)), max(vals)
        scen[t] = (lo, mid, hi)
        L.append(f"| {TASK_LABEL[t]} | {e['m0_mean']:.1f} | "
                 f"{e.get('direct', float('nan')):.2f} | {e.get('P1', float('nan')):.2f} | "
                 f"{e.get('P2', float('nan')):.2f} | {e.get('P3', float('nan')):.2f} | "
                 f"{lo:.2f} / {mid:.2f} / {hi:.2f} |")
    L.append("")

    rows = []
    L += ["## 3. Required n per method (power 0.80)", "",
          "Δ = smallest effect worth detecting, as a fraction of |M0|. Cells: n for σ_rep low / central / high; "
          f"'>{N_MAX}' = not reached by n = {N_MAX}.", ""]
    for i, m in enumerate(FAMILIES):
        L += [f"**Bonferroni family m = {m}** (α = {0.05 / m:.4f})", "",
              "| Task | " + " | ".join(f"Δ = {f * 100:g} % of M0" for f in REL_EFFECTS) + " |",
              "|---|" + "---|" * len(REL_EFFECTS)]
        for t in TASKS:
            if t not in scen:
                continue
            cells = []
            for f in REL_EFFECTS:
                delta = f * abs(sig[t]["m0_mean"])
                ns = []
                for s in scen[t]:
                    d = delta / s if s > 0 else 99
                    n = required_n(P, n_grid, d_grid, i, d)
                    ns.append(n)
                    rows.append({"task": t, "family_m": m, "rel_effect": f, "delta": delta, "sigma_rep": s,
                                 "d": d, "n_required": n})
                cells.append(f"{delta:.2f}: " + " / ".join(str(n) if n else f">{N_MAX}" for n in ns))
            L.append(f"| {TASK_LABEL[t]} | " + " | ".join(cells) + " |")
        L.append("")

    with open(out / "required_n.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)

    if hours:
        L += ["## 4. Cost per repetition (from the pilot timing; full 200k budget, all configurations)", "",
              "| Task | hours per rep | n = 5 | n = 8 | n = 10 | n = 15 | n = 20 |", "|---|---|---|---|---|---|---|"]
        for t in TASKS:
            if t in hours:
                h = hours[t]
                L.append(f"| {TASK_LABEL[t]} | {h:.2f} | " + " | ".join(f"{h * n:.1f} h" for n in (5, 8, 10, 15, 20)) + " |")
        L.append("")

    # figure: power vs n for several d, one panel per family size
    fig, axes = plt.subplots(1, len(FAMILIES), figsize=(3.6 * len(FAMILIES), 3.1), sharey=True, squeeze=False)
    show_d = [0.5, 1.0, 1.5, 2.0, 3.0]
    for ax, (i, m) in zip(axes[0], enumerate(FAMILIES)):
        for c, d in zip(RAMP, show_d):
            k = d_grid.index(d)
            ax.plot(n_grid, P[i, :, k], color=c, lw=1.8, label=f"d = {d:g}")
        ax.axhline(0.8, color=MUTED, ls="--", lw=1)
        ax.axvline(floor[m], color=MUTED, ls=":", lw=1)
        ax.text(floor[m] + 0.3, 0.03, f"floor n = {floor[m]}", fontsize=7.5, color=INK2)
        ax.set_title(f"Bonferroni m = {m} (α = {0.05 / m:.4f})", loc="left")
        ax.set_xlabel("repetitions per method (n)")
        ax.set_xlim(3, 20)
    axes[0][0].set_ylabel("power (Mann–Whitney, exact)")
    axes[0][-1].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "fig_power.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / "fig_power.pdf", bbox_inches="tight")
    plt.close(fig)
    L += ["![power](fig_power.png)", ""]

    (out / "power.md").write_text("\n".join(L), encoding="utf-8")
    print("\n".join(L))


if __name__ == "__main__":
    main()
