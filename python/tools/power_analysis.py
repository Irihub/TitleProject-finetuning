#!/usr/bin/env python3
"""Power analysis for the number of repetitions per network (proposal, Metodología: "análisis de potencia
por simulación de la prueba de Wilcoxon pareada por red").

Test simulated: the one report.py applies to every pair of a block, the exact two-sided Wilcoxon
signed-rank test on the per-network differences (one value per network = mean over its r repetitions),
with N networks. Holm's first step compares the smallest p with alpha/m, so power is computed at
alpha/m, m = pairs in the block (default 6 in stage A, 15 in stage B); a lower bound of Holm's power.

Model, per observed pair A - B (estimated from runs with >= 2 networks and >= 2 repetitions):
  D_i = |M0_i| * (delta + u_i + mean of r residuals of A at network i - mean of r residuals of B there)
  delta  smallest effect of interest, --margin (fraction of |M0_i|, default 2.5 %)
  u_i    between-network deviation of the effect, N(0, tau^2). tau is ROBUST: 1.4826 x MAD of the
         per-network mean of (A - B)/|M0_i|, minus the part due to the noise of the observed repetitions.
         (A robust scale, because networks that start far from their optimum gain far more: their
         gain says how large the effect is there, not how noisy the comparison is.)
  resid  within-network residuals of single repetitions, (y_ir - mean_i)/|M0_i| * sqrt(r_i/(r_i-1)),
         resampled from the network drawn (with its |M0|); B = M0 has none.
One simulated experiment = N networks resampled from the pair, r repetitions resampled inside each.
Pairs are summarised per task, stage (A, B) and type (medians over the pairs):
  vs M0               method - original network
  vs best uniform     method - best uniform level (stage B)
  method vs method    two methods of the same block
Since the networks are fixed, more repetitions only shrink the residual term. "r = inf" is the power
without that term: the ceiling set by the heterogeneity between networks. MDE = smallest effect
(fraction of |M0|) reaching the target power with --r-mde repetitions.
Re-run after the first 6 repetitions and update r (it may increase, never decrease; Wittes 1990).

  python3 python/tools/power_analysis.py --results results_optuna --optuna      # the Optuna best trials
  python3 python/tools/power_analysis.py --results results                      # definitive runs
Writes <out> (default <results>/report/power/): power.md, power_pairs.csv, fig_power.png/.pdf
"""
from __future__ import annotations

import argparse
import csv
import sys
from collections import defaultdict
from itertools import combinations
from pathlib import Path

import numpy as np
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import report as R  # noqa: E402

FT_ROOT = HERE.parents[1]
TYPES = ["vs M0", "vs best uniform", "method vs method"]
TYPE_COLOR = {"vs M0": "#2a78d6", "vs best uniform": "#eb6834", "method vs method": "#1baf7a"}
STAGE_LABEL = {"A": "stage A", "B": "stage B"}
INK, INK2, MUTED, GRID, SURF = "#0b0b0b", "#52514e", "#8a8984", "#e6e5e1", "#fcfcfb"


# ------------------------------------------------------------------ exact Wilcoxon (no ties) for many samples
def wilcoxon_null(n: int):
    ways = np.zeros(n * (n + 1) // 2 + 1)
    ways[0] = 1
    for k in range(1, n + 1):
        new = ways.copy()
        new[k:] += ways[:-k]
        ways = new
    pmf = ways / ways.sum()
    return np.cumsum(pmf), np.cumsum(pmf[::-1])[::-1]      # P(W <= w), P(W >= w)


def wilcoxon_p(D: np.ndarray, cdf_lo, cdf_hi) -> np.ndarray:
    """Two-sided exact p for every row of D (S, n). Ties among |D| broken arbitrarily."""
    ranks = np.abs(D).argsort(axis=1).argsort(axis=1) + 1
    w = np.sum(ranks * (D > 0), axis=1)
    return np.minimum(1.0, 2 * np.minimum(cdf_lo[w], cdf_hi[w]))


# ------------------------------------------------------------------ variance components from the runs
def pairs_of(E, m0, task):
    """Every observed pair of the task with its per-network units and variance components."""
    out = []
    for block in R.BLOCKS:
        T = R.treatments(E, m0, task, block)
        if not T:
            continue
        stage = "A" if block == "A" else "B"
        meths = [t for t in T if t["role"] == R.METH]
        uni = next((t for t in T if t["label"] == R.UNIFORM_LABEL), None)
        cand = [("vs M0", m, None) for m in meths] + [("vs best uniform", m, uni) for m in meths if uni]
        cand += [("method vs method", a, b) for a, b in combinations(meths, 2)]
        for typ, a, b in cand:
            nets = set(a["data"]) & {n for (t, n) in m0 if t == task}
            if b:
                nets &= set(b["data"])
            rows = []
            for n in sorted(nets):
                m0n = float(np.mean(m0[(task, n)]))
                M = abs(m0n)
                if M < 1e-12 or len(a["data"][n]) < 2:
                    continue
                ya = np.array([v[0] for v in a["data"][n].values()]) / M
                yb = np.array([v[0] for v in b["data"][n].values()]) / M if b else np.zeros(1)
                ra = (ya - ya.mean()) * np.sqrt(len(ya) / (len(ya) - 1))
                rb = (yb - yb.mean()) * np.sqrt(len(yb) / (len(yb) - 1)) if len(yb) > 1 else np.zeros(1)
                rows.append({"M": M, "d": ya.mean() - (yb.mean() if b else m0n / M), "ra": ra, "rb": rb,
                             "na": len(ya), "nb": len(yb) if b else 0})
            if len(rows) < 2:
                continue
            d = np.array([x["d"] for x in rows])
            # median, not mean: tau is robust, so the noise removed from it must be too (RTN/M3 have rare
            # catastrophic repetitions that would otherwise wipe tau out)
            noise = np.median([x["ra"].var(ddof=1) / x["na"] + (x["rb"].var(ddof=1) / x["nb"] if x["nb"] > 1 else 0)
                               for x in rows])
            tau_obs = 1.4826 * float(np.median(np.abs(d - np.median(d))))
            out.append({"task": task, "block": block, "stage": stage, "type": typ,
                        "label": f"{a['label']} − {b['label'] if b else 'M0'}", "rows": rows,
                        "n_nets": len(rows), "effect": float(np.median(d)),
                        "tau": float(np.sqrt(max(0.0, tau_obs ** 2 - noise))),
                        "sigma_w": float(np.sqrt(np.mean([x["ra"].var(ddof=1) + (x["rb"].var(ddof=1) if x["nb"] > 1 else 0)
                                                          for x in rows])))})
    return out


def pack(p):
    rows = p["rows"]
    ra = np.zeros((len(rows), max(len(x["ra"]) for x in rows)))
    rb = np.zeros((len(rows), max(len(x["rb"]) for x in rows)))
    for k, x in enumerate(rows):
        ra[k, :len(x["ra"])] = x["ra"]
        rb[k, :len(x["rb"])] = x["rb"]
    return {"M": np.array([x["M"] for x in rows]), "tau": p["tau"], "ra": ra, "rb": rb,
            "la": np.array([len(x["ra"]) for x in rows]), "lb": np.array([len(x["rb"]) for x in rows])}


def simulate(pk, n_nets, r, alpha, delta, sims, rng, cdfs):
    """Power of the Wilcoxon test at level alpha with r repetitions per network (r = None: no residual noise)."""
    unit = rng.integers(0, len(pk["M"]), size=(sims, n_nets))
    e = rng.normal(scale=pk["tau"], size=(sims, n_nets))
    if r is not None:
        ia = (rng.random((sims, n_nets, r)) * pk["la"][unit][..., None]).astype(int)
        e += pk["ra"][unit[..., None], ia].mean(axis=2)
        ib = (rng.random((sims, n_nets, r)) * pk["lb"][unit][..., None]).astype(int)
        e -= pk["rb"][unit[..., None], ib].mean(axis=2)          # zeros when B is M0
    D = pk["M"][unit] * (delta + e)
    D += rng.normal(scale=1e-12, size=D.shape)                    # break exact ties
    return float(np.mean(wilcoxon_p(D, *cdfs) < alpha))


def mde(pk, n_nets, r, alpha, target, sims, rng, cdfs):
    """Smallest relative effect with power >= target (geometric grid 0.1 %..100 %), None if not reached."""
    for delta in np.geomspace(0.001, 1.0, 46):
        if simulate(pk, n_nets, r, alpha, delta, sims, rng, cdfs) >= target:
            return float(delta)
    return None


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", default="results", help="results root (relative to finetuning/ or absolute)")
    ap.add_argument("--optuna", action="store_true", help="results root is an Optuna root (best trial of every study)")
    ap.add_argument("--out", default=None, help="output folder (default <results>/report/power)")
    ap.add_argument("--n-nets", type=int, default=11, help="networks per task in the definitive runs")
    ap.add_argument("--m-a", type=int, default=6, help="pairs per stage-A block (Holm m)")
    ap.add_argument("--m-b", type=int, default=15, help="pairs per stage-B block (Holm m)")
    ap.add_argument("--margin", type=float, default=0.025, help="smallest effect of interest, fraction of |M0|")
    ap.add_argument("--alpha", type=float, default=0.05)
    ap.add_argument("--power", type=float, default=0.80)
    ap.add_argument("--r-max", type=int, default=20)
    ap.add_argument("--r-mde", type=int, default=10, help="repetitions for the minimum detectable effect")
    ap.add_argument("--sims", type=int, default=2000)
    a = ap.parse_args()

    res = FT_ROOT / a.results
    out = Path(a.out) if a.out else res / "report" / "power"
    if not out.is_absolute():
        out = FT_ROOT / out
    out.mkdir(parents=True, exist_ok=True)
    M_OF = {"A": a.m_a, "B": a.m_b}
    cdfs = wilcoxon_null(a.n_nets)
    rng = np.random.default_rng(20240607)

    runs = R.load_runs(R.find_run_dirs(res, a.optuna))
    E, m0 = R.holdout_entries(runs)
    pmin = 2 / 2 ** a.n_nets
    L = [f"# Power analysis: repetitions per network (`{a.results}`)", "",
         f"Exact two-sided Wilcoxon signed-rank test on the per-network differences, {a.n_nets} networks, "
         f"level α/m (first Holm step; m = {a.m_a} in stage A, {a.m_b} in stage B), target power {a.power:.2f}, "
         f"smallest effect of interest δ = {a.margin:.1%} of |M0| of each network, {a.sims} simulations per cell. "
         f"Model: see the docstring of `tools/power_analysis.py`.", "",
         "## 1. Floor", "",
         f"With {a.n_nets} networks the smallest two-sided p is 2/2^{a.n_nets} = {pmin:.5f}: "
         + ", ".join(f"m = {m} (α/m = {a.alpha / m:.5f}) {'reachable' if pmin < a.alpha / m else '**unreachable**'}"
                     for m in (a.m_a, a.m_b)) + ". It requires every network to move in the same direction.", ""]

    P = [p for t in R.TASKS for p in pairs_of(E, m0, t)]
    if not P:
        L += ["**No task has >= 2 networks with >= 2 repetitions: nothing to estimate yet.**"]
        (out / "power.md").write_text("\n".join(L), encoding="utf-8")
        print("\n".join(L))
        return

    rgrid = list(range(1, a.r_max + 1))
    for p in P:
        pk = pack(p)
        al = a.alpha / M_OF[p["stage"]]
        p["m"] = M_OF[p["stage"]]
        p["pw"] = [simulate(pk, a.n_nets, r, al, a.margin, a.sims, rng, cdfs) for r in rgrid]
        p["pw_inf"] = simulate(pk, a.n_nets, None, al, a.margin, a.sims, rng, cdfs)
        p["r_needed"] = next((r for r, q in zip(rgrid, p["pw"]) if q >= a.power), None)
        ceil = max(max(p["pw"]), p["pw_inf"])
        # only meaningful when the ceiling is clearly above the simulation noise
        p["r_plateau"] = (next(r for r, q in zip(rgrid + [None], p["pw"] + [ceil]) if q >= 0.9 * ceil)
                          if ceil >= 0.2 else "low")
        p["mde"] = mde(pk, a.n_nets, a.r_mde, al, a.power, max(500, a.sims // 4), rng, cdfs)

    show = [r for r in (1, 3, 6, 10, 20) if r <= a.r_max]

    def needs(p):
        return str(p["r_needed"]) if p["r_needed"] else (f"> {a.r_max}" if p["pw_inf"] >= a.power else "never")

    def rp(p):
        return "– (ceiling < 0.2)" if p["r_plateau"] == "low" else (str(p["r_plateau"]) if p["r_plateau"] else f"> {a.r_max}")

    def plat(G):
        v = [p["r_plateau"] or a.r_max + 1 for p in G if p["r_plateau"] != "low"]
        if not v:
            return "– (ceiling < 0.2)"
        s = lambda x: str(int(x)) if x <= a.r_max else f"> {a.r_max}"  # noqa: E731
        return f"{s(np.median(v))} (max {s(max(v))}; {len(v)} of {len(G)} pairs)"

    L += ["## 2. Summary per task, stage and type (medians over the observed pairs)", "",
          f"τ, σ: between-network and within-network (one repetition) SD of the difference, fractions of |M0|. "
          f"Power with r repetitions per network; r = ∞: no noise within networks (the ceiling set by τ). "
          f"*r needed*: smallest r ≤ {a.r_max} with power ≥ {a.power:.2f}, counted over the pairs (never = not even "
          f"with r = ∞). *r at 90 % of ceiling*: smallest r whose power is 90 % of the best reachable (median, max "
          f"over the pairs whose ceiling is ≥ 0.2); beyond it repetitions barely help, which is the fallback when "
          f"0.80 is out of reach. "
          f"*MDE*: smallest effect reaching {a.power:.2f} with r = {a.r_mde}.", "",
          "| Task | Stage | Type | m | Pairs | τ | σ | " + " | ".join(f"r = {r}" for r in show)
          + " | r = ∞ | r needed | r at 90 % of ceiling | MDE |", "|---|---|---|---|---|---|---|" + "---|" * len(show) + "---|---|---|---|"]
    groups = defaultdict(list)
    for p in P:
        groups[(p["task"], p["stage"], p["type"])].append(p)
    for (task, st, typ), G in sorted(groups.items(), key=lambda kv: (R.TASKS.index(kv[0][0]), kv[0][1], TYPES.index(kv[0][2]))):
        med = lambda f: float(np.median([f(p) for p in G]))  # noqa: E731
        nd = sorted(needs(p) for p in G)
        cnt = ", ".join(f"{v}: {nd.count(v)}" for v in sorted(set(nd), key=lambda s: (not s.isdigit(), int(s) if s.isdigit() else 0)))
        mdes = [p["mde"] for p in G if p["mde"] is not None]
        L.append(f"| {R.TASK_LABEL[task]} | {STAGE_LABEL[st]} | {typ} | {M_OF[st]} | {len(G)} | {med(lambda p: p['tau']):.3f} | "
                 f"{med(lambda p: p['sigma_w']):.3f} | " + " | ".join(f"{med(lambda p: p['pw'][r - 1]):.2f}" for r in show)
                 + f" | {med(lambda p: p['pw_inf']):.2f} | {cnt} | {plat(G)} | "
                 + (f"{np.median(mdes):.1%}" if len(mdes) == len(G) else f"{np.median(mdes):.1%} ({len(G) - len(mdes)} > 100 %)" if mdes else "> 100 %")
                 + " |")
    L += ["", "*never*: the effect varies between networks more than the test can absorb at this margin; more "
          "repetitions cannot fix that, only more networks or a larger margin.", "",
          "## 3. Every pair", "",
          "| Task | Block | Pair | Observed effect (median, % of M0) | τ | σ | " + " | ".join(f"r = {r}" for r in show)
          + " | r = ∞ | r needed | r at 90 % of ceiling | MDE |", "|---|---|---|---|---|---|" + "---|" * len(show) + "---|---|---|---|"]
    for p in P:
        L.append(f"| {R.TASK_LABEL[p['task']]} | {p['block']} | {p['label']} | {p['effect']:+.1%} | {p['tau']:.3f} | "
                 f"{p['sigma_w']:.3f} | " + " | ".join(f"{p['pw'][r - 1]:.2f}" for r in show)
                 + f" | {p['pw_inf']:.2f} | {needs(p)} | {rp(p)} | " +(f"{p['mde']:.1%}" if p["mde"] else "> 100 %") + " |")
    L.append("")

    with open(out / "power_pairs.csv", "w", newline="") as f:
        cols = ["task", "block", "stage", "type", "label", "m", "n_nets", "effect", "tau", "sigma_w"] + \
               [f"power_r{r}" for r in rgrid] + ["power_inf", "r_needed", "r_plateau", "mde"]
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for p in P:
            w.writerow({**{k: p[k] for k in cols if k in p}, **{f"power_r{r}": q for r, q in zip(rgrid, p["pw"])},
                        "power_inf": p["pw_inf"]})

    plt.rcParams.update({"figure.facecolor": SURF, "axes.facecolor": SURF, "savefig.facecolor": SURF,
                         "axes.edgecolor": MUTED, "axes.labelcolor": INK2, "xtick.color": INK2,
                         "ytick.color": INK2, "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6,
                         "axes.spines.top": False, "axes.spines.right": False, "font.size": 9,
                         "legend.frameon": False, "legend.fontsize": 8, "axes.titlesize": 10})
    tasks = [t for t in R.TASKS if any(p["task"] == t for p in P)]
    fig, axes = plt.subplots(1, len(tasks), figsize=(3.8 * len(tasks), 3.2), sharey=True, squeeze=False)
    for ax, task in zip(axes[0], tasks):
        for (t, st, typ), G in groups.items():
            if t == task:
                ax.plot(rgrid, np.median([p["pw"] for p in G], axis=0), color=TYPE_COLOR[typ], lw=1.8,
                        ls="-" if st == "A" else "--", label=f"{typ}, {STAGE_LABEL[st]} (m = {M_OF[st]})")
        ax.axhline(a.power, color=MUTED, ls=":", lw=1)
        ax.set_title(R.TASK_LABEL[task], loc="left")
        ax.set_xlabel("repetitions per network (r)")
        ax.set_ylim(0, 1.02)
    axes[0][0].set_ylabel(f"median power (Wilcoxon, {a.n_nets} networks, α/m)")
    axes[0][-1].legend(loc="lower right")
    fig.tight_layout()
    fig.savefig(out / "fig_power.png", dpi=200, bbox_inches="tight")
    fig.savefig(out / "fig_power.pdf", bbox_inches="tight")
    plt.close(fig)
    L += ["![power](fig_power.png)", ""]

    (out / "power.md").write_text("\n".join(L), encoding="utf-8")
    print(f"power: {out / 'power.md'}  ({len(P)} pairs)")


if __name__ == "__main__":
    main()
