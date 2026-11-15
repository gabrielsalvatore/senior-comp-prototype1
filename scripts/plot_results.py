"""Figures and summary tables from results/benchmark/*.csv (and the Jensen gap, with --ce).

    python3 scripts/plot_results.py                 # benchmark figures
    python3 scripts/plot_results.py --ce intrvw23   # also results/jensen_gap.csv + figure

Needs matplotlib (requirements-dev.txt). Colours are the first four slots of a
colour-blind-checked categorical palette; every series also has its own marker
and line style and a legend, so identity never depends on colour alone.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import matplotlib
import matplotlib.ticker

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
BENCH = ROOT / "results" / "benchmark"
FIGS = ROOT / "results" / "figures"

BLUE, ORANGE, AQUA, YELLOW = "#2a78d6", "#eb6834", "#1baf7a", "#eda100"
INK, MUTED, GRID = "#2b2b29", "#6b6a63", "#e4e3de"
STYLE = {  # (storage, order) -> colour, marker, linestyle, label
    ("sparse", "left"): (BLUE, "o", "-", "sparse A, (A W) X  aggregate first"),
    ("sparse", "right"): (ORANGE, "s", "-", "sparse A, A (W X)  household first"),
    ("dense", "left"): (AQUA, "^", "--", "dense A, (A W) X"),
    ("dense", "right"): (YELLOW, "D", "--", "dense A, A (W X)"),
}

plt.rcParams.update({
    "font.size": 10, "axes.edgecolor": MUTED, "axes.labelcolor": INK, "xtick.color": MUTED,
    "ytick.color": MUTED, "axes.spines.top": False, "axes.spines.right": False, "axes.grid": True,
    "grid.color": GRID, "grid.linewidth": 0.6, "lines.linewidth": 2, "lines.markersize": 6,
    "legend.frameon": False, "figure.dpi": 150, "savefig.bbox": "tight",
})


def errorline(ax, x, df, color, marker, ls, label):
    ax.errorbar(x, df["mean_s"] * 1e3, yerr=df["sd_s"] * 1e3, color=color, marker=marker, ls=ls,
                label=label, capsize=2, markeredgecolor="white", markeredgewidth=0.8)


def reference_slope(ax, x, y0, slope=1.0, text="slope 1"):
    x = np.asarray(x, dtype=float)
    ax.plot(x, y0 * (x / x[0]) ** slope, color=MUTED, ls=":", lw=1.2)
    ax.annotate(text, (x[-1], y0 * (x[-1] / x[0]) ** slope), color=MUTED, fontsize=8,
                xytext=(4, 0), textcoords="offset points", va="center")


def fig_constant_factor(df: pd.DataFrame) -> None:
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    for alg, color, marker in (("A1 loops", BLUE, "o"), ("A2 BLAS", ORANGE, "s")):
        g = df[df.algorithm == alg]
        errorline(ax, g["H"], g, color, marker, "-", alg)
        ax.annotate(alg, (g["H"].iloc[-1], g["mean_s"].iloc[-1] * 1e3), xytext=(6, 0),
                    textcoords="offset points", va="center", color=INK)
    a1 = df[df.algorithm == "A1 loops"]
    reference_slope(ax, a1["H"], a1["mean_s"].iloc[0] * 1e3 * 0.5)
    ax.set(xscale="log", yscale="log", xlabel="households H (I = 169 items, T = 12 months)",
           ylabel="time (ms, mean ± sd)", title="A1 vs A2: same O(H·I·T), different constant")
    ax.legend(loc="upper left")
    fig.savefig(FIGS / "constant_factor.png")


def fig_scaling(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(11, 3.4), sharey=False, layout="constrained")
    labels = {"H": "households H", "I": "items I", "T": "months T"}
    for ax, dim in zip(axes, ("H", "I", "T"), strict=True):
        g = df[df.varied == dim]
        errorline(ax, g[dim], g, BLUE, "o", "-", "A2 W @ R")
        reference_slope(ax, g[dim], g["mean_s"].iloc[0] * 1e3)
        ax.set(xscale="log", yscale="log", xlabel=labels[dim])
        ax.yaxis.set_minor_formatter(matplotlib.ticker.NullFormatter())
        ax.margins(x=0.15)
    axes[0].set_ylabel("time (ms, mean ± sd)")
    fig.suptitle("A2 scaling, one dimension at a time (others at H=10,000, I=169, T=60)", color=INK)
    fig.savefig(FIGS / "scaling.png")


def fig_by_variant(df: pd.DataFrame, x: str, xlabel: str, title: str, name: str, vlines=()) -> None:
    fig, ax = plt.subplots(figsize=(6.2, 3.8))
    for key, (color, marker, ls, label) in STYLE.items():
        g = df[(df.storage == key[0]) & (df.order == key[1])].sort_values(x)
        errorline(ax, g[x], g, color, marker, ls, label)
    for xv, text in vlines:
        if np.isfinite(xv):
            ax.axvline(xv, color=MUTED, lw=1, ls=":")
            ax.annotate(text, (xv, 1), xycoords=("data", "axes fraction"), rotation=90, va="top",
                        ha="right", fontsize=8, color=MUTED, xytext=(-2, -2), textcoords="offset points")
    ax.set(xscale="log", yscale="log", xlabel=xlabel, ylabel="time (ms, mean ± sd)", title=title)
    ax.legend(loc="best", fontsize=8)
    fig.savefig(FIGS / f"{name}.png")


def fig_jensen(gaps: pd.DataFrame) -> None:
    sub = gaps[gaps.formula.isin(["Törnqvist", "Paasche"])]
    groups = list(dict.fromkeys(sub["group"].astype(str)))
    fig, ax = plt.subplots(figsize=(6.5, 0.32 * len(groups) + 1.2))
    for form, color, marker, dy in (("Törnqvist", BLUE, "o", -0.15),
                                     ("Paasche", ORANGE, "s", 0.15)):
        g = sub[sub.formula == form].set_index(sub[sub.formula == form]["group"].astype(str)).loc[groups]
        y = np.arange(len(groups)) + dy
        ax.hlines(y, g["bound_lower_pp"], g["bound_upper_pp"], color=color, lw=3, alpha=0.35,
                  label=f"{form} Jensen bound")
        ax.plot(g["gap_pp"], y, marker, color=color, markeredgecolor="white", label=f"{form} gap D − Q")
    ax.set_yticks(np.arange(len(groups)), groups)
    ax.invert_yaxis()
    ax.set_xlim(left=0)
    ax.set(xlabel="percentage points", title="Aggregation gap by group, Jun 2021 → Jun 2022 (CE 2023)")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.1), ncol=2, fontsize=8)
    fig.savefig(FIGS / "jensen_gap.png")


def jensen_gap_csv(ce_dir: str) -> pd.DataFrame:
    from pie.config import CATEGORIES
    from pie.cpi import load_cpi, relatives
    from pie.groups import label_groups
    from pie.jensen import gap_table
    from pie.load import load_households
    from pie.weights import spending_shares

    _, hh, spend = load_households(ce_dir)
    hh, shares = spending_shares(hh, spend)
    cpi, groups, w = load_cpi(), label_groups(hh), hh["FINLWT21"].to_numpy()
    out = []
    for window in (("2021-06", "2022-06"), ("2019-12", "2023-12")):
        for sigma in (0.0, 0.5, 1.0, 2.0):
            t = gap_table(shares.to_numpy(), relatives(cpi, CATEGORIES, *window), groups, w, sigma=sigma)
            out.append(t.assign(window=f"{window[0]} to {window[1]}", sigma=sigma))
    df = pd.concat(out, ignore_index=True)
    df.to_csv(ROOT / "results" / "jensen_gap.csv", index=False)
    return df


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--ce", help="CE Interview folder, to compute and plot the Jensen gap")
    args = p.parse_args()
    FIGS.mkdir(parents=True, exist_ok=True)
    info = json.loads((BENCH / "summary.json").read_text())

    fig_constant_factor(pd.read_csv(BENCH / "constant_factor.csv"))
    fig_scaling(pd.read_csv(BENCH / "scaling.csv"))
    go = pd.read_csv(BENCH / "group_order.csv")
    fig_by_variant(go, "H", "households H (G = 5 income quintiles, I = 169, T = 12)",
                   "Group means: order and storage of A", "group_order")
    fig_by_variant(pd.read_csv(BENCH / "density.csv"), "G", "groups G (density of A = 1/G; H = 10,000)",
                   "Dense vs sparse A as groups multiply", "density")
    rep = info["replicates"]
    fig_by_variant(
        pd.read_csv(BENCH / "replicates.csv"), "C",
        f"price columns C = 3 formulas × T months ({rep['rows']:,} group-replicate rows)",
        "Replicate-weight workload: which order wins depends on C", "replicates",
        vlines=((rep["crossover_C_ops"], "op-count C*"), (rep["crossover_C_calibrated"], "calibrated C*")),
    )
    if args.ce:
        fig_jensen(jensen_gap_csv(args.ce).query("window == '2021-06 to 2022-06' and sigma == 1.0"))
    print(f"Figures in {FIGS}")


if __name__ == "__main__":
    main()
