"""Figures for the Top-3 sprint. Every value is read from recorded result
files; nothing is simulated, smoothed or extrapolated.

Palette: Okabe-Ito, a published colour-vision-deficiency-safe qualitative
set, used in fixed order and never cycled. Identity is carried by direct
labels as well as colour, so no figure depends on colour alone.

    python -m utils.sprint_visualizations --out images/sprint
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
from typing import Dict, List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

BLUE, VERM, GREEN, PURPLE, ORANGE, SKY = (
    "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")
INK, MUTED, GRID = "#1A1A1A", "#5A5A5A", "#D8D8D8"
REF1, REF2 = 1.2, 1.4
T3, TCOL = 0.6444772, 0.6466246

plt.rcParams.update({
    "figure.dpi": 130, "savefig.dpi": 130, "font.size": 9,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.grid": True,
    "axes.axisbelow": True, "legend.frameon": False,
})


def read_front(path: str) -> List[Tuple[float, float]]:
    pts = []
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            f1, f2 = float(r["f1"]), float(r["f2"])
            if f1 < REF1 and f2 < REF2:
                pts.append((f1, f2))
    pts.sort()
    front, best = [], float("inf")
    for f1, f2 in pts:
        if f2 < best:
            front.append((f1, f2))
            best = f2
    return front


def hv_of(front) -> float:
    hv, prev = 0.0, REF2
    for f1, f2 in front:
        hv += (REF1 - f1) * (prev - f2)
        prev = f2
    return hv


def newest(pattern: str):
    """Most recently written match.

    Sorting these filenames as text is wrong: "1608pts" sorts before
    "679pts", so a lexicographic sort silently returns an older front.
    """
    g = glob.glob(pattern)
    return max(g, key=os.path.getmtime) if g else None


def fig_fronts(out: str) -> None:
    """Where the front moved, and what the reference point leaves out."""
    series = []
    for label, pat, colour in (
        ("NSGA-II, before rover optimization",
         "experiments/results/pilotB/hybrid_archive_*.csv", MUTED),
        ("after exact rover optimization",
         "experiments/results/polish/polished_archive_*.csv", ORANGE),
        ("steady-state search, pooled",
         "experiments/results/final/pooled_front_*pts_*.csv", BLUE),
    ):
        paths = sorted(glob.glob(pat))
        if not paths:
            continue
        pts = []
        for p in paths:
            pts.extend(read_front(p))
        pts.sort()
        front, best = [], float("inf")
        for f1, f2 in pts:
            if f2 < best:
                front.append((f1, f2)); best = f2
        series.append((label, front, colour))

    fig, ax = plt.subplots(figsize=(7.2, 4.6))
    for label, front, colour in series:
        f1 = [p[0] for p in front]; f2 = [p[1] for p in front]
        ax.step(f1, f2, where="post", color=colour, linewidth=2.0,
                label=f"{label}  (HV {hv_of(front):.4f})")
        ax.plot(f1, f2, "o", color=colour, markersize=2.6, alpha=0.65)
    ax.axvline(REF1, color=VERM, linewidth=1.4, linestyle="--")
    ax.axhline(REF2, color=VERM, linewidth=1.4, linestyle="--")
    ax.text(REF1, ax.get_ylim()[0], "  reference f1 = 1.2", color=VERM,
            fontsize=8, va="bottom")
    ax.set_xlabel("f1  (communications cost, minimize)")
    ax.set_ylabel("f2  (infrastructure cost, minimize)")
    ax.set_title("Pareto fronts: exact rover optimization moves the whole front left",
                 fontsize=10.5, loc="left")
    ax.legend(loc="upper right", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "fronts.png"))
    plt.close(fig)


def fig_hv_ladder(out: str, stages: List[Tuple[str, float]]) -> None:
    """Measured Hypervolume at each stage, against the two targets."""
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    names = [s[0] for s in stages]
    vals = [s[1] for s in stages]
    y = np.arange(len(stages))
    ax.barh(y, vals, color=[MUTED] * (len(stages) - 1) + [BLUE], height=0.62)
    for i, v in enumerate(vals):
        ax.text(v + 0.0015, i, f"{v:.7f}", va="center", fontsize=8, color=INK)
    ax.axvline(T3, color=VERM, linewidth=1.6)
    ax.axvline(TCOL, color=PURPLE, linewidth=1.6, linestyle="--")
    # the two targets are 0.0021 apart, so stack their labels vertically
    # instead of letting the rotated text overlap
    ax.annotate(f"historical 3rd  {T3:.7f}", xy=(T3, len(stages) - 0.6),
                xytext=(-8, 0), textcoords="offset points", color=VERM,
                fontsize=8, ha="right", va="center")
    ax.annotate(f"colleague  {TCOL:.7f}", xy=(TCOL, len(stages) - 1.5),
                xytext=(8, 0), textcoords="offset points", color=PURPLE,
                fontsize=8, ha="left", va="center")
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=8.5)
    ax.set_xlim(0.55, max(TCOL, max(vals)) + 0.030)
    ax.set_xlabel("official Hypervolume (reference point [1.2, 1.4])")
    ax.set_title("Measured Hypervolume by stage. Target lines are references, not results.",
                 fontsize=10.5, loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "hv_ladder.png"))
    plt.close(fig)


def fig_loss_bands(out: str) -> None:
    """Where the remaining Hypervolume sits, band by band."""
    p = newest("experiments/results/final/pooled_front_*pts_*.csv")
    if not p:
        return
    front = read_front(p)
    f1min = front[0][0]
    rows, prev = [], REF2
    for f1, f2 in front:
        slab = prev - f2
        rows.append((f1, f2, slab, (REF1 - f1) * slab, (REF1 - f1min) * slab))
        prev = f2
    bands = [(0.0, 0.05), (0.05, 0.2), (0.2, 0.4), (0.4, 0.6),
             (0.6, 0.8), (0.8, 1.0)]
    labels, got, lost, npts = [], [], [], []
    for lo, hi in bands:
        sel = [r for r in rows if lo <= r[1] < hi]
        if not sel:
            continue
        labels.append(f"[{lo:g}, {hi:g})")
        got.append(sum(r[3] for r in sel))
        lost.append(sum(r[4] - r[3] for r in sel))
        npts.append(len(sel))
    x = np.arange(len(labels))
    fig, ax = plt.subplots(figsize=(7.2, 4.2))
    ax.bar(x, got, color=BLUE, width=0.6, label="Hypervolume achieved")
    ax.bar(x, lost, bottom=np.array(got) + 0.0004, color=ORANGE, width=0.6,
           label="headroom if f1 matched its minimum")
    for i, n in enumerate(npts):
        ax.text(i, got[i] + lost[i] + 0.006, f"{n} pts", ha="center",
                fontsize=8, color=MUTED)
    ax.set_xticks(x); ax.set_xticklabels(labels)
    ax.set_xlabel("f2 band")
    ax.set_ylabel("Hypervolume contribution")
    ax.set_title("Most remaining headroom sits at low f2, where low f1 is unattainable",
                 fontsize=10.5, loc="left")
    ax.legend(loc="upper left", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, "loss_bands.png"))
    plt.close(fig)


def fig_seeds(out: str) -> None:
    """Per-seed Hypervolume of the steady-state optimizer."""
    path = "experiments/results/deep/steady_summary.csv"
    if not os.path.exists(path):
        return
    with open(path, encoding="utf-8") as fh:
        rows = list(csv.DictReader(fh))
    seeds = [int(r["seed"]) for r in rows]
    hv = [float(r["hypervolume"]) for r in rows]
    fig, ax = plt.subplots(figsize=(6.4, 4.0))
    ax.plot(seeds, hv, "o", color=BLUE, markersize=9)
    for s, v in zip(seeds, hv):
        ax.annotate(f"{v:.5f}", (s, v), textcoords="offset points",
                    xytext=(0, 10), ha="center", fontsize=8, color=INK)
    m = float(np.mean(hv))
    ax.axhline(m, color=MUTED, linewidth=1.2, linestyle=":")
    ax.text(max(seeds), m, f" mean {m:.6f}", fontsize=8, color=MUTED, va="bottom")
    ax.axhline(T3, color=VERM, linewidth=1.4)
    ax.text(min(seeds), T3, f" historical 3rd {T3:.5f}", color=VERM,
            fontsize=8, va="bottom")
    ax.set_xticks(seeds)
    ax.set_xlabel("seed"); ax.set_ylabel("official Hypervolume")
    ax.set_title("Steady-state optimizer, independent seeds, 15,000 surrogate evaluations each",
                 fontsize=10, loc="left")
    fig.tight_layout()
    fig.savefig(os.path.join(out, "seeds.png"))
    plt.close(fig)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="images/sprint")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)

    stages: List[Tuple[str, float]] = []

    def add(label, pattern):
        paths = sorted(glob.glob(pattern))
        if not paths:
            return
        pts = []
        for p in paths:
            pts.extend(read_front(p))
        pts.sort()
        front, best = [], float("inf")
        for f1, f2 in pts:
            if f2 < best:
                front.append((f1, f2)); best = f2
        stages.append((label, hv_of(front)))

    add("NSGA-II pooled (pre-sprint)", "experiments/results/hybrid/hybrid_archive_*.csv")
    add("NSGA-II, 600 evals (Pilot B)", "experiments/results/pilotB/hybrid_archive_*.csv")
    add("+ exact rover optimization", "experiments/results/polish/polished_archive_*.csv")
    add("steady-state, 3 seeds", "experiments/results/deep/*archive*.csv")
    add("+ constant-f2 refinement", "experiments/results/refined*/refined_archive_*.csv")
    nf = newest("experiments/results/final/pooled_front_*pts_*.csv")
    if nf:
        add("final pooled front", nf)

    fig_fronts(args.out)
    fig_hv_ladder(args.out, stages)
    fig_loss_bands(args.out)
    fig_seeds(args.out)
    print(f"figures written to {args.out}/")
    for n, v in stages:
        print(f"  {n:34s} HV {v:.7f}")


if __name__ == "__main__":
    main()
