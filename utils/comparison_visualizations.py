"""Random Search vs NSGA-II comparison figures.

Every figure is generated exclusively from real, already-written experiment
output - never from recomputed, re-simulated or hand-adjusted values:

- ``experiments/results/baseline_summary.csv``                (Random Search, 2026-11-22)
- ``experiments/results/baseline_archive_seed{1..10}_*.csv``
- ``experiments/results/baseline_history_seed{1..10}_*.csv``
- ``experiments/results/nsga2/nsga2_summary.csv``             (NSGA-II, 2026-12-07)
- ``experiments/results/nsga2/nsga2_archive_seed{1..10}_*.csv``
- ``experiments/results/nsga2/nsga2_history_seed{1..10}_*.csv``

Hypervolume is always obtained through ``utils.metrics``, which delegates to
the official ``combine_scores`` (reference point ``[1.2, 1.4]``, score
``-HV * 10000``). Pooled global fronts are built with the project's own
``optimizer.archive.ParetoArchive`` - never a second dominance
implementation. Convergence curves are produced by the replay method
``docs/BENCHMARKING_PROTOCOL.md`` Section 10 prescribes: feed a run's
per-evaluation history, in original order, through a fresh archive and
record the official Hypervolume after each evaluation.

This module exists so the comparison figures have a single checked-in,
re-runnable generator - the gap ``docs/VISUALIZATIONS.md`` Section 7
records for the four original Random Search figures.

Run from the project root (the evaluator is imported for scoring, and it
resolves its dataset path relative to the working directory):

    python -m utils.comparison_visualizations
"""
from __future__ import annotations

import ast
import csv
import glob
import os
import statistics as st
import sys
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from optimizer.archive import ParetoArchive
from utils import metrics

# --- Palette: slots 1 and 2 of the validated categorical theme ----------
# node scripts/validate_palette.js "#257de0,#f47230" --mode light
#   Lightness band PASS | chroma floor PASS
#   CVD separation PASS (worst adjacent dE 26.6 protan, 31.8 tritan)
#   Normal-vision floor PASS (dE 35.2)
#   Contrast WARN for #f47230 (2.88:1) -> discharged by the legend plus
#   direct labels that every figure below carries.
C_RS = "#257de0"      # Random Search
C_NG = "#f47230"      # NSGA-II
INK = "#191919"
INK_MUTED = "#666666"
GRID = "#e6e6e6"
SURFACE = "#ffffff"

SEEDS = list(range(1, 11))
RESULTS = os.path.join("experiments", "results")
NSGA2_RESULTS = os.path.join(RESULTS, "nsga2")
IMAGE_DIR = os.path.join("images", "comparison")

REF_F1, REF_F2 = 1.2, 1.4


# ---------------------------------------------------------------------------
# Loading (read-only)
# ---------------------------------------------------------------------------


def _one(pattern: str) -> str:
    matches = sorted(glob.glob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected exactly one file for {pattern!r}, got {matches}")
    return matches[0]


def load_summary(path: str) -> List[dict]:
    rows = [r for r in csv.DictReader(open(path, encoding="utf-8"))
            if int(r["seed"]) in SEEDS]
    rows.sort(key=lambda r: int(r["seed"]))
    if len(rows) != len(SEEDS):
        raise ValueError(f"{path}: expected {len(SEEDS)} seed rows, got {len(rows)}")
    return rows


def load_archive(path: str) -> List[dict]:
    """Load an archive CSV, restoring the genuine int type of the trailing
    integer genes (a float round-trip there has broken evaluator calls
    before - see docs/VISUALIZATIONS.md)."""
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    if not rows:
        return []
    gene_cols = sorted((c for c in rows[0] if c.startswith("x")), key=lambda c: int(c[1:]))
    n_cont = len(gene_cols) - 10
    out = []
    for r in rows:
        chromosome = tuple(
            float(r[c]) if i < n_cont else int(float(r[c]))
            for i, c in enumerate(gene_cols)
        )
        out.append({
            "chromosome": chromosome,
            "f1": float(r["f1"]), "f2": float(r["f2"]),
            "c1": float(r["c1"]), "c2": float(r["c2"]),
        })
    return out


def load_history(path: str) -> List[dict]:
    out = []
    for r in csv.DictReader(open(path, encoding="utf-8")):
        if r.get("invalid", "").strip().lower() == "true":
            continue
        out.append({
            "chromosome": ast.literal_eval(r["chromosome"]),
            "f1": float(r["f1"]), "f2": float(r["f2"]),
            "c1": float(r["c1"]), "c2": float(r["c2"]),
        })
    return out


def pooled_front(points: Sequence[dict]) -> ParetoArchive:
    archive = ParetoArchive()
    for p in points:
        archive.try_insert(list(p["chromosome"]), p["f1"], p["f2"], p["c1"], p["c2"])
    return archive


def convergence_curve(history: Sequence[dict]) -> List[float]:
    """Official Hypervolume after each evaluation, by replaying `history`
    in its original order through one fresh archive (protocol Section 10)."""
    archive = ParetoArchive()
    curve = []
    for p in history:
        archive.try_insert(list(p["chromosome"]), p["f1"], p["f2"], p["c1"], p["c2"])
        curve.append(metrics.hypervolume(archive.objective_points()))
    return curve


# ---------------------------------------------------------------------------
# Shared styling
# ---------------------------------------------------------------------------


def _style_axes(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(GRID)
    ax.tick_params(colors=INK_MUTED, labelsize=9)
    return ax


def _new_axes(figsize=(8.0, 5.0)):
    fig, ax = plt.subplots(figsize=figsize, dpi=150)
    fig.patch.set_facecolor(SURFACE)
    _style_axes(ax)
    return fig, ax


def _finish(fig, ax, title: str, subtitle: str, out_path: str) -> str:
    ax.set_title(title, color=INK, fontsize=12.5, fontweight="bold", loc="left", pad=16)
    ax.text(0.0, 1.015, subtitle, transform=ax.transAxes,
            color=INK_MUTED, fontsize=9.0, va="bottom", ha="left")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return out_path


# ---------------------------------------------------------------------------
# Figure 1 - pooled Pareto fronts
# ---------------------------------------------------------------------------


def plot_pareto_fronts(rs_points, ng_points, out_path: str) -> dict:
    rs = sorted(((e.f1, e.f2) for e in pooled_front(rs_points).entries))
    ng = sorted(((e.f1, e.f2) for e in pooled_front(ng_points).entries))

    # Points with f1 >= 1.2 or f2 >= 1.4 do not dominate the reference point
    # and are discarded by the official combine_scores(), so the scoring
    # region is the honest frame. The count excluded is stated on the figure.
    def scoring(pts):
        return [p for p in pts if p[0] < REF_F1 and p[1] < REF_F2]
    rs_in, ng_in = scoring(rs), scoring(ng)
    off = (len(rs) - len(rs_in)) + (len(ng) - len(ng_in))

    fig, ax = _new_axes()
    ax.axvline(REF_F1, color=INK_MUTED, linestyle=":", linewidth=1.2, zorder=1)
    ax.text(REF_F1, 0.02, " reference f1 = 1.2 ", color=INK_MUTED, fontsize=8.5,
            va="bottom", ha="right", rotation=90, zorder=6)

    for pts, color, label in ((rs_in, C_RS, "Random Search"), (ng_in, C_NG, "NSGA-II")):
        xs = [p[0] for p in pts]
        ys = [p[1] for p in pts]
        # An attainment front is a step function, not a smooth curve.
        ax.step(xs, ys, where="post", color=color, linewidth=2.0, alpha=0.6, zorder=3)
        ax.scatter(xs, ys, s=46, facecolor=color, edgecolor=SURFACE,
                   linewidth=2.0, zorder=4, label=f"{label} ({len(pts)} scoring pts)")

    lo = min(p[0] for p in rs_in + ng_in)
    ax.set_xlim(lo - 0.015, REF_F1 + 0.03)
    ax.set_ylim(-0.04, 1.45)

    # Selective direct labels, placed at each front's own best-f1 point.
    for pts, color, label, dy in ((rs_in, C_RS, "Random Search", 14),
                                  (ng_in, C_NG, "NSGA-II", -18)):
        x, y = min(pts)
        ax.annotate(label, (x, y), textcoords="offset points", xytext=(10, dy),
                    color=INK, fontsize=9.5, fontweight="bold", zorder=6)

    ax.set_xlabel("f1 - communications cost (lower is better)", color=INK, fontsize=10)
    ax.set_ylabel("f2 - infrastructure cost (lower is better)", color=INK, fontsize=10)
    # Upper-right is the empty quadrant here; upper-left collides with the
    # direct labels sitting on each front's best-f1 endpoint.
    ax.legend(frameon=False, fontsize=9.5, labelcolor=INK, loc="upper right")

    return {
        "path": _finish(
            fig, ax,
            "Pooled global Pareto fronts, 10 seeds x 150 evaluations each",
            f"Scoring region only: {off} further point(s) have f1 >= 1.2 and are "
            "discarded by the official scorer.",
            out_path,
        ),
        "rs_front_size": len(rs),
        "nsga2_front_size": len(ng),
    }


# ---------------------------------------------------------------------------
# Figure 2 - Hypervolume convergence
# ---------------------------------------------------------------------------


def plot_convergence(rs_curves, ng_curves, out_path: str) -> dict:
    fig, (ax_top, ax_bot) = plt.subplots(
        2, 1, figsize=(8.0, 7.4), dpi=150, gridspec_kw={"height_ratios": [1.0, 1.15]}
    )
    fig.patch.set_facecolor(SURFACE)
    _style_axes(ax_top)
    _style_axes(ax_bot)

    series = ((rs_curves, C_RS, "Random Search"), (ng_curves, C_NG, "NSGA-II"))
    stats = {}
    for curves, color, label in series:
        n = min(len(c) for c in curves)
        x = list(range(1, n + 1))
        mean = [st.mean([c[i] for c in curves]) for i in range(n)]
        sd = [st.stdev([c[i] for c in curves]) for i in range(n)]
        # Hypervolume is bounded below by 0, so a symmetric band must be
        # clipped rather than drawn into impossible territory.
        lo = [max(0.0, m - s) for m, s in zip(mean, sd)]
        hi = [m + s for m, s in zip(mean, sd)]
        stats[label] = (x, mean, lo, hi, color)

    for label, (x, mean, lo, hi, color) in stats.items():
        ax_top.fill_between(x, lo, hi, color=color, alpha=0.15, linewidth=0, zorder=2)
        ax_top.plot(x, mean, color=color, linewidth=2.0, zorder=3, label=label)
    ax_top.axvline(30, color=INK_MUTED, linestyle=":", linewidth=1.2, zorder=1)
    ax_top.set_ylim(0, None)
    ax_top.set_ylabel("Official Hypervolume", color=INK, fontsize=10)
    ax_top.set_xlabel("Evaluations", color=INK, fontsize=9.5)
    ax_top.legend(frameon=False, fontsize=9.5, labelcolor=INK, loc="lower right")
    ax_top.set_title("Full run", color=INK_MUTED, fontsize=9.5, loc="right", pad=4)

    # Zoom: after the shared initial population, where the curves diverge.
    start = 30
    for label, (x, mean, lo, hi, color) in stats.items():
        xs = x[start:]
        ax_bot.fill_between(xs, lo[start:], hi[start:], color=color, alpha=0.15,
                            linewidth=0, zorder=2)
        ax_bot.plot(xs, mean[start:], color=color, linewidth=2.0, zorder=3)
        ax_bot.annotate(label, (xs[-1], mean[-1]), textcoords="offset points",
                        xytext=(-4, 10 if label == "NSGA-II" else -16),
                        color=INK, fontsize=9.5, fontweight="bold",
                        ha="right", zorder=6)
    ax_bot.set_xlabel("Evaluations", color=INK, fontsize=10)
    ax_bot.set_ylabel("Official Hypervolume", color=INK, fontsize=10)
    ax_bot.set_title("Zoom: evaluations 31-150", color=INK_MUTED, fontsize=9.5,
                     loc="right", pad=4)

    ax_top.text(
        0.0, -0.30,
        "Evaluations 1-30 are identical by construction: both algorithms draw the same "
        "initial chromosomes from the same seed,\nso any divergence after the dotted line "
        "is attributable to the search strategy alone.",
        transform=ax_top.transAxes, color=INK_MUTED, fontsize=8.5, va="top", ha="left",
    )

    ax_bot.set_title("Zoom: evaluations 31-150", color=INK_MUTED, fontsize=9.5,
                     loc="right", pad=4)
    fig.suptitle("Hypervolume convergence, mean of 10 seeds (band = +/-1 sample std)",
                 color=INK, fontsize=12.5, fontweight="bold", x=0.02, ha="left", y=0.985)
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(out_path, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    return {"path": out_path}


# ---------------------------------------------------------------------------
# Figure 3 - per-seed Hypervolume (paired)
# ---------------------------------------------------------------------------


def plot_hv_across_seeds(rs_hv, ng_hv, out_path: str) -> dict:
    fig, ax = _new_axes(figsize=(8.0, 5.2))
    y = list(range(len(SEEDS)))

    for i, (a, b) in enumerate(zip(rs_hv, ng_hv)):
        ax.plot([a, b], [i, i], color=INK_MUTED, linewidth=1.2, alpha=0.6, zorder=2)
    ax.scatter(rs_hv, y, s=64, facecolor=C_RS, edgecolor=SURFACE, linewidth=2.0,
               zorder=4, label="Random Search")
    ax.scatter(ng_hv, y, s=64, facecolor=C_NG, edgecolor=SURFACE, linewidth=2.0,
               zorder=4, label="NSGA-II")

    ax.set_yticks(y)
    ax.set_yticklabels([f"seed {s}" for s in SEEDS])
    ax.invert_yaxis()
    ax.set_xlabel("Official Hypervolume (higher is better)", color=INK, fontsize=10)
    ax.legend(frameon=False, fontsize=9.5, labelcolor=INK, loc="lower right")

    wins = sum(1 for a, b in zip(rs_hv, ng_hv) if b > a)
    return {"path": _finish(
        fig, ax,
        "Per-seed Hypervolume, identical 150-evaluation budget",
        f"Paired by seed; NSGA-II higher in {wins} of {len(SEEDS)} seeds.",
        out_path,
    ), "wins": wins}


# ---------------------------------------------------------------------------
# Figure 4 - feasibility rate
# ---------------------------------------------------------------------------


def plot_feasibility(rs_rate, ng_rate, out_path: str) -> dict:
    fig, ax = _new_axes()
    x = list(range(len(SEEDS)))
    w = 0.38

    ax.bar([i - w / 2 - 0.01 for i in x], [100 * v for v in rs_rate], width=w,
           color=C_RS, edgecolor=SURFACE, linewidth=2.0, zorder=3,
           label="Random Search")
    ax.bar([i + w / 2 + 0.01 for i in x], [100 * v for v in ng_rate], width=w,
           color=C_NG, edgecolor=SURFACE, linewidth=2.0, zorder=3, label="NSGA-II")

    for rate, color, dy in ((rs_rate, C_RS, 0), (ng_rate, C_NG, 0)):
        mean = 100 * st.mean(rate)
        ax.axhline(mean, color=color, linestyle="--", linewidth=1.3, alpha=0.8, zorder=2)
        ax.annotate(f"mean {mean:.1f}%", (len(SEEDS) - 0.4, mean),
                    textcoords="offset points", xytext=(8, dy), color=INK,
                    fontsize=9.0, fontweight="bold", va="center", zorder=6)

    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in SEEDS])
    ax.set_xlabel("Seed", color=INK, fontsize=10)
    ax.set_ylabel("Feasible evaluations (% of 150)", color=INK, fontsize=10)
    ax.set_ylim(0, 100)
    ax.legend(frameon=False, fontsize=9.5, labelcolor=INK, loc="upper left", ncol=2)

    return {"path": _finish(
        fig, ax,
        "Feasibility rate per seed",
        "Feasible means c1 <= 0 and c2 <= 0, as determined by the official evaluator.",
        out_path,
    )}


# ---------------------------------------------------------------------------
# Figure 5 - runtime (explicitly NOT an algorithmic comparison)
# ---------------------------------------------------------------------------


def plot_runtime(rs_elapsed, ng_elapsed, out_path: str) -> dict:
    fig, ax = _new_axes()
    x = list(range(len(SEEDS)))

    # Seeds are unordered categories: connecting them with a line would imply
    # a trend that does not exist. Markers plus a per-series mean instead.
    for vals, color, label in ((rs_elapsed, C_RS, "Random Search (measured 2026-11-22)"),
                               (ng_elapsed, C_NG, "NSGA-II (measured 2026-12-07)")):
        ax.scatter(x, vals, s=64, facecolor=color, edgecolor=SURFACE,
                   linewidth=2.0, zorder=4, label=label)
        ax.axhline(st.mean(vals), color=color, linestyle="--", linewidth=1.3,
                   alpha=0.8, zorder=2)

    ax.set_yscale("log")
    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in SEEDS])
    ax.set_xlabel("Seed", color=INK, fontsize=10)
    ax.set_ylabel("Optimization-loop wall clock (s, log scale)", color=INK, fontsize=10)
    ax.legend(frameon=False, fontsize=9.0, labelcolor=INK, loc="upper left")

    spread = max(ng_elapsed) / min(ng_elapsed)
    ax.text(
        0.5, -0.20,
        "NOT a like-for-like algorithmic comparison: the two batches were measured on "
        f"different dates, and the NSGA-II batch alone\nvaries {spread:.0f}x across an identical "
        "workload, so wall clock here reflects machine load. Both algorithms make "
        "exactly 150 evaluator calls per seed.",
        transform=ax.transAxes, color=INK_MUTED, fontsize=8.5,
        ha="center", va="top",
    )

    return {"path": _finish(
        fig, ax,
        "Wall-clock runtime per seed - reported with caveats, not a claim",
        "Measurement boundary is the optimization loop only (protocol Section 6).",
        out_path,
    ), "nsga2_spread": spread}


# ---------------------------------------------------------------------------
# Entry point
# ---------------------------------------------------------------------------


def main() -> int:
    rs_summary = load_summary(os.path.join(RESULTS, "baseline_summary.csv"))
    ng_summary = load_summary(os.path.join(NSGA2_RESULTS, "nsga2_summary.csv"))

    rs_points, ng_points = [], []
    rs_curves, ng_curves = [], []
    for s in SEEDS:
        rs_points += load_archive(_one(os.path.join(RESULTS, f"baseline_archive_seed{s}_*.csv")))
        ng_points += load_archive(_one(os.path.join(NSGA2_RESULTS, f"nsga2_archive_seed{s}_*.csv")))
        rs_curves.append(convergence_curve(
            load_history(_one(os.path.join(RESULTS, f"baseline_history_seed{s}_*.csv")))))
        ng_curves.append(convergence_curve(
            load_history(_one(os.path.join(NSGA2_RESULTS, f"nsga2_history_seed{s}_*.csv")))))

    rs_hv = [float(r["hypervolume"]) for r in rs_summary]
    ng_hv = [float(r["hypervolume"]) for r in ng_summary]
    rs_rate = [int(r["n_feasible"]) / int(r["n_evaluations"]) for r in rs_summary]
    ng_rate = [int(r["n_feasible"]) / int(r["n_evaluations"]) for r in ng_summary]
    rs_el = [float(r["elapsed_seconds"]) for r in rs_summary]
    ng_el = [float(r["elapsed_seconds"]) for r in ng_summary]

    produced = [
        plot_pareto_fronts(rs_points, ng_points,
                           os.path.join(IMAGE_DIR, "pareto_fronts_rs_vs_nsga2.png")),
        plot_convergence(rs_curves, ng_curves,
                         os.path.join(IMAGE_DIR, "hypervolume_convergence_rs_vs_nsga2.png")),
        plot_hv_across_seeds(rs_hv, ng_hv,
                             os.path.join(IMAGE_DIR, "hypervolume_across_seeds_rs_vs_nsga2.png")),
        plot_feasibility(rs_rate, ng_rate,
                         os.path.join(IMAGE_DIR, "feasibility_rate_rs_vs_nsga2.png")),
        plot_runtime(rs_el, ng_el,
                     os.path.join(IMAGE_DIR, "runtime_rs_vs_nsga2.png")),
    ]
    for info in produced:
        print("wrote", info["path"])
    return 0


if __name__ == "__main__":
    sys.exit(main())
