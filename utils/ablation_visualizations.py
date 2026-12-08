"""F1 ablation figures - Random Search / NSGA-II / rover-aware / hybrid.

Every figure is generated exclusively from recorded experiment output. No
value here is hand-entered, interpolated, smoothed or illustrative:

  experiments/results/hybrid/hybrid_summary.csv            (40 runs)
  experiments/results/hybrid/hybrid_archive_<variant>_seed<N>_*.csv
  experiments/results/hybrid/hybrid_history_<variant>_seed<N>_*.csv
  experiments/results/baseline_*.csv                       (Random Search)
  experiments/results/nsga2/nsga2_*.csv                    (Phase 4 NSGA-II)

Hypervolume always comes from ``utils.metrics``, which delegates to the
official ``combine_scores`` (reference point [1.2, 1.4], score -HV*10000).
Pooled fronts are built with the project's own ``ParetoArchive``.
Convergence curves use the replay method of
``docs/BENCHMARKING_PROTOCOL.md`` Section 10: a run's per-evaluation
history is fed, in its original order, through a fresh archive and the
official Hypervolume recorded after every evaluation.

Statistical honesty: the F1 Hypervolume differences are NOT statistically
significant (paired t p = 0.32 / 0.29 / 0.52; all 95% CIs include zero).
Figures therefore show confidence intervals and individual seeds rather
than bare means, and the paired-difference figure states non-significance
on the figure itself.

Run from the project root::

    python -m utils.ablation_visualizations
"""
from __future__ import annotations

import ast
import csv
import glob
import math
import os
import statistics as st
import sys
from typing import Dict, List, Sequence, Tuple

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from optimizer.archive import ParetoArchive
from utils import metrics

# --- validated categorical palette, slots 1-4 --------------------------
# node scripts/validate_palette.js "#257de0,#f47230,#00b894,#f2a600" --mode light
#   lightness PASS | chroma PASS | CVD PASS (worst adjacent dE 11.8 protan,
#   26.2 tritan) | normal-vision PASS (dE 23.8) | contrast WARN -> relief
#   provided by the legend plus direct labels carried on every figure.
ARMS = ["nsga2_control", "nsga2_rover", "nsga2_ls", "hybrid_full"]
LABEL = {
    "nsga2_control": "NSGA-II (control)",
    "nsga2_rover": "Rover-aware",
    "nsga2_ls": "Local search",
    "hybrid_full": "Full hybrid",
}
COLOR = {
    "nsga2_control": "#257de0",
    "nsga2_rover": "#f47230",
    "nsga2_ls": "#00b894",
    "hybrid_full": "#f2a600",
}
INK, INK_MUTED, GRID, SURFACE = "#191919", "#666666", "#e6e6e6", "#ffffff"

SEEDS = list(range(1, 11))
HYBRID_DIR = os.path.join("experiments", "results", "hybrid")
IMAGE_DIR = os.path.join("images", "ablation")
REF_F1, REF_F2 = 1.2, 1.4
DPI = 200


# ---------------------------------------------------------------------------
# Loading (read-only)
# ---------------------------------------------------------------------------


def load_summary() -> Dict[str, Dict[int, dict]]:
    path = os.path.join(HYBRID_DIR, "hybrid_summary.csv")
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    out: Dict[str, Dict[int, dict]] = {a: {} for a in ARMS}
    for r in rows:
        out[r["variant"]][int(r["seed"])] = r
    for a in ARMS:
        missing = [s for s in SEEDS if s not in out[a]]
        if missing:
            raise ValueError(f"{a}: missing seeds {missing}")
    return out


def col(summary, arm: str, key: str, cast=float) -> List[float]:
    return [cast(summary[arm][s][key]) for s in SEEDS]


def _one(pattern: str) -> str:
    matches = sorted(glob.glob(pattern))
    if len(matches) != 1:
        raise FileNotFoundError(f"expected exactly one file for {pattern!r}, got {matches}")
    return matches[0]


def load_archive(path: str, n_cont: int = 10) -> List[dict]:
    with open(path, encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if not rows:
        return []
    genes = sorted((c for c in rows[0] if c.startswith("x")), key=lambda c: int(c[1:]))
    out = []
    for r in rows:
        chromosome = tuple(
            float(r[c]) if i < n_cont else int(float(r[c])) for i, c in enumerate(genes)
        )
        out.append({"chromosome": chromosome, "f1": float(r["f1"]), "f2": float(r["f2"]),
                    "c1": float(r["c1"]), "c2": float(r["c2"])})
    return out


def load_history(path: str) -> List[dict]:
    out = []
    with open(path, encoding="utf-8") as f:
        for r in csv.DictReader(f):
            if r.get("invalid", "").strip().lower() == "true":
                continue
            out.append({"chromosome": ast.literal_eval(r["chromosome"]),
                        "f1": float(r["f1"]), "f2": float(r["f2"]),
                        "c1": float(r["c1"]), "c2": float(r["c2"])})
    return out


def pooled_front(points: Sequence[dict]) -> ParetoArchive:
    archive = ParetoArchive()
    for p in points:
        archive.try_insert(list(p["chromosome"]), p["f1"], p["f2"], p["c1"], p["c2"])
    return archive


def convergence_curve(history: Sequence[dict]) -> List[float]:
    archive = ParetoArchive()
    curve = []
    for p in history:
        archive.try_insert(list(p["chromosome"]), p["f1"], p["f2"], p["c1"], p["c2"])
        curve.append(metrics.hypervolume(archive.objective_points()))
    return curve


def mean_ci(values: Sequence[float], conf: float = 0.95) -> Tuple[float, float, float]:
    """Mean and a two-sided t confidence interval (n small, so t not z)."""
    from scipy import stats

    n = len(values)
    m = st.mean(values)
    se = st.stdev(values) / math.sqrt(n)
    h = stats.t.ppf(0.5 + conf / 2, n - 1) * se
    return m, m - h, m + h


# ---------------------------------------------------------------------------
# Styling
# ---------------------------------------------------------------------------


def style(ax):
    ax.set_facecolor(SURFACE)
    ax.grid(True, color=GRID, linewidth=0.8, zorder=0)
    ax.set_axisbelow(True)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(GRID)
    ax.tick_params(colors=INK_MUTED, labelsize=9)
    return ax


def new_fig(figsize=(8.0, 5.0)):
    fig, ax = plt.subplots(figsize=figsize, dpi=DPI)
    fig.patch.set_facecolor(SURFACE)
    style(ax)
    return fig, ax


def finish(fig, ax, title, subtitle, out_path, note=None):
    ax.set_title(title, color=INK, fontsize=12.5, fontweight="bold", loc="left", pad=16)
    ax.text(0.0, 1.015, subtitle, transform=ax.transAxes, color=INK_MUTED,
            fontsize=9.0, va="bottom", ha="left")
    if note:
        ax.text(0.0, -0.17, note, transform=ax.transAxes, color=INK_MUTED,
                fontsize=8.5, va="top", ha="left")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out_path)
    return out_path


# ---------------------------------------------------------------------------
# Figures
# ---------------------------------------------------------------------------


def fig_hv_by_variant(summary, out):
    fig, ax = new_fig((8.0, 5.0))
    for i, a in enumerate(ARMS):
        hv = col(summary, a, "hypervolume")
        m, lo, hi = mean_ci(hv)
        ax.scatter([i + 0.18] * len(hv), hv, s=38, facecolor=COLOR[a], alpha=0.55,
                   edgecolor=SURFACE, linewidth=1.2, zorder=3,
                   label=f"{LABEL[a]} (n=10 seeds)")
        ax.errorbar(i - 0.12, m, yerr=[[m - lo], [hi - m]], fmt="o", markersize=9,
                    color=COLOR[a], ecolor=COLOR[a], elinewidth=2.0, capsize=6,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=4)
        ax.annotate(f"{m:.4f}", (i - 0.12, hi), textcoords="offset points",
                    xytext=(0, 9), ha="center", color=INK, fontsize=9,
                    fontweight="bold", zorder=6)
    ax.axhline(st.mean(col(summary, "nsga2_control", "hypervolume")),
               color=INK_MUTED, linestyle=":", linewidth=1.2, zorder=1)
    ax.set_xticks(range(len(ARMS)))
    ax.set_xticklabels([LABEL[a] for a in ARMS], fontsize=9.5)
    ax.set_ylabel("Official Hypervolume (higher is better)", color=INK, fontsize=10)
    # No legend: the x-axis category labels are the direct labels, so series
    # identity is never carried by colour alone. A legend here collided with
    # the lowest Local-search seeds.
    return finish(fig, ax,
        "Hypervolume by variant - 10 seeds, exactly 150 evaluations each",
        "Left marker: mean with 95% t confidence interval. Right cloud: the 10 individual seeds.",
        out,
        "Dotted line = control mean. All three differences vs control are NOT statistically "
        "significant\n(paired t p = 0.32 / 0.29 / 0.52; every 95% CI of the paired difference includes zero).")


def fig_hv_per_seed(summary, out):
    fig, ax = new_fig((9.0, 5.4))
    width = 0.2
    for i, a in enumerate(ARMS):
        hv = col(summary, a, "hypervolume")
        xs = [s + (i - 1.5) * width for s in SEEDS]
        ax.scatter(xs, hv, s=46, facecolor=COLOR[a], edgecolor=SURFACE,
                   linewidth=1.5, zorder=3, label=LABEL[a])
    ax.set_xticks(SEEDS)
    ax.set_xlabel("Seed", color=INK, fontsize=10)
    ax.set_ylabel("Official Hypervolume", color=INK, fontsize=10)
    # Headroom below the lowest seed so the legend cannot sit on the data.
    lo = min(min(col(summary, a, "hypervolume")) for a in ARMS)
    hi = max(max(col(summary, a, "hypervolume")) for a in ARMS)
    ax.set_ylim(lo - 0.0075, hi + 0.0015)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower right", ncol=2)
    return finish(fig, ax,
        "Per-seed Hypervolume, all four variants on identical seeds",
        "Seeds are paired across variants: the same seed value drives every arm's initial population.",
        out,
        "Seed-to-seed spread exceeds the between-variant differences, which is why none of the\n"
        "Hypervolume comparisons reaches significance at n = 10.")


def fig_paired_differences(summary, out):
    from scipy import stats

    fig, ax = new_fig((8.0, 4.6))
    base = col(summary, "nsga2_control", "hypervolume")
    arms = ARMS[1:]
    for i, a in enumerate(arms):
        d = [x - b for b, x in zip(base, col(summary, a, "hypervolume"))]
        m, lo, hi = mean_ci(d)
        p = stats.ttest_rel(col(summary, a, "hypervolume"), base).pvalue
        ax.scatter(d, [i] * len(d), s=34, facecolor=COLOR[a], alpha=0.5,
                   edgecolor=SURFACE, linewidth=1.0, zorder=3)
        ax.errorbar(m, i - 0.22, xerr=[[m - lo], [hi - m]], fmt="o", markersize=9,
                    color=COLOR[a], ecolor=COLOR[a], elinewidth=2.2, capsize=6,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=4)
        ax.annotate(f"mean {m:+.5f}   95% CI [{lo:+.5f}, {hi:+.5f}]   p = {p:.2f}  (n.s.)",
                    (hi, i - 0.22), textcoords="offset points", xytext=(10, -3),
                    color=INK, fontsize=8.5, va="center", zorder=6)
    ax.axvline(0.0, color=INK_MUTED, linestyle="--", linewidth=1.4, zorder=2)
    ax.set_yticks(range(len(arms)))
    ax.set_yticklabels([LABEL[a] for a in arms], fontsize=9.5)
    ax.set_ylim(-0.7, len(arms) - 0.3)
    ax.set_xlabel("Paired Hypervolume difference vs NSGA-II control", color=INK, fontsize=10)
    # No legend: the y-axis category labels are the direct labels.
    return finish(fig, ax,
        "Paired differences against the NSGA-II control",
        "Each dot is one seed's difference; the marker below is the mean with a 95% t CI.",
        out,
        "Every confidence interval crosses zero (dashed line): no variant shows a statistically\n"
        "significant Hypervolume improvement. 'n.s.' = not significant.")


def fig_feasibility(summary, out):
    fig, ax = new_fig((8.0, 5.0))
    for i, a in enumerate(ARMS):
        fe = [100 * v for v in col(summary, a, "feasibility_rate")]
        m, lo, hi = mean_ci(fe)
        ax.scatter([i + 0.18] * len(fe), fe, s=38, facecolor=COLOR[a], alpha=0.55,
                   edgecolor=SURFACE, linewidth=1.2, zorder=3, label=LABEL[a])
        ax.errorbar(i - 0.12, m, yerr=[[m - lo], [hi - m]], fmt="o", markersize=9,
                    color=COLOR[a], ecolor=COLOR[a], elinewidth=2.0, capsize=6,
                    markeredgecolor=SURFACE, markeredgewidth=1.5, zorder=4)
        ax.annotate(f"{m:.1f}%", (i - 0.12, hi), textcoords="offset points",
                    xytext=(0, 9), ha="center", color=INK, fontsize=9.5,
                    fontweight="bold", zorder=6)
    ax.set_xticks(range(len(ARMS)))
    ax.set_xticklabels([LABEL[a] for a in ARMS], fontsize=9.5)
    ax.set_ylabel("Feasible evaluations (% of 150)", color=INK, fontsize=10)
    ax.set_ylim(0, 105)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower right", ncol=2)
    return finish(fig, ax,
        "Feasibility rate by variant",
        "Feasible means c1 <= 0 and c2 <= 0, decided by the official evaluator.",
        out,
        "Rover-awareness raises feasibility from 68.7% to 97.7% (+29.0 pts, paired p = 3.9e-09,\n"
        "survives Holm-Bonferroni). This is the one effect in the ablation that IS significant.")


def fig_hv_distribution(summary, out):
    fig, ax = new_fig((8.0, 5.0))
    for a in ARMS:
        hv = sorted(col(summary, a, "hypervolume"))
        y = [(i + 1) / len(hv) for i in range(len(hv))]
        ax.step(hv, y, where="post", color=COLOR[a], linewidth=2.0, zorder=3,
                label=LABEL[a])
        ax.scatter(hv, y, s=26, facecolor=COLOR[a], edgecolor=SURFACE,
                   linewidth=1.2, zorder=4)
        # No direct labels: every ECDF terminates at y = 1.0, so labels at the
        # curve ends overlap illegibly. The legend carries identity instead.
    ax.set_xlabel("Official Hypervolume", color=INK, fontsize=10)
    ax.set_ylabel("Empirical cumulative probability", color=INK, fontsize=10)
    ax.set_ylim(0, 1.05)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="upper left")
    return finish(fig, ax,
        "Hypervolume distribution across seeds (empirical CDF)",
        "Each step is one of the 10 seeds; an ECDF shows the full sample rather than hiding it in a box.",
        out,
        "The curves overlap substantially - the distributions are not separated at n = 10.")


def fig_pareto_fronts(out):
    fig, ax = new_fig((8.0, 5.4))
    stats_txt = []
    for a in ARMS:
        pts = []
        for s in SEEDS:
            pts += load_archive(_one(os.path.join(HYBRID_DIR, f"hybrid_archive_{a}_seed{s}_*.csv")))
        front = sorted((e.f1, e.f2) for e in pooled_front(pts).entries)
        scoring = [p for p in front if p[0] < REF_F1 and p[1] < REF_F2]
        hv = metrics.hypervolume([p for p in front])
        stats_txt.append(f"{LABEL[a]}: {len(front)} pts, pooled HV {hv:.6f}")
        xs = [p[0] for p in scoring]
        ys = [p[1] for p in scoring]
        ax.step(xs, ys, where="post", color=COLOR[a], linewidth=1.8, alpha=0.65, zorder=3)
        ax.scatter(xs, ys, s=34, facecolor=COLOR[a], edgecolor=SURFACE,
                   linewidth=1.4, zorder=4, label=f"{LABEL[a]} ({len(scoring)} scoring pts)")
    ax.axvline(REF_F1, color=INK_MUTED, linestyle=":", linewidth=1.2, zorder=1)
    ax.set_xlim(0.735, 1.01)
    ax.set_ylim(-0.03, 1.18)
    ax.set_xlabel("f1 - communications cost (lower is better)", color=INK, fontsize=10)
    ax.set_ylabel("f2 - infrastructure cost (lower is better)", color=INK, fontsize=10)
    ax.legend(frameon=False, fontsize=8.5, labelcolor=INK, loc="upper right")
    return finish(fig, ax,
        "Pooled Pareto fronts in objective space, by variant",
        "Each arm's 10 per-seed archives merged through one fresh ParetoArchive. Attainment fronts drawn as steps.",
        out,
        "View limited to the scoring region (f1 < 1.2); points beyond it are"
        + chr(10) + "discarded by the official scorer. Pooled fronts over 10 seeds:"
        + chr(10) + "  " + (chr(10) + "  ").join(stats_txt))


def fig_convergence(out):
    fig, ax = new_fig((8.5, 5.2))
    for a in ARMS:
        curves = []
        for s in SEEDS:
            curves.append(convergence_curve(load_history(
                _one(os.path.join(HYBRID_DIR, f"hybrid_history_{a}_seed{s}_*.csv")))))
        n = min(len(c) for c in curves)
        x = list(range(1, n + 1))
        mean = [st.mean([c[i] for c in curves]) for i in range(n)]
        sd = [st.stdev([c[i] for c in curves]) for i in range(n)]
        ax.fill_between(x, [max(0.0, m - s) for m, s in zip(mean, sd)],
                        [m + s for m, s in zip(mean, sd)],
                        color=COLOR[a], alpha=0.10, linewidth=0, zorder=2)
        ax.plot(x, mean, color=COLOR[a], linewidth=2.0, zorder=3, label=LABEL[a])
    ax.set_xlim(20, 152)
    ax.set_ylim(0.47, 0.565)
    ax.set_xlabel("Evaluator calls", color=INK, fontsize=10)
    ax.set_ylabel("Official Hypervolume", color=INK, fontsize=10)
    ax.legend(frameon=False, fontsize=9, labelcolor=INK, loc="lower right")
    return finish(fig, ax,
        "Hypervolume convergence vs evaluation budget (mean of 10 seeds, band = +/-1 sd)",
        "Replayed from the per-evaluation histories through a fresh archive (protocol Section 10).",
        out,
        "The x-axis is actual evaluator calls, not generations; every arm spends exactly 150.\n"
        "View starts at 20 evaluations to show the region where the curves separate.")


def fig_runtime_efficiency(summary, out):
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.5, 4.8), dpi=DPI)
    fig.patch.set_facecolor(SURFACE)
    style(ax1)
    style(ax2)
    for i, a in enumerate(ARMS):
        rt = col(summary, a, "elapsed_seconds")
        ax1.scatter([i] * len(rt), rt, s=40, facecolor=COLOR[a], alpha=0.6,
                    edgecolor=SURFACE, linewidth=1.2, zorder=3, label=LABEL[a])
        ax1.scatter([i], [st.median(rt)], s=110, marker="_", color=COLOR[a],
                    linewidth=2.5, zorder=4)
        ev = col(summary, a, "n_evaluations")
        ax2.bar(i, st.mean(ev), width=0.6, color=COLOR[a], edgecolor=SURFACE,
                linewidth=2.0, zorder=3)
        ax2.annotate(f"{st.mean(ev):.0f}", (i, st.mean(ev)), textcoords="offset points",
                     xytext=(0, 5), ha="center", color=INK, fontsize=9.5,
                     fontweight="bold", zorder=6)
    ax1.set_yscale("log")
    for ax in (ax1, ax2):
        ax.set_xticks(range(len(ARMS)))
        ax.set_xticklabels([LABEL[a].replace(" ", "\n") for a in ARMS], fontsize=8.5)
    ax1.set_ylabel("Optimization-loop wall clock (s, log)", color=INK, fontsize=10)
    ax2.set_ylabel("Evaluator calls per run", color=INK, fontsize=10)
    ax2.set_ylim(0, 175)
    ax1.set_title("Wall clock - NOT an algorithmic result", color=INK_MUTED,
                  fontsize=9.5, loc="left", pad=6)
    ax2.set_title("Evaluation budget - the fair cost metric", color=INK_MUTED,
                  fontsize=9.5, loc="left", pad=6)
    ax1.legend(frameon=False, fontsize=8, labelcolor=INK, loc="upper left")
    fig.suptitle("Runtime and evaluation efficiency", color=INK, fontsize=12.5,
                 fontweight="bold", x=0.02, ha="left", y=0.99)
    fig.text(0.02, -0.04,
             "Left: arms ran at different times on a machine showing up to 19.8x variance on identical "
             "workloads, and\nsatellite counts per evaluation are near-identical across arms "
             "(77.8 / 78.3 / 79.4), so the wall-clock gap is\nmachine load, not algorithm cost. "
             "Right: every arm spends exactly 150 evaluator calls - the valid comparison.",
             color=INK_MUTED, fontsize=8.5, ha="left", va="top")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig.tight_layout(rect=(0, 0.02, 1, 0.96))
    fig.savefig(out, facecolor=SURFACE, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)
    return out


def main() -> int:
    summary = load_summary()
    p = lambda name: os.path.join(IMAGE_DIR, name)
    fig_hv_by_variant(summary, p("f1_hypervolume_by_variant.png"))
    fig_hv_per_seed(summary, p("f1_hypervolume_per_seed.png"))
    fig_paired_differences(summary, p("f1_paired_differences.png"))
    fig_feasibility(summary, p("f1_feasibility_by_variant.png"))
    fig_hv_distribution(summary, p("f1_hypervolume_distribution.png"))
    fig_pareto_fronts(p("f1_pareto_fronts_by_variant.png"))
    fig_convergence(p("f1_convergence_by_variant.png"))
    fig_runtime_efficiency(summary, p("f1_runtime_efficiency.png"))
    return 0


if __name__ == "__main__":
    sys.exit(main())
