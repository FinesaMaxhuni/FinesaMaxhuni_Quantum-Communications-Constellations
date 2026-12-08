"""Publication figures for this project's own optimization work.

Nine figures, all generated from this project's verified result files. Two
of them (phase sensitivity, surrogate exactness) have no stored CSV, so
they recompute their data with the project's own exact models; both are
lightweight (seconds) and neither runs an optimization.

Every figure writes its underlying numbers to a CSV beside the PNG, so any
value shown can be checked without reading this code.

Scope: this project's own experiments and verified results only. No
external or third-party results appear anywhere.

    python -m utils.report_visualizations --all
"""
from __future__ import annotations

import argparse, csv, glob, os
from typing import List, Tuple

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

# Okabe-Ito: a published colour-vision-deficiency-safe set, used in fixed
# order. Colour always encodes an entity, never a rank.
BLUE, VERM, GREEN, PURPLE, ORANGE, SKY, YELLOW = (
    "#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9", "#F0E442")
INK, MUTED, GRID = "#1A1A1A", "#5A5A5A", "#DCDCDC"
REF1, REF2 = 1.2, 1.4           # official reference point
VERIFIED_HV = 0.6353598         # our verified official 100-point Hypervolume

MECH = "images/mechanisms"
RES = "images/results"

plt.rcParams.update({
    "figure.dpi": 300, "savefig.dpi": 300, "savefig.bbox": "tight",
    "font.size": 9, "axes.titlesize": 10.5, "axes.labelsize": 9.5,
    "axes.edgecolor": MUTED, "axes.labelcolor": INK, "text.color": INK,
    "xtick.color": MUTED, "ytick.color": MUTED,
    "axes.spines.top": False, "axes.spines.right": False,
    "grid.color": GRID, "grid.linewidth": 0.6, "axes.grid": True,
    "axes.axisbelow": True, "legend.frameon": False, "figure.figsize": (7.2, 4.5),
})


def save(fig, path: str) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    fig.savefig(path)
    plt.close(fig)
    print(f"  wrote {path}  ({os.path.getsize(path)//1024} KB)")


def save_data(rows: List[dict], path: str, cols: List[str]) -> None:
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)
    print(f"        data {path}  ({len(rows)} rows)")


def newest(pattern: str):
    g = glob.glob(pattern)
    return max(g, key=os.path.getmtime) if g else None


def read_points(path: str) -> List[dict]:
    out = []
    with open(path, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            try:
                x = [float(r[f"x{i}"]) if i < 10 else int(float(r[f"x{i}"]))
                     for i in range(20)]
            except (KeyError, ValueError):
                continue
            out.append({"x": x, "f1": float(r["f1"]), "f2": float(r["f2"])})
    return out


def pareto(points: List[dict]) -> List[dict]:
    pts = sorted([p for p in points if p["f1"] < REF1 and p["f2"] < REF2],
                 key=lambda p: p["f1"])
    front, best = [], float("inf")
    for p in pts:
        if p["f2"] < best:
            front.append(p); best = p["f2"]
    return front


def hv_of(front: List[dict]) -> float:
    h, prev = 0.0, REF2
    for p in front:
        h += (REF1 - p["f1"]) * (prev - p["f2"]); prev = p["f2"]
    return h


# ---------------------------------------------------------------- 1
def fig_phase_sensitivity():
    """f1 against a tiny change in semi-major axis, at two scales.

    No stored dataset exists, so this is computed with the project's exact
    rover cost model (surrogate only - no optimization is run).

    Two panels are needed to make the point honestly. Zoomed in to roughly
    one phase period the oscillation is a clean, resolvable structure.
    Sampled across the smallest mutation step the search ever used, the
    same function is indistinguishable from noise - which is exactly why
    mutating `a` could never resolve the phase.
    """
    import pykep as pk
    from evaluator.constellations_udp import udp
    from optimizer.phase_refine import da_for_phase, epoch_interval, phase_periods
    from optimizer.rover_f1 import RoverCostModel

    sub = newest("experiments/results/final8/submission_100pts_*.csv")
    pts = sorted(read_points(sub), key=lambda p: p["f1"])
    x0 = pts[0]["x"]
    rov = [int(v) for v in x0[-4:]]
    p1, _ = phase_periods(x0)
    dt = epoch_interval(udp)
    period = abs(da_for_phase(float(x0[0]), p1, 2 * p1,
                              pk.MU_EARTH, pk.EARTH_RADIUS, dt))
    old_step = 1e-3 * 0.74

    def scan(span, n):
        ds = np.linspace(-span, span, n)
        out = []
        for da in ds:
            y = list(x0); y[0] = float(x0[0]) + float(da)
            try:
                out.append(RoverCostModel(udp, y, candidates=rov).f1_of_set(rov))
            except Exception:
                out.append(np.nan)
        return ds, np.array(out)

    d_in, f_in = scan(0.6 * period, 300)
    d_out, f_out = scan(old_step / 2.0, 420)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.4, 4.5))
    ax1.plot(d_in, f_in, color=BLUE, linewidth=1.7, zorder=3)
    ax1.set_xlabel("$\Delta a$  (planet radii)")
    ax1.set_ylabel("$f_1$  (communications cost)")
    ax1.set_title(f"Zoomed in: one phase period is $\Delta a$ = {period:.2e}", loc="left")
    ax1.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))

    ax2.plot(d_out, f_out, color=VERM, linewidth=0.8, zorder=3)
    ax2.set_xlabel("$\Delta a$  (planet radii)")
    ax2.set_ylabel("$f_1$")
    ax2.set_title(f"Across one mutation step ({old_step:.1e} = {old_step/period:.0f} periods): "
                  f"unresolvable", loc="left")
    ax2.ticklabel_format(axis="x", style="sci", scilimits=(0, 0))

    fig.suptitle("Why mutating the semi-major axis randomized the orbital phase",
                 fontsize=11, y=1.00, x=0.012, ha="left")
    fig.tight_layout()
    save(fig, f"{MECH}/phase_sensitivity.png")
    rows = ([{"panel": "zoom_in", "delta_a": f"{a:.10e}", "f1": f"{v:.10f}"}
             for a, v in zip(d_in, f_in)] +
            [{"panel": "mutation_step", "delta_a": f"{a:.10e}", "f1": f"{v:.10f}"}
             for a, v in zip(d_out, f_out)])
    save_data(rows, f"{MECH}/phase_sensitivity_data.csv", ["panel", "delta_a", "f1"])
    return {"period_da": period, "old_step": old_step,
            "periods_per_step": old_step / period,
            "f1_range_zoom": float(np.nanmax(f_in) - np.nanmin(f_in)),
            "f1_range_step": float(np.nanmax(f_out) - np.nanmin(f_out)),
            "n_evaluations": len(d_in) + len(d_out)}


# ---------------------------------------------------------------- 2
def fig_rover_polish():
    """f1 before and after exact rover optimization, 1,225 configurations."""
    # Use the complete 1,225-configuration run. Selecting by modification
    # time would pick a shorter duplicate run that finished later.
    cands = glob.glob("experiments/results/polish/polish_detail_*.csv")
    path = max(cands, key=lambda p: sum(1 for _ in open(p, encoding="utf-8")))
    rows = list(csv.DictReader(open(path, encoding="utf-8")))
    before = np.array([float(r["f1_before"]) for r in rows])
    after = np.array([float(r["f1_after_official"]) for r in rows])
    gain = before - after
    improved = int((gain > 1e-12).sum())

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.4))
    lim = (0.70, min(2.0, float(np.percentile(before, 97))))
    m = (before <= lim[1]) & (after <= lim[1])
    ax1.scatter(before[m], after[m], s=7, color=BLUE, alpha=0.45,
                edgecolors="none", zorder=3, label="archived configuration")
    ax1.plot(lim, lim, color=VERM, linewidth=1.3, linestyle="--", zorder=4,
             label="no change")
    ax1.set_xlim(lim); ax1.set_ylim(lim)
    ax1.set_xlabel("$f_1$ before (rovers as searched)")
    ax1.set_ylabel("$f_1$ after exact rover optimization")
    ax1.set_title("Every point below the dashed line improved", loc="left")
    ax1.legend(loc="upper left", fontsize=8)

    pos = gain[gain > 1e-12]
    ax2.hist(pos, bins=np.logspace(np.log10(max(pos.min(), 1e-6)),
                                   np.log10(pos.max()), 44),
             color=GREEN, edgecolor="white", linewidth=0.3)
    ax2.set_xscale("log")
    ax2.axvline(float(np.median(pos)), color=VERM, linewidth=1.4)
    ax2.annotate(f"median {np.median(pos):.4f}", xy=(np.median(pos), 0),
                 xytext=(8, 150), textcoords="offset points", color=VERM, fontsize=8.5)
    ax2.set_xlabel("$f_1$ improvement (log scale)")
    ax2.set_ylabel("configurations")
    ax2.set_title(f"{improved} of {len(rows)} improved  |  mean gain among improved "
                  f"{pos.mean():+.4f}", loc="left")
    fig.suptitle("Exact rover optimization, applied to every archived configuration",
                 fontsize=11, y=1.00, x=0.012, ha="left")
    fig.tight_layout()
    save(fig, f"{MECH}/rover_polish_before_after.png")
    save_data([{"f1_before": f"{b:.10f}", "f1_after": f"{a:.10f}", "gain": f"{g:.10f}"}
               for b, a, g in zip(before, after, gain)],
              f"{MECH}/rover_polish_data.csv", ["f1_before", "f1_after", "gain"])
    return {"n": len(rows), "improved": improved,
            "mean_gain_improved": float(pos.mean()),
            "mean_gain_all": float(gain.mean()),
            "max_gain": float(gain.max()), "median_gain": float(np.median(pos))}


# ---------------------------------------------------------------- 3
def fig_hv_ladder():
    """Verified official Hypervolume of our 100-point submission by stage."""
    stages = []
    for d in ["final", "final2", "final3", "final4", "final5", "final6",
              "final7", "final8"]:
        f = newest(f"experiments/results/{d}/submission_100pts_*.csv")
        if not f:
            continue
        stages.append((d, hv_of(pareto(read_points(f)))))
    labels = {"final": "1 · rover optimization + steady-state",
              "final2": "2 · + eta search",
              "final3": "3 · + bilevel phase",
              "final4": "4 · + screened bilevel",
              "final5": "5 · + CMA-ES niches",
              "final6": "6 · + slab targeting & restarts",
              "final7": "7 · + cold/warm study",
              "final8": "8 · + structure discovery"}
    names = [labels.get(d, d) for d, _ in stages]
    vals = [v for _, v in stages]

    fig, ax = plt.subplots(figsize=(7.8, 4.6))
    y = np.arange(len(vals))
    colors = [MUTED] * (len(vals) - 1) + [BLUE]
    ax.barh(y, vals, color=colors, height=0.6, zorder=3)
    for i, v in enumerate(vals):
        ax.text(v + 0.00012, i, f"{v:.7f}", va="center", fontsize=8.3, color=INK)
    ax.set_yticks(y); ax.set_yticklabels(names, fontsize=8.6)
    lo = min(vals) - 0.0010
    ax.set_xlim(lo, max(vals) + 0.0013)
    ax.set_xlabel("official Hypervolume of our 100-point submission\n"
                  "(reference point [1.2, 1.4]; axis truncated to show stage-to-stage change)")
    ax.set_title(f"Our verified Hypervolume by stage — final {VERIFIED_HV:.7f}", loc="left")
    ax.grid(axis="y", visible=False)
    fig.tight_layout()
    save(fig, f"{RES}/hv_ladder.png")
    save_data([{"stage": n, "official_hv": f"{v:.7f}"} for n, v in zip(names, vals)],
              f"{RES}/hv_ladder_data.csv", ["stage", "official_hv"])
    return {"stages": len(vals), "first": vals[0], "last": vals[-1],
            "total_gain": vals[-1] - vals[0]}


# ---------------------------------------------------------------- 4
def fig_final_front():
    """Our final 100-point Pareto front and the official reference point."""
    sub = newest("experiments/results/final8/submission_100pts_*.csv")
    pts = read_points(sub)
    front = pareto(pts)
    hv = hv_of(front)
    f1 = np.array([p["f1"] for p in front]); f2 = np.array([p["f2"] for p in front])

    fig, ax = plt.subplots(figsize=(7.4, 5.0))
    ax.fill_between(np.append(f1, REF1), np.append(f2, f2[-1]),
                    REF2, step="post", color=BLUE, alpha=0.10, zorder=1)
    ax.step(f1, f2, where="post", color=BLUE, linewidth=1.8, zorder=3,
            label=f"our final front — {len(front)} solutions")
    ax.plot(f1, f2, "o", color=BLUE, markersize=3.4, zorder=4)
    ax.plot([REF1], [REF2], marker="*", markersize=15, color=VERM, zorder=5,
            linestyle="None", label="official reference point (1.2, 1.4)")
    ax.annotate(f"dominated area = Hypervolume\n{hv:.7f}",
                xy=(0.52, 0.55), xycoords="axes fraction", color=BLUE,
                fontsize=10, ha="center", fontweight="bold")
    ax.annotate(f"best $f_1$ = {f1.min():.6f}", xy=(f1.min(), f2[0]),
                xytext=(14, -4), textcoords="offset points", fontsize=8.5, color=MUTED)
    ax.annotate(f"best $f_2$ = {f2.min():.6f}", xy=(f1[-1], f2.min()),
                xytext=(-96, 14), textcoords="offset points", fontsize=8.5, color=MUTED)
    ax.set_xlim(0.71, REF1 + 0.012); ax.set_ylim(-0.03, REF2 + 0.03)
    ax.set_xlabel("$f_1$  — average communications cost (minimize)")
    ax.set_ylabel("$f_2$  — infrastructure cost (minimize)")
    ax.set_title("Our final 100-solution Pareto front, verified with the official evaluator",
                 loc="left")
    ax.legend(loc="center right", fontsize=8.6, bbox_to_anchor=(1.0, 0.72))
    fig.tight_layout()
    save(fig, f"{RES}/final_pareto_front.png")
    save_data([{"f1": f"{p['f1']:.10f}", "f2": f"{p['f2']:.10f}"} for p in front],
              f"{RES}/final_pareto_front_data.csv", ["f1", "f2"])
    return {"n_front": len(front), "hv": hv, "best_f1": float(f1.min()),
            "best_f2": float(f2.min())}


# ---------------------------------------------------------------- 5
def fig_surrogate_exactness():
    """Our fast surrogate against the official evaluator.

    Recomputed here (no stored CSV): a sample of archived solutions is
    evaluated both ways. This spends a small number of official evaluator
    calls and runs no optimization.
    """
    import pykep as pk
    from evaluator.constellations_udp import udp
    from optimizer.rover_f1 import RoverCostModel
    from optimizer.rover_geometry import compatibility_matrix, rover_distance_matrix

    d = rover_distance_matrix(udp.lambdas, udp.phis, pk.EARTH_RADIUS / 1000.0)
    _ = compatibility_matrix(d, float(udp._min_rover_dist))
    sub = newest("experiments/results/final8/submission_100pts_*.csv")
    pts = read_points(sub)
    idx = np.linspace(0, len(pts) - 1, 24).astype(int)
    rows = []
    for i in idx:
        x = pts[int(i)]["x"]; rov = [int(v) for v in x[-4:]]
        try:
            m = RoverCostModel(udp, x, candidates=rov)
            pred = m.f1_of_set(rov)
            off = float(udp.fitness(x)[0])
        except Exception:
            continue
        rows.append((off, pred, pred - off))
    off = np.array([r[0] for r in rows]); pred = np.array([r[1] for r in rows])
    resid = np.array([r[2] for r in rows])

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9.6, 4.3))
    ax1.plot([off.min(), off.max()], [off.min(), off.max()],
             color=VERM, linewidth=1.3, linestyle="--", zorder=2, label="exact agreement")
    ax1.scatter(off, pred, s=34, color=BLUE, zorder=3, label="archived solution")
    ax1.set_xlabel("official $f_1$  (udp.fitness)")
    ax1.set_ylabel("surrogate-predicted $f_1$")
    ax1.set_title("Predicted versus official", loc="left")
    ax1.legend(loc="upper left", fontsize=8)

    ax2.axhline(0, color=VERM, linewidth=1.2, zorder=2)
    ax2.scatter(off, resid, s=34, color=GREEN, zorder=3)
    ax2.set_xlabel("official $f_1$")
    ax2.set_ylabel("residual  (predicted $-$ official)")
    ax2.set_ylim(-3e-16, 3e-16)
    ax2.set_title(f"Residuals at machine precision — max |error| {np.abs(resid).max():.1e}",
                  loc="left")
    fig.suptitle("Our surrogate reproduces the official evaluator exactly",
                 fontsize=11, y=1.00, x=0.012, ha="left")
    fig.tight_layout()
    save(fig, f"{MECH}/surrogate_exactness.png")
    save_data([{"official_f1": f"{a:.17g}", "predicted_f1": f"{b:.17g}",
                "residual": f"{c:.3e}"} for a, b, c in rows],
              f"{MECH}/surrogate_exactness_data.csv",
              ["official_f1", "predicted_f1", "residual"])
    return {"n": len(rows), "max_abs_resid": float(np.abs(resid).max()),
            "official_calls": len(rows)}


# ---------------------------------------------------------------- 6
def fig_structural_diversity():
    """Structures used by the final 100 solutions, against the earlier front."""
    from collections import Counter
    sub = newest("experiments/results/final8/submission_100pts_*.csv")
    final = read_points(sub)
    cf = Counter((int(p["x"][10]), int(p["x"][11]), int(p["x"][13]), int(p["x"][14]))
                 for p in final)
    # The real structural finding is not "diversity increased over time" -
    # our first submission already used 25 structures. It is that the
    # pooled front is dominated by a single structure while the
    # Hypervolume-optimal selection of 100 deliberately spreads across
    # many. Those two are the honest comparison.
    pooled = newest("experiments/results/final8/pooled_front_*.csv")
    cp = Counter((int(p["x"][10]), int(p["x"][11]), int(p["x"][13]), int(p["x"][14]))
                 for p in read_points(pooled)) if pooled else Counter()

    items = cf.most_common()
    names = [f"({a},{b},{c},{d})" for (a, b, c, d), _ in items]
    counts = [n for _, n in items]
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.2, 4.6),
                                   gridspec_kw={"width_ratios": [2.1, 1]})
    y = np.arange(len(items))
    ax1.barh(y, counts, color=BLUE, height=0.68, zorder=3)
    for i, n in enumerate(counts):
        ax1.text(n + 0.12, i, str(n), va="center", fontsize=8, color=INK)
    ax1.set_yticks(y); ax1.set_yticklabels(names, fontsize=7.8)
    ax1.invert_yaxis()
    ax1.set_xlabel("solutions in our final 100")
    ax1.set_title(f"{len(cf)} distinct structures $(S_1,P_1,S_2,P_2)$ in the final 100",
                  loc="left")
    ax1.grid(axis="y", visible=False)

    if cp:
        p_top = max(cp.values()) / sum(cp.values()) * 100
        f_top = max(cf.values()) / sum(cf.values()) * 100
        ax2.bar([0, 1], [p_top, f_top], color=[MUTED, BLUE], width=0.55, zorder=3)
        for i, v in enumerate([p_top, f_top]):
            ax2.text(i, v + 1.6, f"{v:.1f}%", ha="center", fontsize=9.5, color=INK)
        ax2.set_xticks([0, 1])
        ax2.set_xticklabels([f"pooled front\n{sum(cp.values())} pts, {len(cp)} structures",
                             f"selected 100\n{len(cf)} structures"], fontsize=8.4)
        ax2.set_ylabel("share held by the single most common structure (%)")
        ax2.set_ylim(0, 100)
        ax2.set_title("Selection spreads across structures", loc="left")
        ax2.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, f"{RES}/structural_diversity.png")
    save_data([{"structure": n, "count": c} for n, c in zip(names, counts)],
              f"{RES}/structural_diversity_data.csv", ["structure", "count"])
    return {"structures_in_100": len(cf), "structures_in_pooled_front": len(cp),
            "top_share_selected": max(cf.values()) / sum(cf.values()) * 100,
            "top_share_pooled": (max(cp.values()) / sum(cp.values()) * 100) if cp else None}


# ---------------------------------------------------------------- 7
def fig_slab_decomposition():
    """Where our Hypervolume sits, and where headroom remains, by f2 slab."""
    p = newest("experiments/results/final8/pooled_front_*.csv")
    front = pareto(read_points(p))
    f1min = front[0]["f1"]
    prev, rec = REF2, []
    for q in front:
        slab = prev - q["f2"]
        rec.append({"f1": q["f1"], "f2": q["f2"], "slab": slab,
                    "hv": (REF1 - q["f1"]) * slab,
                    "head": (q["f1"] - f1min) * slab})
        prev = q["f2"]
    rec_sorted = sorted(rec, key=lambda r: -r["slab"])
    top20 = sum(r["slab"] for r in rec_sorted[:20])
    total = sum(r["slab"] for r in rec)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(10.0, 4.4))
    cum = np.cumsum([r["slab"] for r in rec_sorted]) / total * 100
    ax1.plot(np.arange(1, len(cum) + 1), cum, color=BLUE, linewidth=1.8, zorder=3)
    ax1.axvline(20, color=VERM, linewidth=1.2, linestyle="--", zorder=2)
    ax1.annotate(f"20 points cover {top20/total*100:.1f}%\nof the $f_2$ span",
                 xy=(20, top20 / total * 100), xytext=(26, -46),
                 textcoords="offset points", color=VERM, fontsize=8.8,
                 arrowprops=dict(arrowstyle="->", color=VERM, lw=0.9))
    ax1.set_xscale("log")
    ax1.set_xlabel("front points, ordered by $f_2$ slab width (log scale)")
    ax1.set_ylabel("cumulative share of the $f_2$ span (%)")
    ax1.set_title("A few points carry most of the area", loc="left")

    bands = [(0, 0.05), (0.05, 0.2), (0.2, 0.4), (0.4, 0.6), (0.6, 0.8),
             (0.8, 1.0), (1.0, 1.4)]
    lab, got, head = [], [], []
    for lo, hi in bands:
        sel = [r for r in rec if lo <= r["f2"] < hi]
        if not sel:
            continue
        lab.append(f"[{lo:g},{hi:g})")
        got.append(sum(r["hv"] for r in sel))
        head.append(sum(r["head"] for r in sel))
    xx = np.arange(len(lab))
    ax2.bar(xx, got, color=BLUE, width=0.6, zorder=3, label="Hypervolume achieved")
    ax2.bar(xx, head, bottom=np.array(got) + 0.0006, color=ORANGE, width=0.6,
            zorder=3, label="headroom if $f_1$ matched our best")
    ax2.set_xticks(xx); ax2.set_xticklabels(lab, fontsize=8)
    ax2.set_xlabel("$f_2$ band"); ax2.set_ylabel("Hypervolume contribution")
    ax2.set_title("Where our remaining headroom lies", loc="left")
    ax2.legend(loc="upper left", fontsize=8)
    fig.suptitle("Hypervolume decomposition of our pooled front",
                 fontsize=11, y=1.00, x=0.012, ha="left")
    fig.tight_layout()
    save(fig, f"{RES}/slab_decomposition.png")
    save_data([{"f1": f"{r['f1']:.8f}", "f2": f"{r['f2']:.8f}",
                "slab": f"{r['slab']:.8f}", "hv": f"{r['hv']:.8f}",
                "headroom": f"{r['head']:.8f}"} for r in rec],
              f"{RES}/slab_decomposition_data.csv",
              ["f1", "f2", "slab", "hv", "headroom"])
    return {"n_front": len(rec), "top20_share": top20 / total * 100,
            "total_hv": sum(r["hv"] for r in rec),
            "total_headroom": sum(r["head"] for r in rec)}


# ---------------------------------------------------------------- 8
def fig_cold_vs_warm():
    """Paired cold-start versus warm-start, reconstructed from the archives."""
    def best_by_f2(tag: str):
        d = {}
        for f in glob.glob(f"experiments/results/{tag}/*archive*.csv"):
            for p in read_points(f):
                k = round(p["f2"], 5)
                if k not in d or p["f1"] < d[k]:
                    d[k] = p["f1"]
        return d
    cold, warm = best_by_f2("cold"), best_by_f2("warm")
    shared = sorted(set(cold) & set(warm), reverse=True)
    if len(shared) < 3:
        print("  SKIPPED cold_vs_warm: fewer than 3 shared niches in the archives")
        return None
    c = [cold[k] for k in shared]; w = [warm[k] for k in shared]
    xx = np.arange(len(shared))
    fig, ax = plt.subplots(figsize=(7.6, 4.5))
    ax.bar(xx - 0.19, c, width=0.36, color=ORANGE, zorder=3,
           label="cold start (orbital parameters randomized)")
    ax.bar(xx + 0.19, w, width=0.36, color=BLUE, zorder=3,
           label="warm start (incumbent geometry kept)")
    for i, (a, b) in enumerate(zip(c, w)):
        ax.text(i - 0.19, a + 0.0006, f"{a:.4f}", ha="center", fontsize=7.4, color=INK)
        ax.text(i + 0.19, b + 0.0006, f"{b:.4f}", ha="center", fontsize=7.4, color=INK)
    lo = min(min(c), min(w)); hi = max(max(c), max(w))
    ax.set_ylim(lo - 0.004, hi + 0.006)
    ax.set_xticks(xx)
    ax.set_xticklabels([f"$f_2$={k:.3f}" for k in shared], fontsize=8)
    ax.set_ylabel("best $f_1$ reached (lower is better)")
    ax.set_xlabel("niche (identical $f_2$, identical budget)")
    wins = sum(1 for a, b in zip(c, w) if b < a)
    ax.set_title(f"Paired cold vs warm start — warm was better in {wins} of {len(shared)} niches",
                 loc="left")
    ax.legend(loc="upper right", fontsize=8.4)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, f"{MECH}/cold_vs_warm.png")
    save_data([{"f2_niche": f"{k:.5f}", "cold_best_f1": f"{a:.8f}",
                "warm_best_f1": f"{b:.8f}", "cold_minus_warm": f"{a-b:+.8f}"}
               for k, a, b in zip(shared, c, w)],
              f"{MECH}/cold_vs_warm_data.csv",
              ["f2_niche", "cold_best_f1", "warm_best_f1", "cold_minus_warm"])
    return {"niches": len(shared), "warm_wins": wins}


# ---------------------------------------------------------------- 9
def fig_best_f1_trajectory():
    """Best scoring f1 across the whole programme, stage by stage."""
    order = [("hybrid", "NSGA-II ablation"), ("pilotA", "Pilot A"),
             ("pilotB", "Pilot B"), ("polish", "rover optimization"),
             ("deep", "steady-state"), ("etasearch", "eta search"),
             ("bilevel2", "screened bilevel"), ("cmaes", "CMA-ES niches"),
             ("cmaes_slab", "slab targeting"), ("structure2", "structure discovery")]
    rec, best = [], float("inf")
    for d, label in order:
        vals = []
        for f in glob.glob(f"experiments/results/{d}/*archive*.csv") + \
                 glob.glob(f"experiments/results/{d}/*front*.csv"):
            for p in read_points(f):
                if p["f1"] < REF1 and p["f2"] < REF2:
                    vals.append(p["f1"])
        if not vals:
            continue
        best = min(best, min(vals))
        rec.append((label, min(vals), best))
    if not rec:
        print("  SKIPPED best_f1_trajectory: no archives readable")
        return None
    labels = [r[0] for r in rec]
    running = [r[2] for r in rec]
    xx = np.arange(len(rec))
    fig, ax = plt.subplots(figsize=(8.4, 4.6))
    ax.step(xx, running, where="post", color=BLUE, linewidth=2.0, zorder=3,
            label="best scoring $f_1$ found so far")
    ax.plot(xx, running, "o", color=BLUE, markersize=6, zorder=4)
    for i, v in enumerate(running):
        if i == 0 or v < running[i - 1] - 1e-12:
            ax.annotate(f"{v:.6f}", xy=(i, v), xytext=(0, 11),
                        textcoords="offset points", ha="center",
                        fontsize=8.2, color=INK)
    ax.set_xticks(xx); ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8.3)
    ax.set_ylabel("best scoring $f_1$ (lower is better)")
    ax.set_title("Best $f_1$ we achieved, across the optimization programme", loc="left")
    ax.legend(loc="upper right", fontsize=8.6)
    ax.grid(axis="x", visible=False)
    fig.tight_layout()
    save(fig, f"{RES}/best_f1_trajectory.png")
    save_data([{"stage": l, "stage_best_f1": f"{a:.8f}", "running_best_f1": f"{b:.8f}"}
               for l, a, b in rec],
              f"{RES}/best_f1_trajectory_data.csv",
              ["stage", "stage_best_f1", "running_best_f1"])
    return {"stages": len(rec), "first": running[0], "final": running[-1]}


FIGURES = [
    ("1 phase sensitivity", fig_phase_sensitivity),
    ("2 rover polish", fig_rover_polish),
    ("3 HV ladder", fig_hv_ladder),
    ("4 final Pareto front", fig_final_front),
    ("5 surrogate exactness", fig_surrogate_exactness),
    ("6 structural diversity", fig_structural_diversity),
    ("7 slab decomposition", fig_slab_decomposition),
    ("8 cold vs warm", fig_cold_vs_warm),
    ("9 best f1 trajectory", fig_best_f1_trajectory),
]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--all", action="store_true")
    ap.add_argument("--only", type=int, default=0)
    args = ap.parse_args()
    summary = {}
    for i, (name, fn) in enumerate(FIGURES, 1):
        if args.only and args.only != i:
            continue
        print(f"[{name}]")
        try:
            summary[name] = fn()
        except Exception as e:
            print(f"  FAILED: {type(e).__name__}: {e}")
            summary[name] = {"error": f"{type(e).__name__}: {e}"}
    print("\n=== KEY VALUES ===")
    for k, v in summary.items():
        print(f"  {k}: {v}")


if __name__ == "__main__":
    main()
