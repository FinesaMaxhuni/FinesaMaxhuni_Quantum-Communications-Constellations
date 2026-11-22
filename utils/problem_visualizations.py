"""Scientific visualizations of the official ESA SpOC2 "Quantum Communications
Constellations" problem, for the university project report and presentation.

Every figure in this module is produced from actual calculations performed
by the official, unmodified evaluator (`evaluator.constellations_udp`):
orbital propagation (`construct_walkers`/`construct_pos`, which call the
real SGP4 propagator), rover positions (`construct_rover_pos`), and
communication-graph connectivity (`build_graph`, and `udp.plot()` itself
for the full 3D + shortest-path rendering). Nothing here recomputes
dominance, feasibility, or Hypervolume - those remain the responsibility
of `optimizer.archive`/`utils.metrics` as in the rest of the project.

Known, documented evaluator inconsistency (see docs/PROBLEM_ANALYSIS.md):
`construct_rover_pos` treats the dataset's first column as latitude and
second as longitude (z = R*sin(lambda)), while `get_rover_constraint` uses
a different, swapped mapping for the rover-separation constraint only.
Every rover-position figure in this module uses `construct_rover_pos`'s
convention - the one that actually drives the simulated positions used
everywhere else in the evaluator (orbital propagation, the communication
graph, and the fitness function) - and is labeled as such. This module
does not alter, silently "correct," or hide that inconsistency.

No epoch is interpolated: the official time grid has exactly 11 discrete
points (`udp.jds`, `udp.n_epochs == 11`); every plotted quantity is read
directly at one of those 11 indices. Lines connecting epoch samples are
drawn only for visual readability of a trend, never implying additional
computed data between samples.

Run from the project root, with the spoc2-constellations conda
environment's Library\\bin on PATH (see docs/ENVIRONMENT_SETUP.md):

    python utils/problem_visualizations.py
"""
from __future__ import annotations

import csv
import json
import os
import sys

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if PROJECT_ROOT not in sys.path:
    sys.path.insert(0, PROJECT_ROOT)

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
import networkx as nx
import numpy as np

from evaluator.constellations_udp import udp

IMAGES_DIR = os.path.join(PROJECT_ROOT, "images")
RESULTS_DIR = os.path.join(PROJECT_ROOT, "experiments", "results")
GLOBAL_ARCHIVE_PATH = os.path.join(RESULTS_DIR, "global_pareto_archive_seeds1-10.csv")


def _ensure_dir(path: str) -> None:
    os.makedirs(path, exist_ok=True)


def _reset_style() -> None:
    """udp.plot() mutates global matplotlib/seaborn style (dark_background)
    as a side effect; reset before/after using it so our own plots are not
    silently affected."""
    plt.rcdefaults()


def _n1_n2(x) -> tuple:
    return int(x[10]) * int(x[11]), int(x[13]) * int(x[14])


def _positions_for_chromosome(x):
    """Real, official position computation - construct_walkers +
    construct_rover_pos + construct_pos, unmodified."""
    walker1, walker2 = udp.construct_walkers(x)
    rovers_idx = np.array(x[-4:]).astype(int)
    lambda0 = udp.lambdas[rovers_idx]
    phi0 = udp.phis[rovers_idx]
    rovers = udp.construct_rover_pos(lambda0, phi0)
    pos = udp.construct_pos(walker1, walker2, rovers)
    return pos


# ---------------------------------------------------------------------------
# 1. Rover positions
# ---------------------------------------------------------------------------
def plot_rover_positions(out_dir: str) -> dict:
    _ensure_dir(out_dir)
    _reset_style()
    lambdas = udp.lambdas  # radians, latitude (construct_rover_pos convention)
    phis = udp.phis  # radians, longitude

    # (a) 2D latitude/longitude scatter - the precise, data-level view.
    fig, ax = plt.subplots(figsize=(8, 5))
    ax.scatter(np.degrees(phis), np.degrees(lambdas), s=32, color="#4C72B0",
               edgecolors="black", linewidths=0.4)
    ax.set_xlabel("Longitude, phi (degrees)  [data range: 0 to 2*pi rad]")
    ax.set_ylabel("Latitude, lambda (degrees)  [data range: -pi/2 to pi/2 rad]")
    ax.set_title("All 100 Official Rover Positions (rovers.txt)")
    ax.grid(True, linewidth=0.5, alpha=0.3)
    fig.tight_layout()
    path_2d = os.path.join(out_dir, "rover_positions_latlon.png")
    fig.savefig(path_2d, dpi=200)
    plt.close(fig)

    # (b) 3D sphere view at t=0, using construct_rover_pos's own formula.
    R = udp.R_p
    x = R * np.cos(lambdas) * np.cos(phis)
    y = R * np.cos(lambdas) * np.sin(phis)
    z = R * np.sin(lambdas)

    fig = plt.figure(figsize=(7, 7))
    ax = fig.add_subplot(projection="3d")
    u, v = np.mgrid[0 : 2 * np.pi : 40j, 0 : np.pi : 24j]
    sx = R * np.cos(u) * np.sin(v)
    sy = R * np.sin(u) * np.sin(v)
    sz = R * np.cos(v)
    ax.plot_surface(sx, sy, sz, alpha=0.22, color="tab:purple", linewidth=0)
    ax.scatter(x, y, z, s=22, color="gold", edgecolors="black", linewidths=0.3)
    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    ax.set_zlabel("z (km)")
    ax.set_title("Rover Positions on the Planetary Surface at t=0\n(construct_rover_pos convention)")
    fig.tight_layout()
    path_3d = os.path.join(out_dir, "rover_positions_3d_sphere.png")
    fig.savefig(path_3d, dpi=200)
    plt.close(fig)

    return {"path_2d": path_2d, "path_3d": path_3d, "n_rovers_in_dataset": len(lambdas)}


# ---------------------------------------------------------------------------
# 2. 3D orbital configuration (constellations only, no comms overlay)
# ---------------------------------------------------------------------------
def plot_3d_constellation(x, epoch_idx: int, out_path: str, title: str) -> dict:
    _reset_style()
    pos = _positions_for_chromosome(x)
    N1, N2 = _n1_n2(x)

    fig = plt.figure(figsize=(8, 8))
    ax = fig.add_subplot(projection="3d")

    r = udp.R_p
    u, v = np.mgrid[0 : 2 * np.pi : 40j, 0 : np.pi : 24j]
    sx = r * np.cos(u) * np.sin(v)
    sy = r * np.sin(u) * np.sin(v)
    sz = r * np.cos(v)
    ax.plot_surface(sx, sy, sz, alpha=0.20, color="tab:purple", linewidth=0)

    moth_base = N1 + N2
    rover_base = N1 + N2 + udp.n_motherships

    ax.scatter(pos[:N1, epoch_idx, 0], pos[:N1, epoch_idx, 1], pos[:N1, epoch_idx, 2],
               c="red", s=40, label=f"Walker 1 ({N1} sats)")
    ax.scatter(pos[N1 : N1 + N2, epoch_idx, 0], pos[N1 : N1 + N2, epoch_idx, 1], pos[N1 : N1 + N2, epoch_idx, 2],
               c="blue", s=40, label=f"Walker 2 ({N2} sats)")
    ax.scatter(pos[moth_base : moth_base + udp.n_motherships, epoch_idx, 0],
               pos[moth_base : moth_base + udp.n_motherships, epoch_idx, 1],
               pos[moth_base : moth_base + udp.n_motherships, epoch_idx, 2],
               c="black", marker="^", s=100, label=f"Motherships ({udp.n_motherships})")
    ax.scatter(pos[rover_base:, epoch_idx, 0], pos[rover_base:, epoch_idx, 1], pos[rover_base:, epoch_idx, 2],
               c="gold", marker="*", s=160, edgecolors="black", linewidths=0.5,
               label=f"Selected rovers ({udp.n_rovers})")

    ax.set_xlabel("x (km)")
    ax.set_ylabel("y (km)")
    ax.set_zlabel("z (km)")
    ax.set_title(title)
    ax.legend(fontsize=8, loc="upper left")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return {"path": out_path, "N1": N1, "N2": N2, "epoch_idx": epoch_idx}


# ---------------------------------------------------------------------------
# 3. Communication links (reuses the evaluator's own udp.plot())
# ---------------------------------------------------------------------------
_COMM_LINK_LEGEND = [
    Line2D([0], [0], marker="1", color="red", linestyle="None", markersize=12, label="Walker 1 satellites"),
    Line2D([0], [0], marker="1", color="blue", linestyle="None", markersize=12, label="Walker 2 satellites"),
    Line2D([0], [0], marker="^", color="gray", linestyle="None", markersize=9, label="Motherships (numbered 1-7)"),
    Line2D([0], [0], marker="^", color="y", linestyle="None", markersize=9, label="Selected rovers (numbered 1-4)"),
    Line2D([0], [0], color="green", linestyle="-.", linewidth=2, label="Shortest communication path (if found)"),
]


def _annotate_official_plot(ax, epoch_idx: int) -> None:
    """Add a manual legend and a units/axis note to a figure produced by
    the official udp.plot(), which intentionally calls ax.set_axis_off()
    and provides no legend of its own - this only adds annotation on top
    of the already-rendered official figure, it does not alter any
    evaluator computation."""
    ax.legend(handles=_COMM_LINK_LEGEND, loc="upper left", fontsize=7, framealpha=0.85)
    ax.text2D(
        0.01, 0.01,
        f"Epoch {epoch_idx} of 11. Axes in km (hidden by the official\n"
        "plot() method's ax.set_axis_off()). Curves = full orbits;\n"
        "markers = propagated position at this epoch.",
        transform=ax.transAxes, fontsize=6.5, color="#333333", va="bottom",
    )


def _find_connected_and_disconnected(x, epochs=None):
    if epochs is None:
        epochs = range(1, udp.n_epochs)  # full scored range (1-10)
    pos = _positions_for_chromosome(x)
    N1, N2 = _n1_n2(x)
    eta1, eta2 = x[4], x[9]
    moth_base = N1 + N2
    rover_base = N1 + N2 + udp.n_motherships

    connected = None
    disconnected = None
    for ep in epochs:
        G, _, _ = udp.build_graph(ep, pos, N1, (eta1, eta2))
        for src in range(1, udp.n_motherships + 1):
            for dst in range(1, udp.n_rovers + 1):
                src_node = moth_base + src - 1
                dst_node = rover_base + dst - 1
                reachable = nx.has_path(G, src_node, dst_node)
                if reachable and connected is None:
                    connected = (src, dst, ep)
                if not reachable and disconnected is None:
                    disconnected = (src, dst, ep)
        if connected is not None and disconnected is not None:
            break
    return connected, disconnected


def plot_communication_link_examples(x, out_dir: str) -> dict:
    _ensure_dir(out_dir)
    connected, disconnected = _find_connected_and_disconnected(x)
    results = {"connected_example": None, "disconnected_example": None}

    # dark_mode=False: the official plot()'s dark-mode styling applies
    # plt.style.use("dark_background") *after* creating the 3D axes, which
    # (on this matplotlib version) does not retroactively restyle the
    # already-created axes background - a pre-existing quirk of the
    # official, unmodified function itself, not something we patch here.
    # Using dark_mode=False avoids that timing issue entirely and renders
    # correctly on a plain light background, which is also more suitable
    # for a printed report.
    if connected is not None:
        src, dst, ep = connected
        _reset_style()
        ax, path = udp.plot(x, src, dst, ep=ep, dark_mode=False)
        _annotate_official_plot(ax, ep)
        out_path = os.path.join(out_dir, "communication_link_connected_example.png")
        ax.figure.set_size_inches(8, 8)
        ax.figure.savefig(out_path, dpi=200)
        plt.close(ax.figure)
        _reset_style()
        results["connected_example"] = {
            "mothership": src, "rover_slot": dst, "epoch_idx": ep,
            "path_nodes": path, "path_found": len(path) > 0, "out_path": out_path,
        }

    if disconnected is not None:
        src, dst, ep = disconnected
        _reset_style()
        ax, path = udp.plot(x, src, dst, ep=ep, dark_mode=False)
        _annotate_official_plot(ax, ep)
        out_path = os.path.join(out_dir, "communication_link_unavailable_example.png")
        ax.figure.set_size_inches(8, 8)
        ax.figure.savefig(out_path, dpi=200)
        plt.close(ax.figure)
        _reset_style()
        results["disconnected_example"] = {
            "mothership": src, "rover_slot": dst, "epoch_idx": ep,
            "path_nodes": path, "path_found": len(path) > 0, "out_path": out_path,
        }

    return results


# ---------------------------------------------------------------------------
# 4. Distance analysis
# ---------------------------------------------------------------------------
def plot_distance_analysis(x, out_path: str, mothership_idx: int = 1, rover_slots=(1, 2)) -> dict:
    _reset_style()
    pos = _positions_for_chromosome(x)
    N1, N2 = _n1_n2(x)
    eta1, eta2 = x[4], x[9]
    moth_base = N1 + N2
    rover_base = N1 + N2 + udp.n_motherships
    moth_node = moth_base + mothership_idx - 1

    time_days = udp.jds - udp.jds[0]

    fig, ax = plt.subplots(figsize=(8, 5))
    data = {}
    for slot in rover_slots:
        dst_node = rover_base + slot - 1
        dists = np.array([
            np.linalg.norm(pos[moth_node, ep, :] - pos[dst_node, ep, :])
            for ep in range(udp.n_epochs)
        ])
        direct_link = np.array([
            udp.build_graph(ep, pos, N1, (eta1, eta2))[1][moth_node, dst_node] > 0
            for ep in range(udp.n_epochs)
        ])
        line, = ax.plot(time_days, dists, marker="o", markersize=4, linewidth=1.3,
                         label=f"Mothership {mothership_idx} - Rover slot {slot}")
        if direct_link.any():
            ax.scatter(time_days[direct_link], dists[direct_link], s=110, facecolors="none",
                       edgecolors=line.get_color(), linewidths=1.6, zorder=5)
        data[slot] = {"distances_km": dists.tolist(), "direct_link": direct_link.tolist()}

    ax.set_xlabel("Time since t0 (days)")
    ax.set_ylabel("Distance (km)")
    ax.set_title("Mothership-Rover Distance Over Time\n(open circles: direct line-of-sight link present in that epoch's graph)")
    ax.legend(fontsize=8)
    ax.grid(True, linewidth=0.5, alpha=0.3)
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return {"path": out_path, "mothership_idx": mothership_idx, "rover_slots": list(rover_slots), "data": data}


# ---------------------------------------------------------------------------
# 5. Communication coverage across epochs
# ---------------------------------------------------------------------------
def plot_coverage_heatmap(x, out_path: str) -> dict:
    _reset_style()
    pos = _positions_for_chromosome(x)
    N1, N2 = _n1_n2(x)
    eta1, eta2 = x[4], x[9]
    moth_base = N1 + N2
    rover_base = N1 + N2 + udp.n_motherships

    scored_epochs = list(range(1, udp.n_epochs))  # matches fitness()'s scored range
    coverage = np.zeros((udp.n_rovers, len(scored_epochs)), dtype=bool)
    for col, ep in enumerate(scored_epochs):
        G, _, _ = udp.build_graph(ep, pos, N1, (eta1, eta2))
        for r in range(udp.n_rovers):
            dst_node = rover_base + r
            coverage[r, col] = any(
                nx.has_path(G, moth_base + m, dst_node) for m in range(udp.n_motherships)
            )

    fig, ax = plt.subplots(figsize=(8, 4))
    ax.imshow(coverage, cmap="Greens", aspect="auto", vmin=0, vmax=1)
    ax.set_xticks(range(len(scored_epochs)))
    ax.set_xticklabels([str(e) for e in scored_epochs])
    ax.set_yticks(range(udp.n_rovers))
    ax.set_yticklabels([f"Rover slot {i + 1}" for i in range(udp.n_rovers)])
    ax.set_xlabel("Epoch index (scored range, 1-10)")
    ax.set_title("Rover Coverage: reachable from >=1 mothership (any number of hops)")
    for rr in range(udp.n_rovers):
        for cc in range(len(scored_epochs)):
            ax.text(cc, rr, "Y" if coverage[rr, cc] else "N", ha="center", va="center",
                     fontsize=8, color="black" if coverage[rr, cc] else "#555555")
    fig.tight_layout()
    fig.savefig(out_path, dpi=200)
    plt.close(fig)
    return {"path": out_path, "coverage": coverage.tolist(), "scored_epochs": scored_epochs}


# ---------------------------------------------------------------------------
# 6. Selected optimized solution
# ---------------------------------------------------------------------------
def load_global_archive(path: str):
    """Load archive rows, restoring the chromosome's required int/float
    split (genes 0-9 continuous, genes 10-19 integer - see
    docs/PROBLEM_ANALYSIS.md). The CSV stores every gene as text (e.g.
    "9.0" for an integer gene), so a naive float() cast on all columns
    would silently turn integer genes into floats; udp.plot() relies on
    x[10]*x[11] etc. being used directly in range(...), which fails (or
    could silently misbehave) for float Walker-count genes. This is a
    fix to our own CSV-loading code, not to the evaluator."""
    with open(path, newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        gene_cols = sorted(
            (c for c in reader.fieldnames if c.startswith("x")),
            key=lambda c: int(c[1:]),
        )
        n_cont = len(gene_cols) - udp.get_nix()
        rows = []
        for r in reader:
            chromosome = []
            for i, c in enumerate(gene_cols):
                value = float(r[c])
                chromosome.append(value if i < n_cont else int(round(value)))
            rows.append({
                "chromosome": chromosome,
                "f1": float(r["f1"]), "f2": float(r["f2"]),
                "c1": float(r["c1"]), "c2": float(r["c2"]),
                "source_seed": r["source_seed"],
            })
    return rows


def select_representative_solution(rows):
    f1s = np.array([r["f1"] for r in rows])
    f2s = np.array([r["f2"] for r in rows])
    f1n = (f1s - f1s.min()) / (f1s.max() - f1s.min())
    f2n = (f2s - f2s.min()) / (f2s.max() - f2s.min())
    dist = np.sqrt(f1n ** 2 + f2n ** 2)
    idx = int(np.argmin(dist))
    return rows[idx], idx


def main():
    report = {}

    report["rovers"] = plot_rover_positions(os.path.join(IMAGES_DIR, "rovers"))

    example_x = udp.example()
    out_dir = os.path.join(IMAGES_DIR, "orbital_configuration")
    _ensure_dir(out_dir)
    report["orbital_configuration_example"] = plot_3d_constellation(
        example_x, epoch_idx=1,
        out_path=os.path.join(out_dir, "example_solution_3d_constellation.png"),
        title="3D Orbital Configuration: Official Example Chromosome (epoch 1)",
    )

    out_dir = os.path.join(IMAGES_DIR, "communication_links")
    report["communication_links_example"] = plot_communication_link_examples(example_x, out_dir)

    out_dir = os.path.join(IMAGES_DIR, "distance_analysis")
    _ensure_dir(out_dir)
    report["distance_analysis_example"] = plot_distance_analysis(
        example_x, os.path.join(out_dir, "example_solution_distance_analysis.png")
    )

    out_dir = os.path.join(IMAGES_DIR, "coverage")
    _ensure_dir(out_dir)
    report["coverage_example"] = plot_coverage_heatmap(
        example_x, os.path.join(out_dir, "example_solution_coverage.png")
    )

    # ---- Selected optimized solution ----
    archive_rows = load_global_archive(GLOBAL_ARCHIVE_PATH)
    selected, selected_idx = select_representative_solution(archive_rows)
    selected_x = selected["chromosome"]

    verified_f1, verified_f2, verified_c1, verified_c2 = udp.fitness(selected_x)
    report["selected_solution"] = {
        "row_index_in_global_archive": selected_idx,
        "source_seed": selected["source_seed"],
        "csv_f1": selected["f1"], "csv_f2": selected["f2"],
        "csv_c1": selected["c1"], "csv_c2": selected["c2"],
        "recomputed_f1": verified_f1, "recomputed_f2": verified_f2,
        "recomputed_c1": verified_c1, "recomputed_c2": verified_c2,
        "recomputation_matches_csv": (
            abs(verified_f1 - selected["f1"]) < 1e-9 and abs(verified_f2 - selected["f2"]) < 1e-9
            and abs(verified_c1 - selected["c1"]) < 1e-9 and abs(verified_c2 - selected["c2"]) < 1e-9
        ),
        "feasible": (verified_c1 <= 0.0 and verified_c2 <= 0.0),
        "chromosome": selected_x,
    }

    out_dir = os.path.join(IMAGES_DIR, "selected_solution")
    _ensure_dir(out_dir)
    report["selected_solution"]["orbital_configuration"] = plot_3d_constellation(
        selected_x, epoch_idx=1,
        out_path=os.path.join(out_dir, "selected_solution_3d_constellation.png"),
        title="3D Orbital Configuration: Selected Pareto-Optimal Solution (epoch 1)",
    )
    report["selected_solution"]["communication_links"] = plot_communication_link_examples(selected_x, out_dir)
    report["selected_solution"]["distance_analysis"] = plot_distance_analysis(
        selected_x, os.path.join(out_dir, "selected_solution_distance_analysis.png")
    )
    report["selected_solution"]["coverage"] = plot_coverage_heatmap(
        selected_x, os.path.join(out_dir, "selected_solution_coverage.png")
    )

    print(json.dumps(report, indent=2, default=str))
    return report


if __name__ == "__main__":
    main()
