"""Sweep (eta1, eta2) over every distinct geometry already in the archive.

Adapted from the mechanism found in colleague repository B
(`src/geometry_cache.py`, `solver/plateau.py`): because eta affects only the
additive `-log(eta)` term on each edge, one geometry build serves an entire
grid of eta pairs, turning a single expensive evaluation into a whole curve
of Pareto points.

Why this targets our specific gap: the front diagnostic showed ~60% of the
remaining Hypervolume headroom sits at `f2 < 0.2`, where our mean `f1` was
0.949 - because those low-`f2` points came from independently-found weak
geometries. Lowering eta on a *proven-good* geometry walks it down to low
`f2` while keeping the geometry that made `f1` small.

Every sweep point is a surrogate evaluation (exact, validated to 2.2e-16).
Official evaluator calls are spent only to confirm the final archive, and
the two are counted separately.

    python -m experiments.eta_curve_sweep --grid 12 --out experiments/results/etacurve
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import time
from typing import Dict, List, Tuple

import numpy as np

from optimizer.archive import ParetoArchive, is_feasible
from utils import metrics

N_CONT = 10
ETA1_I, ETA2_I = 4, 9


def load_pool(patterns: List[str]) -> List[tuple]:
    seen, out = set(), []
    for pat in patterns:
        for p in sorted(glob.glob(pat)):
            with open(p, encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    gs = sorted((c for c in row if c.startswith("x")),
                                key=lambda c: int(c[1:]))
                    if len(gs) != 20 or "f1" not in row:
                        continue
                    try:
                        ch = tuple(float(row[c]) if i < N_CONT else int(float(row[c]))
                                   for i, c in enumerate(gs))
                        f1, f2 = float(row["f1"]), float(row["f2"])
                    except (TypeError, ValueError):
                        continue
                    if ch in seen:
                        continue
                    seen.add(ch)
                    out.append((ch, f1, f2))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--grid", type=int, default=12)
    ap.add_argument("--eta-lo", type=float, default=1.0)
    ap.add_argument("--eta-hi", type=float, default=1000.0)
    ap.add_argument("--max-geoms", type=int, default=0)
    ap.add_argument("--time-limit", type=float, default=0.0)
    ap.add_argument("--out", default="experiments/results/etacurve")
    ap.add_argument("--sources", default="experiments/results/*/*archive*.csv")
    ap.add_argument("--front", default="experiments/results/final/pooled_front_*pts_*.csv")
    args = ap.parse_args()

    import pykep as pk

    from evaluator.constellations_udp import udp
    from optimizer.eta_curve import GeometryCache, eta_grid
    from optimizer.rover_geometry import compatibility_matrix, rover_distance_matrix

    dist = rover_distance_matrix(udp.lambdas, udp.phis, pk.EARTH_RADIUS / 1000.0)
    compatible = compatibility_matrix(dist, float(udp._min_rover_dist))

    pool = load_pool([args.sources] + glob.glob(args.front))
    print(f"pooled {len(pool)} distinct chromosomes")

    base = ParetoArchive()
    for ch, f1, f2 in pool:
        base.try_insert(list(ch), f1, f2, -1.0, -1.0)
    hv0 = metrics.hypervolume(base.objective_points())
    print(f"starting front: {len(base.entries)} points, HV {hv0:.7f}")

    # One representative per geometry (everything except eta1, eta2).
    geoms: Dict[tuple, tuple] = {}
    for ch, f1, f2 in pool:
        key = tuple(v for i, v in enumerate(ch) if i not in (ETA1_I, ETA2_I))
        if key not in geoms or f1 < geoms[key][1]:
            geoms[key] = (ch, f1)
    order = sorted(geoms.values(), key=lambda t: t[1])
    if args.max_geoms:
        order = order[:args.max_geoms]
    print(f"{len(geoms)} distinct geometries; sweeping {len(order)}, "
          f"best-f1 first, {args.grid}x{args.grid} eta grid\n")

    etas = eta_grid(args.eta_lo, args.eta_hi, args.grid)
    n_surr = 0
    n_geom = 0
    found: List[tuple] = []
    t0 = time.time()

    for idx, (ch, _) in enumerate(order):
        if args.time_limit and time.time() - t0 > args.time_limit:
            print("time limit reached; stopping sweep")
            break
        cache = GeometryCache(udp, list(ch))
        if not cache.ok:
            continue
        n_geom += 1
        for a in etas:
            for b in etas:
                got = cache.evaluate_eta(a, b, compatible)
                n_surr += 1
                if got is None:
                    continue
                x, f1, f2, c2 = got
                if f1 < 1.2 and f2 < 1.4 and c2 <= 0.0:
                    found.append((tuple(x), f1, f2, c2))
        if (idx + 1) % 25 == 0:
            print(f"  {idx+1}/{len(order)} geometries | surrogate {n_surr} "
                  f"| candidates {len(found)} | {time.time()-t0:.0f}s")

    print(f"\nswept {n_geom} geometries, {n_surr} surrogate evaluations, "
          f"{len(found)} scoring candidates, {time.time()-t0:.0f}s")

    # Surrogate-predicted combined front (not an official claim yet).
    combo = ParetoArchive()
    for ch, f1, f2 in pool:
        combo.try_insert(list(ch), f1, f2, -1.0, -1.0)
    added = 0
    for ch, f1, f2, c2 in found:
        if combo.try_insert(list(ch), f1, f2, -1.0, c2):
            added += 1
    hv_pred = metrics.hypervolume(combo.objective_points())
    print(f"surrogate-predicted front: {len(combo.entries)} points, "
          f"HV {hv_pred:.7f}  ({hv_pred-hv0:+.7f}), {added} new points entered")

    os.makedirs(args.out, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    path = os.path.join(args.out, f"etacurve_candidates_{stamp}.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([f"x{i}" for i in range(20)] + ["f1", "f2", "c1", "c2"])
        for e in combo.entries:
            w.writerow(list(e.chromosome) + [e.f1, e.f2, e.c1, e.c2])
    print(f"candidate front written: {path}")
    print("NOTE: these are surrogate values. experiments.assemble_best "
          "re-evaluates the selected points with the official evaluator.")


if __name__ == "__main__":
    main()
