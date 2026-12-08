"""Rover polish: replace every archived solution's rover genes with the
f1-optimal compatible set, then confirm with the official evaluator.

The satellite genes are untouched, so f2 is provably unchanged (it depends
only on genes 4, 9, 10, 11, 13, 14) and only f1 can move. Each polished
candidate costs exactly ONE official evaluator call; the exact optimum over
all C(100,4) = 3,921,225 rover subsets is found by surrogate, which is
counted separately and never reported as an official call.

Usage (from the project root):

    python -m experiments.rover_polish --source all --out experiments/results/polish
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import time
from typing import Dict, List, Sequence, Tuple

import numpy as np

from optimizer.archive import ParetoArchive, is_feasible
from utils import metrics

REF = (1.2, 1.4)
N_CONT = 10


def load_archive_points(pattern: str) -> List[tuple]:
    out = []
    for path in sorted(glob.glob(pattern)):
        with open(path, encoding="utf-8") as f:
            for row in csv.DictReader(f):
                genes = sorted((c for c in row if c.startswith("x")),
                               key=lambda c: int(c[1:]))
                chrom = tuple(float(row[c]) if i < N_CONT else int(float(row[c]))
                              for i, c in enumerate(genes))
                out.append((chrom, float(row["f1"]), float(row["f2"])))
    return out


def unique_satellite_configs(points: Sequence[tuple]) -> Dict[tuple, tuple]:
    """One entry per distinct satellite configuration.

    Rover optimization depends only on genes 0..15, so two solutions that
    differ solely in their rover genes share an optimum and must not be
    polished twice.
    """
    by_sat: Dict[tuple, tuple] = {}
    for chrom, f1, f2 in points:
        key = tuple(chrom[:-4])
        if key not in by_sat or f1 < by_sat[key][1]:
            by_sat[key] = (chrom, f1, f2)
    return by_sat


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", default="all",
                    help="'all' or a glob of archive CSVs")
    ap.add_argument("--out", default="experiments/results/polish")
    ap.add_argument("--limit", type=int, default=0,
                    help="polish at most N configurations (0 = no limit)")
    ap.add_argument("--front-only", action="store_true",
                    help="only polish members of the pooled non-dominated front")
    args = ap.parse_args()

    import pykep as pk

    from evaluator.constellations_udp import udp
    from optimizer.rover_f1 import RoverCostModel, optimal_rover_set
    from optimizer.rover_geometry import compatibility_matrix, rover_distance_matrix

    dist = rover_distance_matrix(udp.lambdas, udp.phis, pk.EARTH_RADIUS / 1000.0)
    compatible = compatibility_matrix(dist, float(udp._min_rover_dist))

    if args.source == "all":
        patterns = ["experiments/results/*/hybrid_archive_*.csv",
                    "experiments/results/*/*archive*.csv"]
    else:
        patterns = [args.source]
    points: List[tuple] = []
    seen = set()
    for pat in patterns:
        for p in load_archive_points(pat):
            if p[0] not in seen:
                seen.add(p[0])
                points.append(p)
    print(f"loaded {len(points)} distinct archived chromosomes")

    baseline = ParetoArchive()
    for chrom, f1, f2 in points:
        baseline.try_insert(list(chrom), f1, f2, -1.0, -1.0)
    hv_before = metrics.hypervolume(baseline.objective_points())
    print(f"pooled front BEFORE polish: {len(baseline.entries)} points, "
          f"HV {hv_before:.7f}")

    if args.front_only:
        front = {tuple(e.chromosome) for e in baseline.entries}
        points = [p for p in points if p[0] in front]
        print(f"restricted to the pooled front: {len(points)} chromosomes")

    configs = unique_satellite_configs(points)
    order = sorted(configs.values(), key=lambda t: t[1])
    if args.limit:
        order = order[:args.limit]
    print(f"{len(configs)} distinct satellite configurations; polishing {len(order)}\n")

    os.makedirs(args.out, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    detail_path = os.path.join(args.out, f"polish_detail_{stamp}.csv")
    polished_path = os.path.join(args.out, f"polished_archive_{stamp}.csv")

    n_official = 0          # official udp.fitness calls
    n_surrogate = 0         # surrogate cost-model builds (NOT official calls)
    improved = worsened = unchanged = infeasible = 0
    gains: List[float] = []
    results: List[tuple] = []
    t0 = time.time()

    with open(detail_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["idx", "f1_before", "f1_after_official", "f1_predicted",
                    "pred_abs_err", "gain", "f2", "c1", "c2", "feasible",
                    "rovers_before", "rovers_after", "bb_seconds"])
        for i, (chrom, f1_rec, f2_rec) in enumerate(order):
            try:
                model = RoverCostModel(udp, list(chrom))
                n_surrogate += 1
            except Exception as exc:                 # unpropagatable config
                print(f"  [{i}] surrogate failed: {type(exc).__name__}")
                continue
            tb = time.time()
            best, _ = optimal_rover_set(model.cost_vector(), compatible,
                                        int(udp.n_rovers))
            bb = time.time() - tb
            cand = list(chrom)
            cand[-4:] = [int(r) for r in best]
            pred = model.f1_of_set(best)
            out = udp.fitness(cand)
            n_official += 1
            f1n, f2n, c1n, c2n = float(out[0]), float(out[1]), float(out[2]), float(out[3])
            feas = is_feasible(c1n, c2n)
            gain = f1_rec - f1n
            if not feas:
                infeasible += 1
            elif gain > 1e-12:
                improved += 1
                gains.append(gain)
            elif gain < -1e-12:
                worsened += 1
            else:
                unchanged += 1
            w.writerow([i, f"{f1_rec:.10f}", f"{f1n:.10f}", f"{pred:.10f}",
                        f"{abs(pred - f1n):.3e}", f"{gain:.10f}", f"{f2n:.10f}",
                        f"{c1n:.4f}", f"{c2n:.4f}", feas,
                        tuple(int(v) for v in chrom[-4:]), tuple(int(r) for r in best),
                        f"{bb:.4f}"])
            if feas:
                results.append((tuple(cand), f1n, f2n, c1n, c2n))
            if (i + 1) % 25 == 0:
                print(f"  {i+1}/{len(order)}  official_calls={n_official}  "
                      f"improved={improved}  mean_gain="
                      f"{(sum(gains)/len(gains) if gains else 0):+.6f}  "
                      f"{time.time()-t0:.0f}s")

    # Combined archive: every original point plus every polished point.
    combined = ParetoArchive()
    for chrom, f1, f2 in points:
        combined.try_insert(list(chrom), f1, f2, -1.0, -1.0)
    for chrom, f1, f2, c1, c2 in results:
        combined.try_insert(list(chrom), f1, f2, c1, c2)
    hv_after = metrics.hypervolume(combined.objective_points())

    with open(polished_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([f"x{i}" for i in range(20)] + ["f1", "f2", "c1", "c2"])
        for e in combined.entries:
            w.writerow(list(e.chromosome) + [e.f1, e.f2, e.c1, e.c2])

    el = time.time() - t0
    print(f"\n{'='*66}\nROVER POLISH RESULT\n{'='*66}")
    print(f"official evaluator calls : {n_official}")
    print(f"surrogate model builds   : {n_surrogate}  (NOT official calls)")
    print(f"improved / unchanged / worsened / infeasible : "
          f"{improved} / {unchanged} / {worsened} / {infeasible}")
    if gains:
        print(f"f1 gain: mean {sum(gains)/len(gains):+.6f}  "
              f"max {max(gains):+.6f}  min {min(gains):+.6f}")
    print(f"pooled front BEFORE : {len(baseline.entries):3d} points  HV {hv_before:.7f}")
    print(f"pooled front AFTER  : {len(combined.entries):3d} points  HV {hv_after:.7f}")
    print(f"HV CHANGE           : {hv_after - hv_before:+.7f}")
    print(f"official score      : {-10000*hv_after:.2f}  (was {-10000*hv_before:.2f})")
    for name, target in (("historical 3rd", 0.6444772), ("colleague", 0.6466246)):
        d = hv_after - target
        print(f"  vs {name:15s} {target:.7f}: {d:+.7f} "
              f"{'ACHIEVED' if d >= 0 else 'short'}")
    print(f"wall clock {el:.0f}s\ndetail  : {detail_path}\narchive : {polished_path}")


if __name__ == "__main__":
    main()
