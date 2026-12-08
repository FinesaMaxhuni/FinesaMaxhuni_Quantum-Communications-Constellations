"""(1+1)-ES refinement of a front at exactly constant f2.

The key structural fact: f2 = (eta1*S1*P1 + eta2*S2*P2)/100000 depends on
only six genes (4, 9, 10, 11, 13, 14). The other ten satellite genes

    a1, e1, i1, w1, F1   and   a2, e2, i2, w2, F2
    (indices 0,1,2,3,12        and 5,6,7,8,15)

are **f2-neutral**. Changing them moves f1 while leaving f2 bit-identical,
so any f1 improvement found this way is a pure Hypervolume gain: the point
keeps its slab and the slab gets taller.

Because the surrogate is exact and costs ~0.085 s, the search runs entirely
without official evaluator calls. Official calls are spent only to confirm
improvements, and the reported Hypervolume always comes from officially
evaluated points.

    python -m experiments.refine_front --archive <csv> --steps 250 \
        --out experiments/results/refined
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import time
from typing import List, Tuple

import numpy as np

from optimizer.archive import ParetoArchive, is_feasible
from utils import metrics

N_CONT = 10
FREE_CONT = (0, 1, 2, 3, 5, 6, 7, 8)     # a, e, i, w for both walkers
FREE_INT = (12, 15)                      # F1, F2 - phasing, f2-neutral
REF1, REF2 = 1.2, 1.4


def load_points(spec: str) -> List[tuple]:
    paths = sorted(glob.glob(spec)) if not os.path.isdir(spec) else \
        sorted(glob.glob(os.path.join(spec, "*archive*.csv")))
    seen, out = set(), []
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                gs = sorted((c for c in row if c.startswith("x")),
                            key=lambda c: int(c[1:]))
                if len(gs) != 20:
                    continue
                ch = tuple(float(row[c]) if i < N_CONT else int(float(row[c]))
                           for i, c in enumerate(gs))
                if ch in seen:
                    continue
                seen.add(ch)
                out.append((ch, float(row["f1"]), float(row["f2"])))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--archive", required=True)
    ap.add_argument("--steps", type=int, default=250)
    ap.add_argument("--out", default="experiments/results/refined")
    ap.add_argument("--time-limit", type=float, default=0.0)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--shard", type=int, default=0,
                    help="this worker's index, 0-based")
    ap.add_argument("--of", type=int, default=1,
                    help="total number of workers; the front is split round-robin "
                         "AFTER ordering by slab width, so every shard gets a mix "
                         "of high- and low-value points")
    args = ap.parse_args()

    import pykep as pk

    from evaluator.constellations_udp import udp
    from optimizer.rover_f1 import RoverCostModel, optimal_rover_set
    from optimizer.rover_geometry import compatibility_matrix, rover_distance_matrix
    from optimizer.steady_state import f2_of

    dist = rover_distance_matrix(udp.lambdas, udp.phis, pk.EARTH_RADIUS / 1000.0)
    compatible = compatibility_matrix(dist, float(udp._min_rover_dist))
    lb, ub = udp.get_bounds()
    k_rov = int(udp.n_rovers)
    rng = np.random.default_rng(args.seed)

    pts = load_points(args.archive)
    print(f"loaded {len(pts)} points from {args.archive}")
    base = ParetoArchive()
    for ch, f1, f2 in pts:
        base.try_insert(list(ch), f1, f2, -1.0, -1.0)
    front = list(base.entries)
    hv0 = metrics.hypervolume(base.objective_points())
    print(f"starting front: {len(front)} points, HV {hv0:.7f}\n")

    # Order by slab width: improving a point's f1 gains (slab width * delta f1),
    # so the widest slabs are worth the most refinement effort.
    ordered = sorted(front, key=lambda e: e.f1)
    slab = {}
    prev = REF2
    for e in ordered:
        slab[id(e)] = max(prev - e.f2, 0.0)
        prev = e.f2
    ordered.sort(key=lambda e: slab[id(e)], reverse=True)
    if args.of > 1:
        ordered = ordered[args.shard::args.of]
        print(f"shard {args.shard} of {args.of}: {len(ordered)} points")

    n_surrogate = n_official = 0
    improved = 0
    gains: List[float] = []
    results: List[tuple] = []
    t0 = time.time()

    def evaluate(x) -> Tuple[float, float, float]:
        """Exact (f1, f2, c2) via surrogate; c1 is guaranteed by the rover set."""
        nonlocal n_surrogate
        model = RoverCostModel(udp, list(x))
        n_surrogate += 1
        best, _ = optimal_rover_set(model.cost_vector(), compatible, k_rov)
        cand = list(x)
        cand[-k_rov:] = [int(r) for r in best]
        return cand, model.f1_of_set(best), model.c2_of_set(best)

    for n, e in enumerate(ordered):
        if args.time_limit and time.time() - t0 > args.time_limit:
            print("time limit reached; stopping refinement")
            break
        parent = list(e.chromosome)
        target_f2 = f2_of(parent)
        try:
            parent, best_f1, _ = evaluate(parent)
        except Exception:
            continue
        sigma = 0.08
        for step in range(args.steps):
            child = list(parent)
            for g in FREE_CONT:
                child[g] = float(min(max(child[g] + rng.normal(0.0, sigma * (ub[g] - lb[g])),
                                         lb[g]), ub[g]))
            for g in FREE_INT:
                if rng.random() < 0.3:
                    child[g] = int(min(max(int(child[g]) + int(rng.integers(-2, 3)),
                                           int(lb[g])), int(ub[g])))
            try:
                cand, f1c, c2c = evaluate(child)
            except Exception:
                continue
            # f2 must be bit-identical, or this is no longer a free improvement
            if f2_of(cand) != target_f2:
                continue
            if f1c < best_f1 and c2c <= 0.0 and f1c < REF1:
                parent, best_f1 = cand, f1c
                sigma = min(sigma * 1.3, 0.3)       # success: widen
            else:
                sigma = max(sigma * 0.92, 1e-4)     # failure: narrow
        if best_f1 < e.f1 - 1e-12:
            out = udp.fitness(parent)
            n_official += 1
            f1o, f2o, c1o, c2o = (float(out[0]), float(out[1]),
                                  float(out[2]), float(out[3]))
            if is_feasible(c1o, c2o) and f1o < e.f1:
                improved += 1
                gains.append(e.f1 - f1o)
                results.append((tuple(parent), f1o, f2o, c1o, c2o))
        if (n + 1) % 10 == 0:
            print(f"  {n+1}/{len(ordered)}  surrogate={n_surrogate}  "
                  f"official={n_official}  improved={improved}  "
                  f"mean gain={(sum(gains)/len(gains) if gains else 0):+.6f}  "
                  f"{time.time()-t0:.0f}s")

    combined = ParetoArchive()
    for ch, f1, f2 in pts:
        combined.try_insert(list(ch), f1, f2, -1.0, -1.0)
    for ch, f1, f2, c1, c2 in results:
        combined.try_insert(list(ch), f1, f2, c1, c2)
    hv1 = metrics.hypervolume(combined.objective_points())

    os.makedirs(args.out, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    path = os.path.join(args.out, f"refined_archive_{stamp}.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([f"x{i}" for i in range(20)] + ["f1", "f2", "c1", "c2"])
        for e in combined.entries:
            w.writerow(list(e.chromosome) + [e.f1, e.f2, e.c1, e.c2])

    print(f"\n{'='*66}\nCONSTANT-f2 REFINEMENT\n{'='*66}")
    print(f"surrogate evaluations (NOT official) : {n_surrogate}")
    print(f"official evaluator calls             : {n_official}")
    print(f"points improved                      : {improved}/{len(ordered)}")
    if gains:
        print(f"f1 gain: mean {sum(gains)/len(gains):+.6f}  max {max(gains):+.6f}")
    print(f"HV {hv0:.7f} -> {hv1:.7f}   change {hv1-hv0:+.7f}")
    print(f"official score {-10000*hv1:.2f}")
    for name, t in (("historical 3rd", 0.6444772), ("colleague", 0.6466246)):
        print(f"  vs {name:15s} {t:.7f}: {hv1-t:+.7f} "
              f"{'ACHIEVED' if hv1 >= t else 'short'}")
    print(f"archive: {path}")


if __name__ == "__main__":
    main()
