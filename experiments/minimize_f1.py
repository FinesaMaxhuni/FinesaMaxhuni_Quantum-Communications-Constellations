"""Single-objective hunt for the lowest attainable scoring f1.

Why this is worth a dedicated search
------------------------------------
On the pooled front the best f1 sits at f2 ~ 0.98 and the whole band
f2 in [0.98, 1.4) is empty. A point there can only join the front if its f1
beats the incumbent minimum, so the multi-objective search never pushes
into it. But f1 falls as the constellation grows denser (more satellites,
shorter hops, and the -log(eta) term rewards extra hops), and dense
constellations are exactly what large f2 buys. The f1 floor therefore lies
in that band.

Lowering f1_min pays twice: it extends the front's top slab, and it raises
the identity ceiling HV <= (1.2 - f1_min)(1.4 - f2_min).

Everything runs on the exact surrogate; official calls confirm the finds.

    python -m experiments.minimize_f1 --restarts 12 --steps 400 \
        --out experiments/results/minf1
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from typing import List

import numpy as np

from optimizer.archive import is_feasible

REF1, REF2 = 1.2, 1.4


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--restarts", type=int, default=12)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--f2-max", type=float, default=1.3999,
                    help="candidates must score, i.e. f2 strictly below 1.4")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default="experiments/results/minf1")
    ap.add_argument("--time-limit", type=float, default=0.0)
    ap.add_argument("--warm", default="", help="archive CSV to start restarts from")
    args = ap.parse_args()

    import pykep as pk

    from evaluator.constellations_udp import udp
    from optimizer.rover_f1 import RoverCostModel, optimal_rover_set
    from optimizer.rover_geometry import compatibility_matrix, rover_distance_matrix
    from optimizer.steady_state import (f2_of, random_satellite_genes)

    dist = rover_distance_matrix(udp.lambdas, udp.phis, pk.EARTH_RADIUS / 1000.0)
    compatible = compatibility_matrix(dist, float(udp._min_rover_dist))
    lb, ub = udp.get_bounds()
    k_rov = int(udp.n_rovers)
    rng = np.random.default_rng(args.seed)

    warm: List[list] = []
    if args.warm and os.path.exists(args.warm):
        with open(args.warm, encoding="utf-8") as fh:
            rows = sorted(csv.DictReader(fh), key=lambda r: float(r["f1"]))
        for r in rows[:args.restarts]:
            gs = sorted((c for c in r if c.startswith("x")), key=lambda c: int(c[1:]))
            warm.append([float(r[c]) if i < 10 else int(float(r[c]))
                         for i, c in enumerate(gs)])
        print(f"warm-starting from {len(warm)} low-f1 points")

    n_surr = n_off = 0
    found: List[tuple] = []
    t0 = time.time()
    best_overall = float("inf")

    def evaluate(x):
        nonlocal n_surr
        model = RoverCostModel(udp, list(x))
        n_surr += 1
        best, _ = optimal_rover_set(model.cost_vector(), compatible, k_rov)
        cand = list(x)
        cand[-k_rov:] = [int(r) for r in best]
        return cand, model.f1_of_set(best), model.c2_of_set(best)

    for r in range(args.restarts):
        if args.time_limit and time.time() - t0 > args.time_limit:
            print("time limit reached")
            break
        # Start dense and high-eta: that is where f1 is lowest, subject to
        # f2 = (eta1*N1 + eta2*N2)/1e5 staying under the reference.
        if r < len(warm):
            parent = list(warm[r])
        else:
            parent = random_satellite_genes(rng, lb, ub)
            for g in (10, 11, 13, 14):
                parent[g] = int(rng.integers(max(int(lb[g]), 6), int(ub[g]) + 1))
            budget = args.f2_max * 100000.0
            n1 = int(parent[10]) * int(parent[11])
            n2 = int(parent[13]) * int(parent[14])
            share = float(rng.uniform(0.3, 0.7))
            parent[4] = float(min(max(budget * share / max(n1, 1), lb[4]), ub[4]))
            parent[9] = float(min(max(budget * (1 - share) / max(n2, 1), lb[9]), ub[9]))
        if f2_of(parent) >= args.f2_max:
            scale = args.f2_max / f2_of(parent) * 0.98
            parent[4] = float(max(parent[4] * scale, lb[4]))
            parent[9] = float(max(parent[9] * scale, lb[9]))
        try:
            parent, best_f1, c2p = evaluate(parent)
        except Exception:
            continue
        sigma = 0.10
        for step in range(args.steps):
            if args.time_limit and time.time() - t0 > args.time_limit:
                break
            child = list(parent)
            for g in range(10):
                child[g] = float(min(max(child[g] + rng.normal(0.0, sigma * (ub[g] - lb[g])),
                                         lb[g]), ub[g]))
            for g in range(10, 16):
                if rng.random() < 0.3:
                    child[g] = int(min(max(int(child[g]) + int(rng.integers(-1, 2)),
                                           int(lb[g])), int(ub[g])))
            if f2_of(child) >= args.f2_max:
                continue
            try:
                cand, f1c, c2c = evaluate(child)
            except Exception:
                continue
            if f1c < best_f1 and c2c <= 0.0:
                parent, best_f1 = cand, f1c
                sigma = min(sigma * 1.25, 0.25)
            else:
                sigma = max(sigma * 0.94, 1e-4)
        if best_f1 < REF1:
            out = udp.fitness(parent)
            n_off += 1
            f1o, f2o, c1o, c2o = (float(out[0]), float(out[1]),
                                  float(out[2]), float(out[3]))
            if is_feasible(c1o, c2o) and f1o < REF1 and f2o < REF2:
                found.append((tuple(parent), f1o, f2o, c1o, c2o))
                best_overall = min(best_overall, f1o)
        print(f"  restart {r+1}/{args.restarts}: surrogate f1 {best_f1:.6f} "
              f"| best confirmed {best_overall:.6f} | surr {n_surr} "
              f"| {time.time()-t0:.0f}s")

    os.makedirs(args.out, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    path = os.path.join(args.out, f"minf1_archive_seed{args.seed}_{stamp}.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([f"x{i}" for i in range(20)] + ["f1", "f2", "c1", "c2"])
        for ch, f1, f2, c1, c2 in found:
            w.writerow(list(ch) + [f1, f2, c1, c2])
    print(f"\nsurrogate evaluations (NOT official) : {n_surr}")
    print(f"official evaluator calls             : {n_off}")
    print(f"confirmed scoring points             : {len(found)}")
    if found:
        bf = min(found, key=lambda t: t[1])
        print(f"BEST scoring f1 {bf[1]:.6f} at f2 {bf[2]:.6f}")
        print(f"implied ceiling with f2_min=0.000240: "
              f"{(REF1-bf[1])*(REF2-0.000240):.7f}")
    print(f"archive: {path}")


if __name__ == "__main__":
    main()
