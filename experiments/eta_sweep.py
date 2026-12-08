"""Fill the low-f2 front by sweeping the eta / satellite-count trade-off.

The front diagnostic showed that ~60% of the recoverable Hypervolume sits
at f2 < 0.2, where the mean f1 is far above the global minimum. At a *fixed*
f2 budget B = eta1*N1 + eta2*N2 there is a genuine structural choice:

    few high-quality satellites   (large eta, small N)
    many low-quality satellites   (small eta, large N)

Both hit the same f2. They do not give the same f1: an edge costs
``-log(eta) + 2*log(d)``, so raising eta discounts every hop while raising N
shortens them. Which wins is not obvious, and a multi-objective search that
reaches a good basin tends to stay in it.

This sweep therefore enumerates the choice explicitly. For each target f2
and each satellite-count combination it solves for the eta pair that hits
that f2 exactly, then runs a short (1+1)-ES on the f2-neutral geometry
genes. f2 stays bit-identical throughout, so every f1 gain is pure
Hypervolume.

    python -m experiments.eta_sweep --targets 40 --combos 14 --steps 40 \
        --out experiments/results/etasweep
"""
from __future__ import annotations

import argparse
import csv
import os
import time
from typing import List, Optional, Tuple

import numpy as np

from optimizer.archive import ParetoArchive, is_feasible
from utils import metrics

REF1, REF2 = 1.2, 1.4
F2_SCALE = 100000.0
FREE_CONT = (0, 1, 2, 3, 5, 6, 7, 8)
FREE_INT = (12, 15)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--targets", type=int, default=40)
    ap.add_argument("--combos", type=int, default=14)
    ap.add_argument("--steps", type=int, default=40)
    ap.add_argument("--f2-lo", type=float, default=0.0002)
    ap.add_argument("--f2-hi", type=float, default=0.60)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--time-limit", type=float, default=0.0)
    ap.add_argument("--out", default="experiments/results/etasweep")
    args = ap.parse_args()

    import pykep as pk

    from evaluator.constellations_udp import udp
    from optimizer.rover_f1 import RoverCostModel, optimal_rover_set
    from optimizer.rover_geometry import compatibility_matrix, rover_distance_matrix
    from optimizer.steady_state import f2_of, random_satellite_genes

    dist = rover_distance_matrix(udp.lambdas, udp.phis, pk.EARTH_RADIUS / 1000.0)
    compatible = compatibility_matrix(dist, float(udp._min_rover_dist))
    lb, ub = udp.get_bounds()
    k_rov = int(udp.n_rovers)
    rng = np.random.default_rng(args.seed)

    n_surr = n_off = 0

    def evaluate(x) -> Optional[Tuple[list, float, float]]:
        nonlocal n_surr
        try:
            model = RoverCostModel(udp, list(x))
        except Exception:
            return None
        n_surr += 1
        best, _ = optimal_rover_set(model.cost_vector(), compatible, k_rov)
        cand = list(x)
        cand[-k_rov:] = [int(r) for r in best]
        return cand, model.f1_of_set(best), model.c2_of_set(best)

    targets = np.geomspace(args.f2_lo, args.f2_hi, args.targets)
    found: List[tuple] = []
    t0 = time.time()

    for ti, f2t in enumerate(targets):
        if args.time_limit and time.time() - t0 > args.time_limit:
            print("time limit reached")
            break
        budget = float(f2t) * F2_SCALE
        best_here = (float("inf"), None)
        for _ in range(args.combos):
            S1 = int(rng.integers(int(lb[10]), int(ub[10]) + 1))
            P1 = int(rng.integers(int(lb[11]), int(ub[11]) + 1))
            S2 = int(rng.integers(int(lb[13]), int(ub[13]) + 1))
            P2 = int(rng.integers(int(lb[14]), int(ub[14]) + 1))
            N1, N2 = S1 * P1, S2 * P2
            share = float(rng.uniform(0.15, 0.85))
            eta1 = budget * share / N1
            eta2 = budget * (1.0 - share) / N2
            if not (lb[4] <= eta1 <= ub[4] and lb[9] <= eta2 <= ub[9]):
                continue
            x = random_satellite_genes(rng, lb, ub)
            x[10], x[11], x[13], x[14] = S1, P1, S2, P2
            x[4], x[9] = eta1, eta2
            got = evaluate(x)
            if got is None:
                continue
            parent, best_f1, c2p = got
            target_f2 = f2_of(parent)
            sigma = 0.12
            for _ in range(args.steps):
                child = list(parent)
                for g in FREE_CONT:
                    child[g] = float(min(max(child[g] + rng.normal(0.0, sigma * (ub[g] - lb[g])),
                                             lb[g]), ub[g]))
                for g in FREE_INT:
                    if rng.random() < 0.3:
                        child[g] = int(min(max(int(child[g]) + int(rng.integers(-2, 3)),
                                               int(lb[g])), int(ub[g])))
                c = evaluate(child)
                if c is None:
                    continue
                cand, f1c, c2c = c
                if f2_of(cand) != target_f2:
                    continue
                if f1c < best_f1 and c2c <= 0.0:
                    parent, best_f1 = cand, f1c
                    sigma = min(sigma * 1.3, 0.3)
                else:
                    sigma = max(sigma * 0.9, 1e-4)
            if best_f1 < best_here[0] and best_f1 < REF1:
                best_here = (best_f1, parent)
        if best_here[1] is not None:
            out = udp.fitness(best_here[1])
            n_off += 1
            f1o, f2o, c1o, c2o = (float(out[0]), float(out[1]),
                                  float(out[2]), float(out[3]))
            if is_feasible(c1o, c2o) and f1o < REF1 and f2o < REF2:
                found.append((tuple(best_here[1]), f1o, f2o, c1o, c2o))
        print(f"  target f2 {f2t:.5f}: best f1 {best_here[0]:.6f} "
              f"| kept {len(found)} | surr {n_surr} | {time.time()-t0:.0f}s")

    os.makedirs(args.out, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    path = os.path.join(args.out, f"etasweep_archive_seed{args.seed}_{stamp}.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([f"x{i}" for i in range(20)] + ["f1", "f2", "c1", "c2"])
        for ch, f1, f2, c1, c2 in found:
            w.writerow(list(ch) + [f1, f2, c1, c2])
    a = ParetoArchive()
    for ch, f1, f2, c1, c2 in found:
        a.try_insert(list(ch), f1, f2, c1, c2)
    print(f"\nsurrogate evaluations (NOT official) : {n_surr}")
    print(f"official evaluator calls             : {n_off}")
    print(f"confirmed scoring points             : {len(found)}")
    if found:
        print(f"standalone front HV {metrics.hypervolume(a.objective_points()):.7f}")
    print(f"archive: {path}")


if __name__ == "__main__":
    main()
