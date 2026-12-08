"""Final assembly: pool every solution ever found, optimize rovers exactly,
confirm with the official evaluator, and select the best <=100 points.

Stages
------
1. Pool every archived chromosome from every experiment directory.
2. For each distinct *satellite* configuration, compute the exact f1-optimal
   compatible rover set (surrogate - no official call).
3. Evaluate the resulting candidates with the official evaluator. Only
   officially evaluated, officially feasible points may enter the front.
4. Select at most --select points by the exact Hypervolume DP.
5. Re-evaluate the final selection with the official evaluator and verify
   that nothing is invalid or infeasible.

    python -m experiments.final_assembly --select 100 --out experiments/results/final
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
from optimizer.front_selection import select_max_hv
from utils import metrics

N_CONT = 10
TARGET_3RD = 0.6444772
TARGET_COLLEAGUE = 0.6466246


def load_all(patterns: List[str]) -> List[tuple]:
    seen, out = set(), []
    for pat in patterns:
        for path in sorted(glob.glob(pat)):
            try:
                with open(path, encoding="utf-8") as fh:
                    rows = list(csv.DictReader(fh))
            except OSError:
                continue
            for row in rows:
                genes = sorted((c for c in row if c.startswith("x")),
                               key=lambda c: int(c[1:]))
                if len(genes) != 20:
                    continue
                try:
                    chrom = tuple(float(row[c]) if i < N_CONT else int(float(row[c]))
                                  for i, c in enumerate(genes))
                except (TypeError, ValueError):
                    continue
                if chrom in seen:
                    continue
                seen.add(chrom)
                out.append(chrom)
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", type=int, default=100)
    ap.add_argument("--out", default="experiments/results/final")
    ap.add_argument("--max-official", type=int, default=100000)
    ap.add_argument("--time-limit", type=float, default=0.0)
    args = ap.parse_args()

    import pykep as pk

    from evaluator.constellations_udp import udp
    from optimizer.rover_f1 import RoverCostModel, optimal_rover_set
    from optimizer.rover_geometry import compatibility_matrix, rover_distance_matrix
    from optimizer.steady_state import f2_of

    dist = rover_distance_matrix(udp.lambdas, udp.phis, pk.EARTH_RADIUS / 1000.0)
    compatible = compatibility_matrix(dist, float(udp._min_rover_dist))
    k_rov = int(udp.n_rovers)

    pool = load_all(["experiments/results/*/*archive*.csv"])
    print(f"pooled {len(pool)} distinct chromosomes from every experiment")

    # one representative per satellite configuration
    by_sat: Dict[tuple, tuple] = {}
    for c in pool:
        by_sat.setdefault(tuple(c[:-k_rov]), c)
    print(f"{len(by_sat)} distinct satellite configurations\n")

    os.makedirs(args.out, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")

    n_official = n_surrogate = 0
    n_feas = n_infeas = 0
    candidates: List[Tuple[tuple, float, float, float, float]] = []
    t0 = time.time()

    for i, (sat, orig) in enumerate(by_sat.items()):
        if n_official >= args.max_official:
            print("official budget reached; stopping stage 3 early")
            break
        if args.time_limit and time.time() - t0 > args.time_limit:
            print("time limit reached; stopping stage 3 early")
            break
        f2 = f2_of(orig)
        if not (f2 < 1.4):
            continue
        try:
            model = RoverCostModel(udp, list(orig))
            n_surrogate += 1
        except Exception:
            continue
        best, _ = optimal_rover_set(model.cost_vector(), compatible, k_rov)
        if not (model.f1_of_set(best) < 1.2):
            continue
        cand = list(orig)
        cand[-k_rov:] = [int(r) for r in best]
        out = udp.fitness(cand)
        n_official += 1
        f1o, f2o, c1o, c2o = (float(out[0]), float(out[1]),
                              float(out[2]), float(out[3]))
        if is_feasible(c1o, c2o):
            n_feas += 1
            candidates.append((tuple(cand), f1o, f2o, c1o, c2o))
        else:
            n_infeas += 1
        if (i + 1) % 100 == 0:
            print(f"  {i+1}/{len(by_sat)}  official={n_official}  "
                  f"feasible={n_feas}  {time.time()-t0:.0f}s")

    archive = ParetoArchive()
    for chrom, f1, f2, c1, c2 in candidates:
        archive.try_insert(list(chrom), f1, f2, c1, c2)
    front = list(archive.entries)
    hv_front = metrics.hypervolume(archive.objective_points())
    print(f"\nofficial front: {len(front)} points, HV {hv_front:.7f}")

    # ---- stage 4: exact HV-maximizing selection ------------------------
    pts = [(e.f1, e.f2) for e in front]
    idx, hv_sel = select_max_hv(pts, args.select)
    # map DP indices (into the prepared, f1-sorted front) back to entries
    from optimizer.front_selection import _prepare
    prepared = _prepare(pts)
    lookup: Dict[Tuple[float, float], list] = {}
    for e in front:
        lookup.setdefault((e.f1, e.f2), []).append(e)
    chosen = []
    for i in idx:
        key = prepared[i]
        if lookup.get(key):
            chosen.append(lookup[key].pop())
    print(f"selected {len(chosen)} of {len(prepared)} front points, "
          f"DP HV {hv_sel:.7f}")

    # ---- stage 5: official re-evaluation of the final selection --------
    print("\nre-evaluating the final selection with the official evaluator...")
    final: List[tuple] = []
    n_invalid = 0
    n_reeval = 0
    for e in chosen:
        out = udp.fitness(list(e.chromosome))
        n_reeval += 1
        n_official += 1
        f1, f2, c1, c2 = (float(out[0]), float(out[1]),
                          float(out[2]), float(out[3]))
        bad = not all(np.isfinite([f1, f2, c1, c2]))
        if bad or not is_feasible(c1, c2):
            n_invalid += 1
            continue
        if abs(f1 - e.f1) > 1e-9 or abs(f2 - e.f2) > 1e-9:
            print(f"  WARNING: re-evaluation drift f1 {e.f1}->{f1} f2 {e.f2}->{f2}")
        final.append((tuple(e.chromosome), f1, f2, c1, c2))

    confirmed = ParetoArchive()
    for chrom, f1, f2, c1, c2 in final:
        confirmed.try_insert(list(chrom), f1, f2, c1, c2)
    hv_final = metrics.hypervolume(confirmed.objective_points())

    path = os.path.join(args.out, f"final_archive_{stamp}.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([f"x{i}" for i in range(20)] + ["f1", "f2", "c1", "c2"])
        for e in confirmed.entries:
            w.writerow(list(e.chromosome) + [e.f1, e.f2, e.c1, e.c2])

    el = time.time() - t0
    print(f"\n{'='*70}\nFINAL ASSEMBLY\n{'='*70}")
    print(f"distinct satellite configurations considered : {len(by_sat)}")
    print(f"surrogate model builds (NOT official calls)  : {n_surrogate}")
    print(f"official evaluator calls, stage 3            : {n_feas + n_infeas}")
    print(f"official evaluator calls, stage 5 re-eval    : {n_reeval}")
    print(f"official evaluator calls, TOTAL              : {n_official}")
    print(f"feasible / infeasible in stage 3             : {n_feas} / {n_infeas}")
    print(f"invalid in the final selection               : {n_invalid}")
    print(f"final archive size                           : {len(confirmed.entries)}")
    print(f"best scoring f1 / f2                         : "
          f"{min(e.f1 for e in confirmed.entries):.6f} / "
          f"{min(e.f2 for e in confirmed.entries):.6f}")
    print(f"\nHV of the full official front  : {hv_front:.7f}")
    print(f"HV of the selected subset (DP) : {hv_sel:.7f}")
    print(f"HV after official re-evaluation: {hv_final:.7f}")
    print(f"official score                 : {-10000*hv_final:.2f}")
    for name, t in (("historical 3rd place", TARGET_3RD),
                    ("colleague's result", TARGET_COLLEAGUE)):
        d = hv_final - t
        print(f"  vs {name:22s} {t:.7f}: {d:+.7f} "
              f"{'ACHIEVED' if d >= 0 else 'SHORT'}")
    print(f"\nwall clock {el:.0f}s\nfinal archive: {path}")


if __name__ == "__main__":
    main()
