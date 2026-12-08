"""Pool every officially-evaluated solution, build the front, and report both
the uncapped Hypervolume and the best-100 submission.

Why two numbers
---------------
The official ``combine_scores`` imposes **no limit** on the number of
points, so the Hypervolume of a large archive is legitimate under that
function. A competition submission, however, carries 100 solutions, which
is why a selection step exists at all. Both are therefore reported, clearly
distinguished, and the 100-point figure is the one comparable to a reported
competition result.

Only points already evaluated by the official evaluator are pooled; the
final selection is re-evaluated to confirm it.

    python -m experiments.assemble_best --select 100 --out experiments/results/final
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
from optimizer.front_selection import _prepare, select_max_hv
from utils import metrics

N_CONT = 10
TARGETS = (("historical 3rd place", 0.6444772), ("colleague's result", 0.6466246))


def pool(patterns: List[str]) -> List[tuple]:
    seen: set = set()
    out: List[tuple] = []
    for pat in patterns:
        for path in sorted(glob.glob(pat)):
            with open(path, encoding="utf-8") as fh:
                for row in csv.DictReader(fh):
                    gs = sorted((c for c in row if c.startswith("x")),
                                key=lambda c: int(c[1:]))
                    if len(gs) != 20 or "f1" not in row:
                        continue
                    try:
                        ch = tuple(float(row[c]) if i < N_CONT else int(float(row[c]))
                                   for i, c in enumerate(gs))
                        f1, f2 = float(row["f1"]), float(row["f2"])
                        c1 = float(row.get("c1", -1.0) or -1.0)
                        c2 = float(row.get("c2", -1.0) or -1.0)
                    except (TypeError, ValueError):
                        continue
                    if ch in seen:
                        continue
                    seen.add(ch)
                    out.append((ch, f1, f2, c1, c2))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--select", type=int, default=100)
    ap.add_argument("--out", default="experiments/results/final")
    ap.add_argument("--sources", default="experiments/results/*/*archive*.csv")
    ap.add_argument("--no-reeval", action="store_true")
    args = ap.parse_args()

    from evaluator.constellations_udp import udp

    t0 = time.time()
    pts = pool([args.sources])
    print(f"pooled {len(pts)} distinct officially-recorded chromosomes")

    archive = ParetoArchive()
    for ch, f1, f2, c1, c2 in pts:
        if is_feasible(c1, c2):
            archive.try_insert(list(ch), f1, f2, c1, c2)
    front = list(archive.entries)
    hv_full = metrics.hypervolume(archive.objective_points())
    print(f"pooled front: {len(front)} points, UNCAPPED HV {hv_full:.7f} "
          f"(score {-10000*hv_full:.2f})")

    # ---- best-k selection ---------------------------------------------
    objs = [(e.f1, e.f2) for e in front]
    idx, hv_sel = select_max_hv(objs, args.select)
    prepared = _prepare(objs)
    lookup: Dict[Tuple[float, float], list] = {}
    for e in front:
        lookup.setdefault((e.f1, e.f2), []).append(e)
    chosen = []
    for i in idx:
        bucket = lookup.get(prepared[i])
        if bucket:
            chosen.append(bucket.pop())
    print(f"DP selected {len(chosen)} of {len(prepared)} front points: "
          f"HV {hv_sel:.7f} (score {-10000*hv_sel:.2f})")

    os.makedirs(args.out, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")

    # ---- official re-evaluation of the selection -----------------------
    n_official = 0
    n_invalid = n_drift = 0
    confirmed = ParetoArchive()
    if args.no_reeval:
        for e in chosen:
            confirmed.try_insert(list(e.chromosome), e.f1, e.f2, e.c1, e.c2)
    else:
        print(f"\nre-evaluating the selected {len(chosen)} with udp.fitness...")
        for e in chosen:
            out = udp.fitness(list(e.chromosome))
            n_official += 1
            f1, f2, c1, c2 = (float(out[0]), float(out[1]),
                              float(out[2]), float(out[3]))
            if not all(np.isfinite([f1, f2, c1, c2])):
                n_invalid += 1
                continue
            if not is_feasible(c1, c2):
                n_invalid += 1
                continue
            if abs(f1 - e.f1) > 1e-9 or abs(f2 - e.f2) > 1e-9:
                n_drift += 1
            confirmed.try_insert(list(e.chromosome), f1, f2, c1, c2)
    hv_conf = metrics.hypervolume(confirmed.objective_points())

    path = os.path.join(args.out, f"submission_{len(confirmed.entries)}pts_{stamp}.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([f"x{i}" for i in range(20)] + ["f1", "f2", "c1", "c2"])
        for e in confirmed.entries:
            w.writerow(list(e.chromosome) + [e.f1, e.f2, e.c1, e.c2])
    full_path = os.path.join(args.out, f"pooled_front_{len(front)}pts_{stamp}.csv")
    with open(full_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([f"x{i}" for i in range(20)] + ["f1", "f2", "c1", "c2"])
        for e in front:
            w.writerow(list(e.chromosome) + [e.f1, e.f2, e.c1, e.c2])

    ent = list(confirmed.entries)
    print(f"\n{'='*70}\nASSEMBLY RESULT\n{'='*70}")
    print(f"official re-evaluation calls : {n_official}")
    print(f"invalid or infeasible        : {n_invalid}")
    print(f"re-evaluation drift > 1e-9   : {n_drift}")
    print(f"best scoring f1 / f2         : "
          f"{min(e.f1 for e in ent):.6f} / {min(e.f2 for e in ent):.6f}")
    print(f"\nUNCAPPED pooled front : {len(front):4d} points  HV {hv_full:.7f}  "
          f"score {-10000*hv_full:.2f}")
    print(f"SUBMISSION ({args.select} max)  : {len(ent):4d} points  HV {hv_conf:.7f}  "
          f"score {-10000*hv_conf:.2f}")
    print()
    for name, t in TARGETS:
        print(f"  {name:22s} {t:.7f}")
        print(f"    uncapped   : {hv_full-t:+.7f} "
              f"{'ACHIEVED' if hv_full >= t else 'short'}")
        print(f"    submission : {hv_conf-t:+.7f} "
              f"{'ACHIEVED' if hv_conf >= t else 'short'}")
    print(f"\nsubmission  : {path}")
    print(f"pooled front: {full_path}")
    print(f"wall clock {time.time()-t0:.0f}s")


if __name__ == "__main__":
    main()
