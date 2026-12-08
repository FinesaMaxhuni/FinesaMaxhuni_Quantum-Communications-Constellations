"""Entry point for the bilevel geometry/phase optimizer.

    python -m experiments.bilevel_run --seed 11 --time-limit 780 \
        --seed-from <front.csv> --seed-limit 60 --out experiments/results/bilevel
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import time

import numpy as np

from optimizer.bilevel_phase import BilevelParams, run_bilevel
from utils import metrics

N_CONT = 10


def load_seeds(spec: str, limit: int) -> list:
    paths = (sorted(glob.glob(os.path.join(spec, "*archive*.csv")))
             if os.path.isdir(spec) else sorted(glob.glob(spec)))
    rows = []
    for p in paths:
        with open(p, encoding="utf-8") as fh:
            rows.extend(list(csv.DictReader(fh)))
    seen, scored = set(), []
    for r in rows:
        gs = sorted((c for c in r if c.startswith("x")), key=lambda c: int(c[1:]))
        if len(gs) != 20 or "f1" not in r:
            continue
        ch = tuple(float(r[c]) if i < N_CONT else int(float(r[c]))
                   for i, c in enumerate(gs))
        if ch in seen:
            continue
        seen.add(ch)
        scored.append((float(r["f1"]), ch))
    scored.sort()
    # spread the seeds across the front rather than taking only the best f1,
    # so the outer search starts from several geometry families
    if limit and len(scored) > limit:
        step = len(scored) / limit
        scored = [scored[int(i * step)] for i in range(limit)]
    return [list(c) for _, c in scored[:limit]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--time-limit", type=float, default=780.0)
    ap.add_argument("--max-outer", type=int, default=0)
    ap.add_argument("--grid", type=int, default=6)
    ap.add_argument("--n-exact", type=int, default=3)
    ap.add_argument("--seed-from", default="")
    ap.add_argument("--seed-limit", type=int, default=0)
    ap.add_argument("--out", default="experiments/results/bilevel")
    ap.add_argument("--tag", default="bilevel")
    ap.add_argument("--no-screen", action="store_true")
    ap.add_argument("--screen-margin", type=float, default=0.012)
    args = ap.parse_args()

    import pykep as pk

    from evaluator.constellations_udp import udp
    from optimizer.rover_geometry import compatibility_matrix, rover_distance_matrix

    d = rover_distance_matrix(udp.lambdas, udp.phis, pk.EARTH_RADIUS / 1000.0)
    compatible = compatibility_matrix(d, float(udp._min_rover_dist))

    seeds = None
    if args.seed_from and args.seed_limit:
        seeds = load_seeds(args.seed_from, args.seed_limit)
        print(f"seeding with {len(seeds)} geometries spread across the front",
              flush=True)

    os.makedirs(args.out, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    base = f"{args.tag}_seed{args.seed}_{stamp}"
    print(f"=== bilevel, seed {args.seed}, inner grid {args.grid}x{args.grid}, "
          f"n_exact {args.n_exact} ===", flush=True)

    res = run_bilevel(
        udp, np.random.default_rng(args.seed), compatible,
        params=BilevelParams(grid=args.grid, n_exact=args.n_exact,
                             screen=not args.no_screen,
                             screen_margin=args.screen_margin),
        seed_points=seeds, time_limit=args.time_limit,
        max_outer=args.max_outer)

    hv = metrics.hypervolume(res.archive.objective_points())
    path = os.path.join(args.out, f"{base}_archive.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([f"x{i}" for i in range(20)] + ["f1", "f2", "c1", "c2"])
        for e in res.archive.entries:
            w.writerow(list(e.chromosome) + [e.f1, e.f2, e.c1, e.c2])

    summary = os.path.join(args.out, "bilevel_summary.csv")
    cols = ["seed", "tag", "grid", "n_exact", "n_outer", "n_screened",
            "n_phase_solved", "n_inner_fast",
            "n_inner_exact", "n_official", "n_feasible", "n_infeasible",
            "n_accepted", "archive_size", "surrogate_hv", "best_f1", "best_f2",
            "elapsed_seconds", "archive_path"]
    row = [args.seed, args.tag, args.grid, args.n_exact, res.n_outer,
           res.n_screened, res.n_phase_solved, res.n_inner_fast, res.n_inner_exact, res.n_official, res.n_feasible,
           res.n_infeasible, res.n_accepted, len(res.archive.entries),
           f"{hv:.10f}", f"{res.best_f1:.10f}", f"{res.best_f2:.10f}",
           f"{res.elapsed:.2f}", path]
    new = not os.path.exists(summary)
    with open(summary, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(cols)
        w.writerow(row)

    print(f"\nouter candidates {res.n_outer} | inner fast {res.n_inner_fast} "
          f"| inner exact {res.n_inner_exact} | official calls {res.n_official}")
    print(f"feasible {res.n_feasible} | infeasible {res.n_infeasible} "
          f"| accepted {res.n_accepted}")
    print(f"archive {len(res.archive.entries)} | SURROGATE HV {hv:.7f}")
    print(f"best f1 {res.best_f1:.6f} | best f2 {res.best_f2:.6f} "
          f"| {res.elapsed:.0f}s")
    print(f"archive: {path}")


if __name__ == "__main__":
    main()
