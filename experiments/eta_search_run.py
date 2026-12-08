"""Entry point for the amortized multi-eta geometry search.

    python -m experiments.eta_search_run --seed 11 --max-builds 4000 \
        --max-official 1500 --out experiments/results/etasearch \
        --seed-from <front.csv> --seed-limit 150
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import time

import numpy as np

from optimizer.eta_search import EtaSearchParams, run_eta_search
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
    return [list(c) for _, c in scored[:limit]]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--max-builds", type=int, default=4000)
    ap.add_argument("--max-official", type=int, default=1500)
    ap.add_argument("--n-eta", type=int, default=6)
    ap.add_argument("--time-limit", type=float, default=0.0)
    ap.add_argument("--seed-from", default="")
    ap.add_argument("--seed-limit", type=int, default=0)
    ap.add_argument("--out", default="experiments/results/etasearch")
    ap.add_argument("--tag", default="etasearch")
    args = ap.parse_args()

    import pykep as pk

    from evaluator.constellations_udp import udp
    from optimizer.rover_geometry import compatibility_matrix, rover_distance_matrix

    d = rover_distance_matrix(udp.lambdas, udp.phis, pk.EARTH_RADIUS / 1000.0)
    compatible = compatibility_matrix(d, float(udp._min_rover_dist))

    seeds = None
    if args.seed_from and args.seed_limit:
        seeds = load_seeds(args.seed_from, args.seed_limit)
        print(f"seeding with {len(seeds)} chromosomes", flush=True)

    os.makedirs(args.out, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    base = f"{args.tag}_seed{args.seed}_{stamp}"
    print(f"=== eta search, seed {args.seed}, n_eta {args.n_eta}, "
          f"builds {args.max_builds} ===", flush=True)

    res = run_eta_search(
        udp, np.random.default_rng(args.seed), compatible,
        max_official=args.max_official, max_builds=args.max_builds,
        params=EtaSearchParams(n_eta=args.n_eta), seed_points=seeds,
        time_limit=args.time_limit)

    hv = metrics.hypervolume(res.archive.objective_points())
    path = os.path.join(args.out, f"{base}_archive.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([f"x{i}" for i in range(20)] + ["f1", "f2", "c1", "c2"])
        for e in res.archive.entries:
            w.writerow(list(e.chromosome) + [e.f1, e.f2, e.c1, e.c2])

    summary = os.path.join(args.out, "etasearch_summary.csv")
    cols = ["seed", "tag", "n_eta", "max_builds", "n_builds", "n_surrogate",
            "n_official", "n_confirm_calls", "n_confirm_rejected", "n_generated",
            "n_feasible", "n_infeasible", "n_accepted", "archive_size",
            "hypervolume", "official_score", "best_f1", "best_f2",
            "elapsed_seconds", "archive_path"]
    row = [args.seed, args.tag, args.n_eta, args.max_builds, res.n_builds,
           res.n_surrogate, res.n_official, res.n_confirm_calls,
           res.n_confirm_rejected, res.n_generated, res.n_feasible,
           res.n_infeasible, res.n_accepted, len(res.archive.entries),
           f"{hv:.10f}", f"{-10000*hv:.4f}", f"{res.best_f1:.10f}",
           f"{res.best_f2:.10f}", f"{res.elapsed:.2f}", path]
    new = not os.path.exists(summary)
    with open(summary, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(cols)
        w.writerow(row)

    print(f"\ngeometry builds {res.n_builds} | eta evaluations {res.n_surrogate} "
          f"(NOT official) | official calls {res.n_official}")
    print(f"feasible {res.n_feasible} | infeasible {res.n_infeasible} "
          f"| accepted {res.n_accepted}")
    print(f"archive {len(res.archive.entries)} | HV {hv:.7f} | score {-10000*hv:.2f}")
    print(f"best f1 {res.best_f1:.6f} | best f2 {res.best_f2:.6f} | {res.elapsed:.0f}s")
    for n, t in (("historical 3rd", 0.6444772), ("colleague", 0.6466246)):
        print(f"  vs {n:15s} {t:.7f}: {hv-t:+.7f}")


if __name__ == "__main__":
    main()
