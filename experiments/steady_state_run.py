"""Experiment entry point for the steady-state Pareto optimizer.

    python -m experiments.steady_state_run --seed 11 --max-official 600 \
        --out experiments/results/steady --seed-from experiments/results/polish
"""
from __future__ import annotations

import argparse
import csv
import glob
import os
import time

import numpy as np

from optimizer.archive import ParetoArchive
from optimizer.steady_state import SteadyStateParams, run_steady_state
from utils import metrics

N_CONT = 10


def load_seed_points(path: str, limit: int) -> list:
    pts = []
    pats = ([os.path.join(path, "*archive*.csv")] if os.path.isdir(path) else [path])
    rows = []
    for pat in pats:
        for f in sorted(glob.glob(pat)):
            with open(f, encoding="utf-8") as fh:
                rows.extend(list(csv.DictReader(fh)))
    seen = set()
    scored = []
    for r in rows:
        gs = sorted((c for c in r if c.startswith("x")), key=lambda c: int(c[1:]))
        if not gs:
            continue
        chrom = tuple(float(r[c]) if i < N_CONT else int(float(r[c]))
                      for i, c in enumerate(gs))
        if chrom in seen:
            continue
        seen.add(chrom)
        scored.append((float(r["f1"]), chrom))
    scored.sort()
    for _, c in scored[:limit]:
        pts.append(list(c))
    return pts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--max-official", type=int, default=600)
    ap.add_argument("--max-surrogate", type=int, default=0)
    ap.add_argument("--time-limit", type=float, default=0.0)
    ap.add_argument("--out", default="experiments/results/steady")
    ap.add_argument("--seed-from", default="")
    ap.add_argument("--seed-limit", type=int, default=0)
    ap.add_argument("--tag", default="steady")
    ap.add_argument("--surrogate-search", action="store_true",
                    help="search on the exact surrogate; official calls confirm the archive")
    args = ap.parse_args()

    import pykep as pk

    from evaluator.constellations_udp import udp
    from optimizer.rover_geometry import compatibility_matrix, rover_distance_matrix

    dist = rover_distance_matrix(udp.lambdas, udp.phis, pk.EARTH_RADIUS / 1000.0)
    compatible = compatibility_matrix(dist, float(udp._min_rover_dist))

    seed_points = None
    if args.seed_from and args.seed_limit:
        seed_points = load_seed_points(args.seed_from, args.seed_limit)
        print(f"seeding with {len(seed_points)} chromosomes from {args.seed_from}")

    os.makedirs(args.out, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    base = f"{args.tag}_seed{args.seed}_{stamp}"

    rng = np.random.default_rng(args.seed)
    print(f"=== steady-state seed {args.seed}, official budget {args.max_official} ===")
    res = run_steady_state(
        udp, rng, compatible, args.max_official,
        params=SteadyStateParams(), seed_points=seed_points,
        max_surrogate=args.max_surrogate, time_limit=args.time_limit,
        surrogate_search=args.surrogate_search)

    hv = metrics.hypervolume(res.archive.objective_points())
    arch_path = os.path.join(args.out, f"{base}_archive.csv")
    with open(arch_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([f"x{i}" for i in range(20)] + ["f1", "f2", "c1", "c2"])
        for e in res.archive.entries:
            w.writerow(list(e.chromosome) + [e.f1, e.f2, e.c1, e.c2])
    hist_path = os.path.join(args.out, f"{base}_history.csv")
    with open(hist_path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["official_call", "f1", "f2", "c1", "c2", "accepted"])
        w.writerows(res.history)

    summary = os.path.join(args.out, "steady_summary.csv")
    cols = ["seed", "tag", "max_official", "n_official", "n_surrogate",
            "n_generated", "n_gated_out", "n_feasible", "n_infeasible",
            "n_accepted", "n_confirm_calls", "n_confirm_rejected",
            "archive_size", "hypervolume", "official_score",
            "best_f1", "best_f2", "elapsed_seconds", "archive_path", "history_path"]
    row = [args.seed, args.tag, args.max_official, res.n_official, res.n_surrogate,
           res.n_generated, res.n_gated_out, res.n_feasible, res.n_infeasible,
           res.n_accepted, res.n_confirm_calls, res.n_confirm_rejected,
           len(res.archive.entries), f"{hv:.10f}",
           f"{-10000*hv:.4f}", f"{res.best_f1:.10f}", f"{res.best_f2:.10f}",
           f"{res.elapsed:.2f}", arch_path, hist_path]
    new = not os.path.exists(summary)
    with open(summary, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(cols)
        w.writerow(row)

    print(f"\nofficial calls {res.n_official} | surrogate builds {res.n_surrogate} "
          f"| generated {res.n_generated} | gated out {res.n_gated_out}")
    print(f"feasible {res.n_feasible} | infeasible {res.n_infeasible} "
          f"| accepted {res.n_accepted}")
    print(f"official confirmations {res.n_confirm_calls} "
          f"| rejected by evaluator {res.n_confirm_rejected}")
    print(f"archive {len(res.archive.entries)} | HV {hv:.7f} | score {-10000*hv:.2f}")
    print(f"best f1 {res.best_f1:.6f} | best f2 {res.best_f2:.6f} "
          f"| {res.elapsed:.0f}s")
    for name, t in (("historical 3rd", 0.6444772), ("colleague", 0.6466246)):
        print(f"  vs {name:15s} {t:.7f}: {hv-t:+.7f}")


if __name__ == "__main__":
    main()
