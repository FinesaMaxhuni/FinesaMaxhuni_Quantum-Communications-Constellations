"""CMA-ES over coarse geometry, run inside fixed-f2 niches.

    python -m experiments.cmaes_run --seed 11 --time-limit 600 --niches 12 \
        --front <front.csv> --out experiments/results/cmaes
"""
from __future__ import annotations

import argparse, csv, glob, os, time
import numpy as np

from optimizer.archive import ParetoArchive, is_feasible
from optimizer.bilevel_phase import BilevelParams
from optimizer.cmaes_geometry import niche_cmaes
from optimizer.phase_refine import epoch_interval
from utils import metrics

N_CONT = 10
ETA1_I, ETA2_I = 4, 9


def pick_niches_by_slab(front_csv: str, n: int) -> list:
    """The n front points with the widest f2 slabs.

    Improving a front point's f1 by `d` adds `d * slab_width` to the
    Hypervolume, so the slab width is exactly the value of working on that
    point. Measured on the current front, 20 points hold 64.1% of the whole
    f2 span - spreading effort evenly across f2, as the previous run did,
    puts most of the budget on points worth almost nothing.
    """
    rows = []
    with open(front_csv, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            gs = sorted((c for c in r if c.startswith("x")), key=lambda c: int(c[1:]))
            if len(gs) != 20:
                continue
            f1, f2 = float(r["f1"]), float(r["f2"])
            if f1 >= 1.2 or f2 >= 1.4:
                continue
            x = [float(r[c]) if i < N_CONT else int(float(r[c])) for i, c in enumerate(gs)]
            rows.append((f1, f2, x))
    rows.sort(key=lambda t: t[0])
    front, best = [], float("inf")
    for f1, f2, x in rows:
        if f2 < best:
            front.append((f1, f2, x)); best = f2
    prev, slabs = 1.4, []
    for f1, f2, x in front:
        slabs.append((prev - f2, f1, f2, x)); prev = f2
    slabs.sort(key=lambda t: -t[0])
    return [(f1, f2, x, w) for w, f1, f2, x in slabs[:n]]


def pick_niches(front_csv: str, n: int) -> list:
    rows = []
    with open(front_csv, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            gs = sorted((c for c in r if c.startswith("x")), key=lambda c: int(c[1:]))
            if len(gs) != 20:
                continue
            x = [float(r[c]) if i < N_CONT else int(float(r[c])) for i, c in enumerate(gs)]
            rows.append((float(r["f1"]), float(r["f2"]), x))
    # best f1 in each of n geometric f2 bands: spreads the niches over the front
    rows.sort(key=lambda t: t[1])
    if not rows:
        return []
    lo = max(min(t[1] for t in rows), 1e-6)
    hi = max(t[1] for t in rows)
    edges = np.geomspace(lo, hi, n + 1)
    out = []
    for k in range(n):
        sel = [t for t in rows if edges[k] <= t[1] <= edges[k + 1]]
        if sel:
            out.append(min(sel, key=lambda t: t[0]))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--time-limit", type=float, default=600.0)
    ap.add_argument("--niches", type=int, default=12)
    ap.add_argument("--screen-margin", type=float, default=0.010)
    ap.add_argument("--grid", type=int, default=5)
    ap.add_argument("--n-exact", type=int, default=2)
    ap.add_argument("--front", default="")
    ap.add_argument("--out", default="experiments/results/cmaes")
    ap.add_argument("--tag", default="cmaes")
    ap.add_argument("--by-slab", action="store_true",
                    help="choose niches by f2 slab width (area per unit f1)")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--cold", action="store_true",
                    help="replace each niche template's 8 coarse orbital "
                         "parameters with fresh random draws, keeping the "
                         "f2-determining genes so the niche (and therefore f2) "
                         "is identical to the warm-start arm")
    ap.add_argument("--sigma0", type=float, default=0.03,
                    help="initial CMA-ES step in normalized space; the niche "
                         "templates are already strong, so this is a LOCAL refinement")
    args = ap.parse_args()

    import pykep as pk
    from evaluator.constellations_udp import udp
    from optimizer.rover_geometry import (compatibility_matrix,
                                          rover_constraint_value,
                                          rover_distance_matrix)

    d = rover_distance_matrix(udp.lambdas, udp.phis, pk.EARTH_RADIUS / 1000.0)
    compatible = compatibility_matrix(d, float(udp._min_rover_dist))
    rdist = rover_distance_matrix(udp.lambdas, udp.phis, float(udp.R_p))
    min_rd = float(udp._min_rover_dist)
    lb, ub = udp.get_bounds()
    dt = epoch_interval(udp)
    params = BilevelParams(grid=args.grid, n_exact=args.n_exact)

    front = args.front or max(
        glob.glob("experiments/results/final*/pooled_front_*pts_*.csv"),
        key=os.path.getmtime)
    if args.by_slab:
        picked = pick_niches_by_slab(front, args.niches)
        if args.of > 1:
            picked = picked[args.shard::args.of]
        niches = [(f1, f2, x) for f1, f2, x, _ in picked]
        widths = [w for _, _, _, w in picked]
        print(f"front {os.path.basename(front)} -> {len(niches)} widest-slab "
              f"niches (shard {args.shard}/{args.of}), slab sum "
              f"{sum(widths):.4f}", flush=True)
    else:
        niches = pick_niches(front, args.niches)
        print(f"front {os.path.basename(front)} -> {len(niches)} niches", flush=True)

    archive = ParetoArchive()
    counters = {"screened": 0, "phase": 0, "fast": 0, "exact": 0}
    n_added = [0]

    def f2_of(z):
        return (float(z[ETA1_I]) * int(z[10]) * int(z[11])
                + float(z[ETA2_I]) * int(z[13]) * int(z[14])) / 100000.0

    def on_point(x, f1, c2):
        f2 = f2_of(x)
        if not (f2 < 1.4 and f1 < 1.2):
            return
        c1 = rover_constraint_value(rdist, [int(v) for v in x[-4:]], min_rd)
        if not is_feasible(c1, c2):
            return
        if archive.try_insert(list(x), f1, f2, c1, c2):
            n_added[0] += 1

    rng = np.random.default_rng(args.seed)
    if args.cold:
        from optimizer.cmaes_geometry import FREE
        cold = []
        for f1_0, f2_0, tmpl in niches:
            t = list(tmpl)
            for i in FREE:
                t[i] = float(rng.uniform(lb[i], ub[i]))
            cold.append((f1_0, f2_0, t))
        niches = cold
        print("COLD START: coarse orbital parameters randomized; f2 niches "
              "unchanged so the comparison against warm start is paired",
              flush=True)
    per = args.time_limit / max(len(niches), 1)
    t0 = time.time()
    improved = 0
    print(f"=== CMA-ES seed {args.seed}: {len(niches)} niches, {per:.0f}s each ===",
          flush=True)
    for k, (f1_0, f2_0, tmpl) in enumerate(niches):
        if time.time() - t0 > args.time_limit:
            break
        bf1, bx = niche_cmaes(udp, tmpl, compatible, rng, params, lb, ub,
                              pk.MU_EARTH, pk.EARTH_RADIUS, dt, per,
                              args.screen_margin, on_point, counters,
                              sigma0=args.sigma0)
        tag = ""
        if bx is not None and bf1 < f1_0 - 1e-12:
            improved += 1
            tag = f"  IMPROVED {f1_0 - bf1:+.6f}"
        print(f"  niche {k+1}/{len(niches)} f2={f2_0:.5f}: f1 {f1_0:.6f} -> "
              f"{bf1:.6f}{tag} | screened {counters['screened']} phase "
              f"{counters['phase']} | {time.time()-t0:.0f}s", flush=True)

    hv = metrics.hypervolume(archive.objective_points())
    os.makedirs(args.out, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    path = os.path.join(args.out, f"{args.tag}_seed{args.seed}_{stamp}_archive.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([f"x{i}" for i in range(20)] + ["f1", "f2", "c1", "c2"])
        for e in archive.entries:
            w.writerow(list(e.chromosome) + [e.f1, e.f2, e.c1, e.c2])

    summary = os.path.join(args.out, "cmaes_summary.csv")
    cols = ["seed", "tag", "sigma0", "niches", "niches_improved", "screened",
            "phase_solved", "inner_fast", "inner_exact", "archive_size",
            "points_added", "surrogate_hv", "best_f1", "elapsed_seconds", "path"]
    row = [args.seed, args.tag, args.sigma0, len(niches), improved, counters["screened"],
           counters["phase"], counters["fast"], counters["exact"],
           len(archive.entries), n_added[0], f"{hv:.10f}",
           f"{min((e.f1 for e in archive.entries), default=float('nan')):.10f}",
           f"{time.time()-t0:.1f}", path]
    new = not os.path.exists(summary)
    with open(summary, "a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(cols)
        w.writerow(row)

    print(f"\nniches improved {improved}/{len(niches)} | screened "
          f"{counters['screened']} | phase-solved {counters['phase']} | "
          f"official calls 0")
    print(f"archive {len(archive.entries)} ({n_added[0]} added) | SURROGATE HV "
          f"{hv:.7f} | {time.time()-t0:.0f}s")
    print(f"archive: {path}")


if __name__ == "__main__":
    main()
