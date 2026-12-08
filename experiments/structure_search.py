"""Structure-level discovery: keep the orbital geometry, change (S1,P1,S2,P2).

The front is 84.8% one structure, (4,2,6,2), and only 22 of 3,969 possible
(S1,P1,S2,P2) combinations have ever appeared in it. The previous sprint
showed that randomizing the *orbital* parameters fails - a random geometry
starts ~0.005-0.008 worse in f1 and short CMA-ES cannot recover. So this
search does the opposite: it keeps the incumbent's orbital elements (warm)
and varies only the structure.

For a fixed target f2, the structure determines the eta pair:

    f2 * 1e5 = eta1*N1 + eta2*N2,   N1 = S1*P1, N2 = S2*P2

so with the incumbent's split `share` between the two walkers,
`eta1 = share*B/N1` and `eta2 = (1-share)*B/N2`. Every candidate therefore
lands on *exactly* the niche's f2, which makes any f1 gain a pure
Hypervolume gain and makes structures directly comparable.

Compute is allocated adaptively: a cheap plain evaluation screens many
structures, then the best few get the expensive phase solve, then the very
best gets a short CMA-ES polish on its orbital parameters.

    python -m experiments.structure_search --seed 11 --time-limit 600 \
        --niches 6 --shard 0 --of 4 --out experiments/results/structure
"""
from __future__ import annotations

import argparse, csv, glob, os, time
import numpy as np

from optimizer.archive import ParetoArchive, is_feasible
from optimizer.bilevel_phase import BilevelParams, inner_phase_solve, plain_evaluate
from optimizer.cmaes_geometry import FREE, niche_cmaes
from optimizer.phase_refine import epoch_interval
from utils import metrics

N_CONT = 10
E1, E2 = 4, 9
S1_I, P1_I, S2_I, P2_I = 10, 11, 13, 14


def widest_niches(front_csv: str, n: int) -> list:
    rows = []
    with open(front_csv, encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            f1, f2 = float(r["f1"]), float(r["f2"])
            if f1 >= 1.2 or f2 >= 1.4:
                continue
            x = [float(r[f"x{i}"]) if i < N_CONT else int(float(r[f"x{i}"]))
                 for i in range(20)]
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
    return slabs[:n]


def valid_structures(rng, lb, ub, B, share, n):
    """Every (S1,P1,S2,P2) whose required eta pair is inside the bounds.

    For a target f2 the eta pair is forced: `eta1 = share*B/N1`,
    `eta2 = (1-share)*B/N2`. At high f2 that needs large N, so only a few
    structures are legal; at low f2 almost all are. Random sampling wasted
    the budget rediscovering illegal combinations, so the legal set is
    enumerated directly and shuffled.
    """
    lo_s, hi_s = int(lb[S1_I]), int(ub[S1_I])
    lo_p, hi_p = int(lb[P1_I]), int(ub[P1_I])
    out = []
    for s1 in range(lo_s, hi_s + 1):
        for p1 in range(lo_p, hi_p + 1):
            N1 = s1 * p1
            e1 = share * B / N1
            if not (lb[E1] <= e1 <= ub[E1]):
                continue
            for s2 in range(lo_s, hi_s + 1):
                for p2 in range(lo_p, hi_p + 1):
                    N2 = s2 * p2
                    e2 = (1.0 - share) * B / N2
                    if lb[E2] <= e2 <= ub[E2]:
                        out.append((s1, p1, s2, p2))
    rng.shuffle(out)
    return out[:n]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seed", type=int, required=True)
    ap.add_argument("--time-limit", type=float, default=600.0)
    ap.add_argument("--niches", type=int, default=6)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--of", type=int, default=1)
    ap.add_argument("--screen-structures", type=int, default=120)
    ap.add_argument("--top-phase", type=int, default=8)
    ap.add_argument("--front", default="")
    ap.add_argument("--out", default="experiments/results/structure")
    ap.add_argument("--tag", default="structure")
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
    params = BilevelParams(grid=5, n_exact=2)
    rng = np.random.default_rng(args.seed)

    front = args.front or max(
        glob.glob("experiments/results/final*/pooled_front_*pts_*.csv"),
        key=os.path.getmtime)
    niches = widest_niches(front, args.niches)
    if args.of > 1:
        niches = niches[args.shard::args.of]
    print(f"{len(niches)} niches (shard {args.shard}/{args.of}) from "
          f"{os.path.basename(front)}", flush=True)

    archive = ParetoArchive()
    n_screen = n_phase = n_added = 0
    tried = set()
    t0 = time.time()
    per = args.time_limit / max(len(niches), 1)

    def f2_of(z):
        return (float(z[E1]) * int(z[S1_I]) * int(z[P1_I])
                + float(z[E2]) * int(z[S2_I]) * int(z[P2_I])) / 100000.0

    def keep(x, f1, c2):
        nonlocal n_added
        f2 = f2_of(x)
        if not (f1 < 1.2 and f2 < 1.4):
            return
        c1 = rover_constraint_value(rdist, [int(v) for v in x[-4:]], min_rd)
        if not is_feasible(c1, c2):
            return
        if archive.try_insert(list(x), f1, f2, c1, c2):
            n_added += 1

    results = []
    for ni, (slab, f1_inc, f2_t, tmpl) in enumerate(niches):
        t_niche = time.time()
        B = f2_t * 100000.0
        n1 = int(tmpl[S1_I]) * int(tmpl[P1_I]); n2 = int(tmpl[S2_I]) * int(tmpl[P2_I])
        share = (float(tmpl[E1]) * n1) / max(B, 1e-9)
        share = float(min(max(share, 0.05), 0.95))
        cands = []
        for (s1, p1, s2, p2) in valid_structures(rng, lb, ub, B, share,
                                                 args.screen_structures):
            if time.time() - t_niche > per * 0.45:
                break
            N1, N2 = s1 * p1, s2 * p2
            e1 = share * B / N1
            e2 = (1.0 - share) * B / N2
            if not (lb[E1] <= e1 <= ub[E1] and lb[E2] <= e2 <= ub[E2]):
                continue
            x = list(tmpl)
            x[S1_I], x[P1_I], x[S2_I], x[P2_I] = s1, p1, s2, p2
            x[E1], x[E2] = float(e1), float(e2)
            got = plain_evaluate(udp, x, compatible)
            n_screen += 1
            tried.add((s1, p1, s2, p2))
            if got is None:
                continue
            sx, sf1, sc2 = got
            if sc2 <= 0.0 and sf1 < 1.2:
                keep(sx, sf1, sc2)
                cands.append((sf1, sx, (s1, p1, s2, p2)))
        cands.sort(key=lambda t: t[0])
        best = (f1_inc, None, None)
        polish_seed = cands[0][1] if cands else None
        polish_st = cands[0][2] if cands else None
        for sf1, sx, st in cands[:args.top_phase]:
            if time.time() - t_niche > per * 0.80:
                break
            got = inner_phase_solve(udp, sx, compatible, params, lb, ub,
                                    pk.MU_EARTH, pk.EARTH_RADIUS, dt,
                                    {"fast": 0, "exact": 0})
            n_phase += 1
            if got is None:
                continue
            px, pf1, pc2 = got
            keep(px, pf1, pc2)
            if pf1 < best[0]:
                best = (pf1, px, st)
            if polish_seed is None or pf1 < best[0] + 1e-9:
                polish_seed, polish_st = px, st
        # Polish the best NEW structure found, whether or not it already
        # beats the incumbent: a fresh structure starts un-optimized, so
        # judging it before CMA-ES would reject it unfairly.
        if best[1] is None and polish_seed is not None:
            best = (min(best[0], 1e9), polish_seed, polish_st)
            best = (f1_inc, polish_seed, polish_st)
        if best[1] is not None and time.time() - t_niche < per:
            left = max(per - (time.time() - t_niche), 5.0)
            c = {"fast": 0, "exact": 0, "screened": 0, "phase": 0}
            bf1, bx = niche_cmaes(udp, best[1], compatible, rng, params, lb, ub,
                                  pk.MU_EARTH, pk.EARTH_RADIUS, dt, left,
                                  0.015, lambda x, f1, c2: keep(x, f1, c2), c,
                                  sigma0=0.03)
            if bx is not None and bf1 < best[0]:
                best = (bf1, bx, best[2])
        tag = f"  NEW STRUCTURE {best[2]} beats incumbent" if best[0] < f1_inc - 1e-12 else ""
        results.append((f2_t, f1_inc, best[0], best[2]))
        print(f"  niche {ni+1}/{len(niches)} f2={f2_t:.5f} slab={slab:.5f}: "
              f"f1 {f1_inc:.6f} -> {best[0]:.6f}{tag} | screened {n_screen} "
              f"phase {n_phase} | {time.time()-t0:.0f}s", flush=True)

    hv = metrics.hypervolume(archive.objective_points())
    os.makedirs(args.out, exist_ok=True)
    stamp = time.strftime("%Y%m%dT%H%M%S")
    path = os.path.join(args.out, f"{args.tag}_seed{args.seed}_{stamp}_archive.csv")
    with open(path, "w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow([f"x{i}" for i in range(20)] + ["f1", "f2", "c1", "c2"])
        for e in archive.entries:
            w.writerow(list(e.chromosome) + [e.f1, e.f2, e.c1, e.c2])
    print(f"\nstructures tried {len(tried)} | screened {n_screen} | phase {n_phase} "
          f"| official calls 0 | archive {len(archive.entries)} (+{n_added})")
    print(f"SURROGATE HV {hv:.7f} | {time.time()-t0:.0f}s\narchive: {path}")
    for f2_t, inc, got, st in results:
        if got < inc - 1e-12:
            print(f"  WIN f2={f2_t:.5f}: {inc:.6f} -> {got:.6f} with {st}")


if __name__ == "__main__":
    main()
