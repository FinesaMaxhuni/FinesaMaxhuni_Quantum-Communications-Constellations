"""Bilevel optimizer: outer coarse geometry, inner along-track phase.

Why bilevel
-----------
`f1` is sampled at 10 yearly epochs. A change in the semi-major axis of
order 1e-5 leaves the orbit's shape untouched but shifts each satellite's
along-track phase by roughly `k*u` at epoch k. One full phase period is a
change in `a` of only 3.2e-05 to 8.9e-05, while any mutation large enough
to change the orbit meaningfully crosses many periods. The two effects live
on scales three orders of magnitude apart, so a single-level search over
`a` cannot resolve both: every geometry it proposes lands on an essentially
random phase.

Splitting them fixes that:

* the **outer** level mutates the coarse geometry - `e, i, w` for both
  walkers, the integer structure `S, P, F`, `log(eta)`, and `a` on a scale
  far larger than a phase period, i.e. it decides the orbit's *shape*;
* the **inner** level holds the coarse geometry fixed and resolves the
  phase, scanning `(u1, u2)` over one full period in each walker and
  converting each phase back to `a` through the exact mean-motion relation.

The outer objective therefore becomes "the best `f1` this geometry family
can reach", which is far smoother than "the `f1` of one random phase of this
geometry".

`a` does not appear in `f2 = (eta1*N1 + eta2*N2)/100000`, so the inner level
changes `f1` only - it can never move a point along the `f2` axis.

Cost control, and the one approximation
---------------------------------------
Scoring all 100 rover candidates dominates a build (0.078 s against 0.018 s
for four). The inner scan therefore ranks phases using the incumbent rover
set, and only the best `n_exact` phases are re-evaluated with the full
100-candidate branch and bound. The *ranking* is thus heuristic; every
value this module returns is exact, because the returned candidate is
always one that was evaluated with the full exact model. This is the only
approximation in the module and it affects which phase is chosen, never
what a chosen phase is worth.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import List, Optional, Sequence, Tuple

import numpy as np

from optimizer.archive import ParetoArchive, is_feasible
from optimizer.phase_refine import (A1_I, A2_I, da_for_phase, epoch_interval,
                                    phase_periods)
from optimizer.rover_f1 import RoverCostModel, optimal_rover_set

ETA1_I, ETA2_I = 4, 9
SHAPE_CONT = (1, 2, 3, 6, 7, 8)        # e, i, w for both walkers
STRUCT_INT = (10, 11, 12, 13, 14, 15)  # S, P, F for both walkers
BLOCK1 = (1, 2, 3, 10, 11, 12)
BLOCK2 = (6, 7, 8, 13, 14, 15)
REF1, REF2 = 1.2, 1.4


@dataclass
class BilevelParams:
    grid: int = 6                 # inner phase lattice, grid x grid
    n_exact: int = 3              # phases re-checked with full rover B&B
    polish_rounds: int = 1
    p_immigrant: float = 0.08
    p_crossover: float = 0.30
    shape_sigma_lo: float = -2.5  # decades for e/i/w steps
    shape_sigma_hi: float = -0.7
    a_sigma_lo: float = -3.0      # decades for the COARSE part of a
    a_sigma_hi: float = -1.3
    p_int: float = 0.25
    eta_sigma: float = 0.40       # log-eta step
    screen: bool = True           # cheap plain evaluation before phase solve
    screen_margin: float = 0.012  # phase-solve only if within this f1 of the front


@dataclass
class BilevelResult:
    archive: ParetoArchive
    n_outer: int
    n_inner_fast: int             # 4-rover phase evaluations (surrogate)
    n_inner_exact: int            # 100-rover exact evaluations (surrogate)
    n_official: int
    n_feasible: int
    n_infeasible: int
    n_accepted: int
    elapsed: float
    best_f1: float
    best_f2: float
    n_screened: int = 0           # cheap plain evaluations
    n_phase_solved: int = 0       # candidates that passed the screen


def _clip(x: List[float], lb, ub) -> List[float]:
    for i in list(SHAPE_CONT) + [A1_I, A2_I, ETA1_I, ETA2_I]:
        x[i] = float(min(max(x[i], lb[i]), ub[i]))
    for i in STRUCT_INT:
        x[i] = int(min(max(int(round(x[i])), int(lb[i])), int(ub[i])))
    return x


def mutate_coarse(rng, parent: Sequence[float], lb, ub,
                  p: BilevelParams) -> List[float]:
    """Mutate the orbit's shape, structure and quality - never its phase.

    `a` is moved on its own, deliberately coarse scale: large enough to
    change the orbit, with the resulting phase left for the inner solver.
    """
    x = list(parent)
    s = 10.0 ** rng.uniform(p.shape_sigma_lo, p.shape_sigma_hi)
    for i in SHAPE_CONT:
        x[i] = float(x[i]) + rng.normal(0.0, s * (ub[i] - lb[i]))
    sa = 10.0 ** rng.uniform(p.a_sigma_lo, p.a_sigma_hi)
    for i in (A1_I, A2_I):
        x[i] = float(x[i]) + rng.normal(0.0, sa * (ub[i] - lb[i]))
    for i in STRUCT_INT:
        if rng.random() < p.p_int:
            x[i] = int(x[i]) + int(rng.integers(-2, 3))
    for i in (ETA1_I, ETA2_I):
        lo, hi = math.log(max(lb[i], 1e-9)), math.log(ub[i])
        v = math.log(max(float(x[i]), lb[i])) + rng.normal(0.0, p.eta_sigma)
        x[i] = float(math.exp(min(max(v, lo), hi)))
    return _clip(x, lb, ub)


def crossover_coarse(rng, a: Sequence[float], b: Sequence[float],
                     lb, ub) -> List[float]:
    """Inherit each walker whole: shape, structure, `a` and its eta."""
    x = list(a)
    first, second = (a, b) if rng.random() < 0.5 else (b, a)
    for i in BLOCK1:
        x[i] = first[i]
    x[A1_I], x[ETA1_I] = first[A1_I], first[ETA1_I]
    for i in BLOCK2:
        x[i] = second[i]
    x[A2_I], x[ETA2_I] = second[A2_I], second[ETA2_I]
    return _clip(x, lb, ub)


def random_coarse(rng, lb, ub) -> List[float]:
    x = [0.0] * 20
    for i in list(SHAPE_CONT) + [A1_I, A2_I, ETA1_I, ETA2_I]:
        x[i] = float(rng.uniform(lb[i], ub[i]))
    for i in STRUCT_INT:
        x[i] = int(rng.integers(int(lb[i]), int(ub[i]) + 1))
    for i in range(16, 20):
        x[i] = int(rng.integers(0, 100))
    return x


def inner_phase_solve(udp, x: Sequence[float], compatible: np.ndarray,
                      p: BilevelParams, lb, ub, mu: float, radius: float,
                      dt: float, counters: dict) -> Optional[Tuple[list, float, float]]:
    """Best phase for this coarse geometry. Returns `(chromosome, f1, c2)`.

    Stage 1 ranks a `grid x grid` lattice of phases cheaply, scoring only
    the incumbent rovers. Stage 2 re-evaluates the best `n_exact` of them
    with the full 100-candidate branch and bound, so the returned value is
    exact.
    """
    p1, p2 = phase_periods(x)
    incumbent = [int(v) for v in x[-4:]]
    if len(set(incumbent)) != 4:
        incumbent = None

    def make(a1: float, a2: float) -> Optional[list]:
        if not (lb[A1_I] <= a1 <= ub[A1_I] and lb[A2_I] <= a2 <= ub[A2_I]):
            return None
        y = list(x)
        y[A1_I], y[A2_I] = float(a1), float(a2)
        return y

    # ---- stage 1: cheap ranking over the phase lattice ----------------
    ranked: List[Tuple[float, list]] = []
    for i in range(p.grid):
        u1 = p1 * i / p.grid
        d1 = da_for_phase(float(x[A1_I]), u1, p1, mu, radius, dt)
        for j in range(p.grid):
            u2 = p2 * j / p.grid
            d2 = da_for_phase(float(x[A2_I]), u2, p2, mu, radius, dt)
            y = make(float(x[A1_I]) + d1, float(x[A2_I]) + d2)
            if y is None:
                continue
            try:
                if incumbent is not None:
                    m = RoverCostModel(udp, y, candidates=incumbent)
                    counters["fast"] += 1
                    f1 = m.f1_of_set(incumbent)
                else:
                    m = RoverCostModel(udp, y)
                    counters["exact"] += 1
                    best, _ = optimal_rover_set(m.cost_vector(), compatible,
                                                int(udp.n_rovers))
                    y[-4:] = [int(r) for r in best]
                    f1 = m.f1_of_set(best)
            except Exception:
                continue
            if math.isfinite(f1):
                ranked.append((f1, y))
    if not ranked:
        return None
    ranked.sort(key=lambda t: t[0])

    # ---- stage 2: exact evaluation of the most promising phases -------
    best: Optional[Tuple[list, float, float]] = None
    for _, y in ranked[:max(1, p.n_exact)]:
        try:
            m = RoverCostModel(udp, y)
            counters["exact"] += 1
            rs, _ = optimal_rover_set(m.cost_vector(), compatible,
                                      int(udp.n_rovers))
        except Exception:
            continue
        z = list(y)
        z[-4:] = [int(r) for r in rs]
        f1 = m.f1_of_set(rs)
        c2 = m.c2_of_set(rs)
        if c2 > 0.0 or not (f1 < REF1):
            continue
        if best is None or f1 < best[1]:
            best = (z, f1, c2)
    if best is None:
        return None

    # ---- local polish at half the lattice spacing ---------------------
    step1, step2 = p1 / p.grid / 2.0, p2 / p.grid / 2.0
    for _ in range(p.polish_rounds):
        improved = False
        a1c, a2c = best[0][A1_I], best[0][A2_I]
        for d1, d2 in ((step1, 0.0), (-step1, 0.0), (0.0, step2), (0.0, -step2),
                       (step1, step2), (-step1, -step2)):
            y = make(a1c + da_for_phase(a1c, d1, p1, mu, radius, dt),
                     a2c + da_for_phase(a2c, d2, p2, mu, radius, dt))
            if y is None:
                continue
            try:
                m = RoverCostModel(udp, y)
                counters["exact"] += 1
                rs, _ = optimal_rover_set(m.cost_vector(), compatible,
                                          int(udp.n_rovers))
            except Exception:
                continue
            z = list(y)
            z[-4:] = [int(r) for r in rs]
            f1 = m.f1_of_set(rs)
            c2 = m.c2_of_set(rs)
            if c2 <= 0.0 and f1 < best[1]:
                best, improved = (z, f1, c2), True
        step1 /= 2.0
        step2 /= 2.0
        if not improved:
            break
    return best


def plain_evaluate(udp, x: Sequence[float], compatible: np.ndarray
                   ) -> Optional[Tuple[list, float, float]]:
    """One exact evaluation of the geometry as proposed, at its own phase.

    This is the cheap screen: 0.066 s against 1.06 s for a full phase solve
    (measured). A controlled A/B over 25 random geometries showed the phase
    solve is worth a mean of +0.004402 in `f1` (22 of 24 improved), but it
    costs 16.1x more - so spending it on every candidate, as the first
    version of this optimizer did, wastes most of the budget on geometries
    that were never going to reach the front.
    """
    try:
        m = RoverCostModel(udp, list(x))
        rs, _ = optimal_rover_set(m.cost_vector(), compatible, int(udp.n_rovers))
    except Exception:
        return None
    y = list(x)
    y[-int(udp.n_rovers):] = [int(r) for r in rs]
    return y, m.f1_of_set(rs), m.c2_of_set(rs)


def run_bilevel(udp, rng, compatible: np.ndarray,
                params: Optional[BilevelParams] = None,
                seed_points: Optional[Sequence[Sequence[float]]] = None,
                time_limit: float = 0.0, max_outer: int = 0,
                verbose: bool = True) -> BilevelResult:
    import pykep as pk

    from optimizer.rover_geometry import (rover_constraint_value,
                                          rover_distance_matrix)

    if params is None:
        params = BilevelParams()
    lb, ub = udp.get_bounds()
    dt = epoch_interval(udp)
    mu, radius = pk.MU_EARTH, pk.EARTH_RADIUS
    rdist = rover_distance_matrix(udp.lambdas, udp.phis, float(udp.R_p))
    min_rd = float(udp._min_rover_dist)

    archive = ParetoArchive()
    counters = {"fast": 0, "exact": 0}
    n_outer = n_feas = n_infeas = n_acc = 0
    n_screened = n_phase = 0
    t0 = time.time()

    def f2_of(z) -> float:
        return (float(z[ETA1_I]) * int(z[10]) * int(z[11])
                + float(z[ETA2_I]) * int(z[13]) * int(z[14])) / 100000.0

    def consider(z, f1, c2) -> None:
        nonlocal n_feas, n_infeas, n_acc
        f2 = f2_of(z)
        if not (f2 < REF2):
            n_infeas += 1
            return
        c1 = rover_constraint_value(rdist, [int(v) for v in z[-4:]], min_rd)
        if not is_feasible(c1, c2) or f1 >= REF1:
            n_infeas += 1
            return
        n_feas += 1
        if archive.try_insert(list(z), f1, f2, c1, c2):
            n_acc += 1

    if seed_points:
        for sp in seed_points:
            got = inner_phase_solve(udp, list(sp), compatible, params, lb, ub,
                                    mu, radius, dt, counters)
            n_outer += 1
            if got:
                consider(*got)
        if verbose:
            print(f"  seeded {len(seed_points)} geometries -> archive "
                  f"{len(archive.entries)}", flush=True)

    while True:
        if max_outer and n_outer >= max_outer:
            break
        if time_limit and time.time() - t0 > time_limit:
            break
        entries = list(archive.entries)
        u = rng.random()
        if not entries or u < params.p_immigrant:
            child = random_coarse(rng, lb, ub)
        elif u < params.p_immigrant + params.p_crossover and len(entries) >= 2:
            i, j = rng.choice(len(entries), size=2, replace=False)
            child = crossover_coarse(rng, entries[i].chromosome,
                                     entries[j].chromosome, lb, ub)
        else:
            par = entries[int(rng.integers(len(entries)))]
            child = mutate_coarse(rng, par.chromosome, lb, ub, params)

        n_outer += 1
        if params.screen:
            scr = plain_evaluate(udp, child, compatible)
            n_screened += 1
            counters["exact"] += 1
            if scr is None:
                continue
            sx, sf1, sc2 = scr
            sf2 = f2_of(sx)
            if sc2 <= 0.0 and sf1 < REF1 and sf2 < REF2:
                consider(sx, sf1, sc2)          # keep the cheap point too
            # Phase-solve only if this geometry is already close enough to
            # the front that the ~0.0044 the phase solve typically buys
            # could plausibly carry it onto the front.
            best_at_f2 = min((e.f1 for e in archive.entries if e.f2 <= sf2),
                             default=float("inf"))
            if not (sf1 - best_at_f2 < params.screen_margin):
                continue
            child = sx
        got = inner_phase_solve(udp, child, compatible, params, lb, ub,
                                mu, radius, dt, counters)
        n_phase += 1
        if got:
            consider(*got)

        if verbose and n_outer % 100 == 0:
            bf = min((e.f1 for e in archive.entries), default=float("nan"))
            print(f"  outer {n_outer:5d} | screened {n_screened:5d} phase {n_phase:4d} | inner fast {counters['fast']:7d} "
                  f"exact {counters['exact']:6d} | archive {len(archive.entries):4d} "
                  f"| best f1 {bf:.6f} | {time.time()-t0:.0f}s", flush=True)

    ent = list(archive.entries)
    return BilevelResult(
        archive=archive, n_outer=n_outer, n_screened=n_screened,
        n_phase_solved=n_phase, n_inner_fast=counters["fast"],
        n_inner_exact=counters["exact"], n_official=0, n_feasible=n_feas,
        n_infeasible=n_infeas, n_accepted=n_acc, elapsed=time.time() - t0,
        best_f1=min((e.f1 for e in ent), default=float("nan")),
        best_f2=min((e.f2 for e in ent), default=float("nan")))
