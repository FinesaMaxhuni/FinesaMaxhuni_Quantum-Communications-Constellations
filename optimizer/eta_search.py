"""Geometry search that amortizes each build over several eta pairs.

Adapted from the structure in colleague repository B (`solver/search.py`):

* The genome is the 14 geometry variables plus `log(eta1)`, `log(eta2)`.
  eta enters every edge weight as `-log(eta)`, so log space is the
  parameterization the objective actually sees; mutating eta linearly in
  [1, 1000] spends most of its steps in a region where the objective barely
  moves.
* The four rover genes are **not** in the genome. They are recomputed
  exactly per candidate by branch and bound, so the search never wastes
  effort on a decision it can solve optimally.
* Each child's geometry is built **once** and then evaluated at several eta
  pairs. The build dominates the cost (~0.041 s against ~0.014 s per eta
  query), so evaluating `n_eta` pairs per build yields roughly `n_eta`
  times more front candidates per unit of work.
* Crossover inherits whole blocks: Walker 1 together with `log(eta1)`, and
  Walker 2 with `log(eta2)`, because a constellation's elements and its
  quality factor only make sense together.

Everything is exact: `f1`, `f2`, `c1` and `c2` all come from the validated
cached-geometry evaluation, so no official evaluator call is spent during
search. Official calls confirm the archive at the end.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import List, Optional, Sequence, Tuple

import numpy as np

from optimizer.archive import ParetoArchive, dominates, is_feasible
from optimizer.eta_curve import GeometryCache

ETA1_I, ETA2_I = 4, 9
GEOM_CONT = (0, 1, 2, 3, 5, 6, 7, 8)
GEOM_INT = (10, 11, 12, 13, 14, 15)
BLOCK1 = (0, 1, 2, 3, 10, 11, 12)      # Walker 1 elements, pairs with log eta1
BLOCK2 = (5, 6, 7, 8, 13, 14, 15)      # Walker 2 elements, pairs with log eta2
REF1, REF2 = 1.2, 1.4


@dataclass
class EtaSearchParams:
    n_eta: int = 6                 # eta pairs evaluated per geometry build
    p_immigrant: float = 0.10
    p_crossover: float = 0.35
    sigma_lo: float = -3.0         # geometry step, log-uniform decades
    sigma_hi: float = -0.6
    p_int: float = 0.25
    eta_sigma: float = 0.45        # stddev of the log-eta step
    eta_lo: float = 1.0
    eta_hi: float = 1000.0


@dataclass
class EtaSearchResult:
    archive: ParetoArchive
    n_official: int
    n_surrogate: int               # eta evaluations (NOT official calls)
    n_builds: int                  # geometry builds
    n_generated: int
    n_feasible: int
    n_infeasible: int
    n_accepted: int
    n_confirm_calls: int
    n_confirm_rejected: int
    elapsed: float
    best_f1: float
    best_f2: float


def _clip_geom(x: List[float], lb, ub) -> List[float]:
    for i in GEOM_CONT:
        x[i] = float(min(max(x[i], lb[i]), ub[i]))
    for i in GEOM_INT:
        x[i] = int(min(max(int(round(x[i])), int(lb[i])), int(ub[i])))
    return x


def random_geometry(rng: np.random.Generator, lb, ub) -> List[float]:
    x = [0.0] * 20
    for i in GEOM_CONT:
        x[i] = float(rng.uniform(lb[i], ub[i]))
    for i in GEOM_INT:
        x[i] = int(rng.integers(int(lb[i]), int(ub[i]) + 1))
    x[ETA1_I] = float(rng.uniform(lb[ETA1_I], ub[ETA1_I]))
    x[ETA2_I] = float(rng.uniform(lb[ETA2_I], ub[ETA2_I]))
    for i in range(16, 20):
        x[i] = int(rng.integers(0, 100))
    return x


def mutate_geometry(rng, parent: Sequence[float], lb, ub,
                    p: EtaSearchParams) -> List[float]:
    sigma = 10.0 ** rng.uniform(p.sigma_lo, p.sigma_hi)
    x = list(parent)
    for i in GEOM_CONT:
        x[i] = float(x[i]) + rng.normal(0.0, sigma * (ub[i] - lb[i]))
    for i in GEOM_INT:
        if rng.random() < p.p_int:
            x[i] = int(x[i]) + int(rng.integers(-2, 3))
    return _clip_geom(x, lb, ub)


def crossover_blocks(rng, a: Sequence[float], b: Sequence[float],
                     lb, ub) -> List[float]:
    x = list(a)
    first, second = (a, b) if rng.random() < 0.5 else (b, a)
    for i in BLOCK1:
        x[i] = first[i]
    x[ETA1_I] = first[ETA1_I]
    for i in BLOCK2:
        x[i] = second[i]
    x[ETA2_I] = second[ETA2_I]
    return _clip_geom(x, lb, ub)


def eta_pairs_around(rng, parent: Sequence[float], p: EtaSearchParams
                     ) -> List[Tuple[float, float]]:
    """The parent's own pair plus `n_eta - 1` log-scaled displacements.

    Working in log space matters: eta reaches the objective only through
    `-log(eta)`, so a multiplicative step is a uniform step in the quantity
    the objective responds to.
    """
    lo, hi = math.log(p.eta_lo), math.log(p.eta_hi)
    a0 = math.log(max(float(parent[ETA1_I]), p.eta_lo))
    b0 = math.log(max(float(parent[ETA2_I]), p.eta_lo))
    out = [(math.exp(a0), math.exp(b0))]
    for _ in range(p.n_eta - 1):
        if rng.random() < 0.25:            # occasional long jump
            a = rng.uniform(lo, hi)
            b = rng.uniform(lo, hi)
        else:
            a = a0 + rng.normal(0.0, p.eta_sigma)
            b = b0 + rng.normal(0.0, p.eta_sigma)
        out.append((math.exp(min(max(a, lo), hi)), math.exp(min(max(b, lo), hi))))
    return out


def run_eta_search(udp, rng: np.random.Generator, compatible: np.ndarray,
                   max_official: int, max_builds: int = 0,
                   params: Optional[EtaSearchParams] = None,
                   seed_points: Optional[Sequence[Sequence[float]]] = None,
                   time_limit: float = 0.0,
                   verbose: bool = True) -> EtaSearchResult:
    if params is None:
        params = EtaSearchParams()
    lb, ub = udp.get_bounds()
    archive = ParetoArchive()
    t0 = time.time()
    n_off = n_surr = n_builds = n_gen = 0
    n_feas = n_infeas = n_acc = 0
    n_confirm = n_rej = 0

    from optimizer.rover_geometry import (rover_constraint_value,
                                          rover_distance_matrix)
    rdist = rover_distance_matrix(udp.lambdas, udp.phis, float(udp.R_p))
    min_rd = float(udp._min_rover_dist)

    def consider(x, f1, f2, c2) -> None:
        nonlocal n_feas, n_infeas, n_acc
        idx = [int(v) for v in x[-4:]]
        c1 = rover_constraint_value(rdist, idx, min_rd)
        if not is_feasible(c1, c2) or f1 >= REF1 or f2 >= REF2:
            n_infeas += 1
            return
        n_feas += 1
        if archive.try_insert(list(x), f1, f2, c1, c2):
            n_acc += 1

    if seed_points:
        for sp in seed_points:
            cache = GeometryCache(udp, list(sp))
            n_builds += 1
            if not cache.ok:
                continue
            got = cache.evaluate_eta(float(sp[ETA1_I]), float(sp[ETA2_I]), compatible)
            n_surr += 1
            if got:
                consider(*got)
        if verbose:
            print(f"  seeded from {len(seed_points)} points -> archive "
                  f"{len(archive.entries)}", flush=True)

    while True:
        if max_builds and n_builds >= max_builds:
            break
        if time_limit and time.time() - t0 > time_limit:
            break
        n_gen += 1
        entries = list(archive.entries)
        u = rng.random()
        if not entries or u < params.p_immigrant:
            child = random_geometry(rng, lb, ub)
        elif u < params.p_immigrant + params.p_crossover and len(entries) >= 2:
            i, j = rng.choice(len(entries), size=2, replace=False)
            child = crossover_blocks(rng, entries[i].chromosome,
                                     entries[j].chromosome, lb, ub)
        else:
            parent = entries[int(rng.integers(len(entries)))]
            child = mutate_geometry(rng, parent.chromosome, lb, ub, params)

        cache = GeometryCache(udp, child)
        n_builds += 1
        if not cache.ok:
            continue
        # c2 is pure geometry: reject the whole build once, not per eta
        for (a, b) in eta_pairs_around(rng, child, params):
            got = cache.evaluate_eta(a, b, compatible)
            n_surr += 1
            if got:
                consider(*got)

        if verbose and n_builds % 250 == 0:
            bf1 = min((e.f1 for e in archive.entries), default=float("nan"))
            print(f"  builds {n_builds:6d} | eta evals {n_surr:7d} | archive "
                  f"{len(archive.entries):5d} | best f1 {bf1:.6f} | "
                  f"{time.time()-t0:.0f}s", flush=True)

    # Official confirmation. With max_official == 0 the search returns its
    # surrogate archive unconfirmed; the caller is then responsible for
    # officially evaluating whatever it finally selects. The surrogate is
    # exact (validated to 2.2e-16 against udp.fitness), but a Hypervolume
    # built on it is still labelled surrogate-derived until confirmed.
    if max_official <= 0:
        ent = list(archive.entries)
        return EtaSearchResult(
            archive=archive, n_official=0, n_surrogate=n_surr,
            n_builds=n_builds, n_generated=n_gen, n_feasible=n_feas,
            n_infeasible=n_infeas, n_accepted=n_acc, n_confirm_calls=0,
            n_confirm_rejected=0, elapsed=time.time() - t0,
            best_f1=min((e.f1 for e in ent), default=float("nan")),
            best_f2=min((e.f2 for e in ent), default=float("nan")))

    confirmed = ParetoArchive()
    for e in list(archive.entries):
        if n_confirm >= max_official:
            break
        o = udp.fitness(list(e.chromosome))
        n_confirm += 1
        n_off += 1
        f1, f2, c1, c2 = (float(o[0]), float(o[1]), float(o[2]), float(o[3]))
        if is_feasible(c1, c2) and f1 < REF1 and f2 < REF2:
            confirmed.try_insert(list(e.chromosome), f1, f2, c1, c2)
        else:
            n_rej += 1
    if verbose:
        print(f"  official confirmation: {n_confirm} calls, {n_rej} rejected, "
              f"archive {len(archive.entries)} -> {len(confirmed.entries)}", flush=True)

    ent = list(confirmed.entries)
    return EtaSearchResult(
        archive=confirmed, n_official=n_off, n_surrogate=n_surr,
        n_builds=n_builds, n_generated=n_gen, n_feasible=n_feas,
        n_infeasible=n_infeas, n_accepted=n_acc, n_confirm_calls=n_confirm,
        n_confirm_rejected=n_rej, elapsed=time.time() - t0,
        best_f1=min((e.f1 for e in ent), default=float("nan")),
        best_f2=min((e.f2 for e in ent), default=float("nan")))
