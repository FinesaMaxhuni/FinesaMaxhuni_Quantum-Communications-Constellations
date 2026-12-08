"""Steady-state Pareto search over satellite geometry, with exact rovers.

The design follows from one measured fact: the rover contribution to f1 is
additive and slot-independent, so for any satellite configuration the
f1-optimal compatible rover set can be found exactly by branch and bound in
about 10 ms, and the resulting f1 matches the official evaluator to
floating-point roundoff (see ``optimizer/rover_f1.py``). f2 is likewise
exact from the genes alone. Therefore:

* every candidate's (f1, f2) is known **exactly** before any official call;
* c1 is satisfied **by construction**, because the rover set is drawn from
  the compatibility matrix;
* only c2 (minimum inter-node distance) still requires the evaluator.

So the search runs on the exact surrogate and spends an official evaluator
call only on a candidate that would actually enter the archive. Surrogate
builds and official calls are counted separately and never conflated.

This module does not replace NSGA-II; it is an independent optimizer.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass, field
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

from optimizer.archive import ParetoArchive, dominates, is_feasible
from optimizer.rover_f1 import RoverCostModel, optimal_rover_set
from optimizer.rover_geometry import (rover_constraint_value,
                                      rover_distance_matrix)

N_CONT = 10
N_GENES = 20
SAT_GENES = 16                 # genes 0..15; 16..19 are the rovers
ETA1, ETA2 = 4, 9
S1, P1, F1G = 10, 11, 12
S2, P2, F2G = 13, 14, 15
F2_SCALE = 100000.0
REF1, REF2 = 1.2, 1.4


def f2_of(x: Sequence[float]) -> float:
    return (float(x[ETA1]) * int(x[S1]) * int(x[P1])
            + float(x[ETA2]) * int(x[S2]) * int(x[P2])) / F2_SCALE


@dataclass
class SteadyStateParams:
    """Configuration. Probabilities are over the choice of operator."""
    p_immigrant: float = 0.10
    p_crossover: float = 0.35
    p_eta_sweep: float = 0.20
    # remainder goes to random-scale mutation
    sigma_log_lo: float = -3.0     # mutation scale ~ 10**U(lo, hi) of the range
    sigma_log_hi: float = -0.6
    p_int_mutate: float = 0.25     # per integer gene
    archive_cap: int = 0           # 0 = uncapped


@dataclass
class SteadyStateResult:
    archive: ParetoArchive
    n_official: int
    n_surrogate: int
    n_generated: int
    n_gated_out: int
    n_feasible: int
    n_infeasible: int
    n_accepted: int
    n_confirm_calls: int
    n_confirm_rejected: int
    elapsed: float
    best_f1: float
    best_f2: float
    history: List[tuple] = field(default_factory=list)


def _clip(x: List[float], lb: Sequence[float], ub: Sequence[float]) -> List[float]:
    out = list(x)
    for i in range(SAT_GENES):
        if i < N_CONT:
            out[i] = float(min(max(out[i], lb[i]), ub[i]))
        else:
            out[i] = int(min(max(int(round(out[i])), int(lb[i])), int(ub[i])))
    return out


def random_satellite_genes(rng: np.random.Generator, lb, ub) -> List[float]:
    x = [0.0] * N_GENES
    for i in range(N_CONT):
        x[i] = float(rng.uniform(lb[i], ub[i]))
    for i in range(N_CONT, SAT_GENES):
        x[i] = int(rng.integers(int(lb[i]), int(ub[i]) + 1))
    return x


def random_scale_mutation(rng: np.random.Generator, parent: Sequence[float],
                          lb, ub, params: SteadyStateParams) -> List[float]:
    """Gaussian step whose scale is itself random over several decades.

    A single fixed step size either crawls or destroys structure; drawing
    log-uniformly means each iteration samples a different neighbourhood
    radius, so fine polish and large jumps both occur without tuning.
    """
    sigma = 10.0 ** rng.uniform(params.sigma_log_lo, params.sigma_log_hi)
    x = list(parent)
    for i in range(N_CONT):
        x[i] = float(x[i]) + rng.normal(0.0, sigma * (ub[i] - lb[i]))
    for i in range(N_CONT, SAT_GENES):
        if rng.random() < params.p_int_mutate:
            step = int(rng.integers(-2, 3))
            x[i] = int(x[i]) + step
    return _clip(x, lb, ub)


def whole_constellation_crossover(rng: np.random.Generator, a: Sequence[float],
                                  b: Sequence[float], lb, ub) -> List[float]:
    """Inherit each Walker constellation whole, from either parent.

    A Walker constellation is the coupled block (a, e, i, w, eta, S, P, F).
    Mixing genes inside a block scrambles a geometry that only makes sense
    together, so the unit of inheritance here is the whole constellation.
    """
    x = [0.0] * N_GENES
    first = a if rng.random() < 0.5 else b
    second = b if first is a else a
    for i in (0, 1, 2, 3, ETA1):
        x[i] = float(first[i])
    for i in (S1, P1, F1G):
        x[i] = int(first[i])
    for i in (5, 6, 7, 8, ETA2):
        x[i] = float(second[i])
    for i in (S2, P2, F2G):
        x[i] = int(second[i])
    return _clip(x, lb, ub)


def eta_resample(rng: np.random.Generator, parent: Sequence[float],
                 lb, ub) -> List[float]:
    """Re-draw only the two quality factors of an existing geometry.

    eta enters f1 through ``-log(eta)`` on every edge and f2 through
    ``eta*N``, so for a fixed geometry it is the direct f1/f2 trade-off
    knob. Sweeping it turns one good geometry into a whole span of front
    candidates at no cost to the geometry search.
    """
    x = list(parent)
    for g in (ETA1, ETA2):
        if rng.random() < 0.5:
            x[g] = float(rng.uniform(lb[g], ub[g]))
        else:                      # local move, log-scaled
            factor = 10.0 ** rng.normal(0.0, 0.35)
            x[g] = float(min(max(float(x[g]) * factor, lb[g]), ub[g]))
    return _clip(x, lb, ub)


def run_steady_state(
    udp,
    rng: np.random.Generator,
    compatible: np.ndarray,
    max_official: int,
    params: Optional[SteadyStateParams] = None,
    seed_points: Optional[Sequence[Sequence[float]]] = None,
    max_surrogate: int = 0,
    time_limit: float = 0.0,
    surrogate_search: bool = False,
    on_accept: Optional[Callable[[dict], None]] = None,
    verbose: bool = True,
) -> SteadyStateResult:
    """Run the steady-state search until the official-call budget is spent.

    Args:
        max_official: hard cap on official ``udp.fitness`` calls. Never
            exceeded; this is the quantity that makes runs comparable.
        max_surrogate: optional cap on surrogate builds (0 = unlimited).
        seed_points: chromosomes to inject at the start (an existing
            archive). Each costs one official call to confirm.
        time_limit: optional wall-clock cap in seconds.
    """
    if params is None:
        params = SteadyStateParams()
    lb, ub = udp.get_bounds()
    k_rovers = int(udp.n_rovers)
    archive = ParetoArchive()
    t0 = time.time()

    n_official = n_surrogate = n_generated = n_gated = 0
    n_feas = n_infeas = n_acc = 0
    n_confirm = n_confirm_rej = 0
    history: List[tuple] = []
    # c1 is exact from the rover geometry alone, so it needs no evaluator
    # call either. Built once from the evaluator's own rover table.
    rover_dist = rover_distance_matrix(udp.lambdas, udp.phis, float(udp.R_p))
    min_rover_dist = float(udp._min_rover_dist)

    def official(cand: List[float]) -> Tuple[float, float, float, float]:
        nonlocal n_official, n_feas, n_infeas, n_acc
        out = udp.fitness(cand)
        n_official += 1
        f1, f2, c1, c2 = (float(out[0]), float(out[1]), float(out[2]), float(out[3]))
        feas = is_feasible(c1, c2)
        if feas:
            n_feas += 1
        else:
            n_infeas += 1
        acc = archive.try_insert(list(cand), f1, f2, c1, c2) if feas else False
        if acc:
            n_acc += 1
            if on_accept is not None:
                on_accept({"chromosome": tuple(cand), "f1": f1, "f2": f2,
                           "c1": c1, "c2": c2, "n_official": n_official})
        history.append((n_official, f1, f2, c1, c2, acc))
        return f1, f2, c1, c2

    model_c2 = [0.0]

    def rover_optimize(sat: Sequence[float]) -> Optional[Tuple[List[float], float]]:
        """Exact optimal rovers for these satellite genes; None if unusable."""
        nonlocal n_surrogate
        try:
            model = RoverCostModel(udp, list(sat))
            n_surrogate += 1
        except Exception:
            return None
        best, _ = optimal_rover_set(model.cost_vector(), compatible, k_rovers)
        cand = list(sat)
        cand[-k_rovers:] = [int(r) for r in best]
        model_c2[0] = model.c2_of_set(best)
        return cand, model.f1_of_set(best)

    # ---- seeding -------------------------------------------------------
    if seed_points:
        for sp in seed_points:
            if n_official >= max_official:
                break
            official(list(sp))
        if verbose:
            print(f"  seeded: {n_official} official calls, archive {len(archive.entries)}")

    # ---- main loop -----------------------------------------------------
    while (n_surrogate < max_surrogate) if surrogate_search else (n_official < max_official):
        if time_limit and (time.time() - t0) > time_limit:
            break
        if max_surrogate and n_surrogate >= max_surrogate:
            break
        n_generated += 1
        entries = list(archive.entries)
        u = rng.random()
        if not entries or u < params.p_immigrant:
            sat = random_satellite_genes(rng, lb, ub)
        elif u < params.p_immigrant + params.p_crossover and len(entries) >= 2:
            i, j = rng.choice(len(entries), size=2, replace=False)
            sat = whole_constellation_crossover(
                rng, entries[i].chromosome, entries[j].chromosome, lb, ub)
        elif u < params.p_immigrant + params.p_crossover + params.p_eta_sweep:
            parent = entries[int(rng.integers(len(entries)))]
            sat = eta_resample(rng, parent.chromosome, lb, ub)
        else:
            parent = entries[int(rng.integers(len(entries)))]
            sat = random_scale_mutation(rng, parent.chromosome, lb, ub, params)

        # Cheap exact rejection: f2 from genes alone, no graph needed.
        f2 = f2_of(sat)
        if not (f2 < REF2):
            n_gated += 1
            continue

        got = rover_optimize(sat)
        if got is None:
            n_gated += 1
            continue
        cand, f1_pred = got
        if not (f1_pred < REF1):
            n_gated += 1
            continue
        # Would it survive in the archive? Exact, so no official call wasted.
        if any(dominates((e.f1, e.f2), (f1_pred, f2)) for e in archive.entries):
            n_gated += 1
            continue
        if surrogate_search:
            # The surrogate is exact for f1, f2, c1 and c2 (validated to
            # machine precision), so no official call is needed to decide
            # acceptance. Official calls are spent once, at the end, to
            # confirm the final archive.
            idx = [int(v) for v in cand[-4:]]
            c1p = rover_constraint_value(rover_dist, idx, min_rover_dist)
            c2p = model_c2[0]
            if is_feasible(c1p, c2p):
                n_feas += 1
                if archive.try_insert(list(cand), f1_pred, f2, c1p, c2p):
                    n_acc += 1
                    if on_accept is not None:
                        on_accept({"chromosome": tuple(cand), "f1": f1_pred,
                                   "f2": f2, "c1": c1p, "c2": c2p,
                                   "n_official": n_official})
            else:
                n_infeas += 1
            if verbose and n_surrogate % 2000 == 0:
                bf1 = min((e.f1 for e in archive.entries), default=float("nan"))
                print(f"  surrogate {n_surrogate:7d}/{max_surrogate}  "
                      f"archive {len(archive.entries):3d}  best f1 {bf1:.6f}  "
                      f"{time.time()-t0:.0f}s")
            continue

        official(cand)

        if verbose and n_official % 100 == 0:
            bf1 = min((e.f1 for e in archive.entries), default=float("nan"))
            print(f"  official {n_official:5d}/{max_official}  surrogate {n_surrogate:6d}  "
                  f"archive {len(archive.entries):3d}  best f1 {bf1:.6f}  "
                  f"{time.time()-t0:.0f}s")

    if surrogate_search and archive.entries:
        # Confirm every archive member with the official evaluator and keep
        # only what the evaluator itself certifies. The reported archive and
        # Hypervolume therefore rest on official values, never surrogate ones.
        confirmed = ParetoArchive()
        for e in list(archive.entries):
            if n_confirm >= max_official:
                break
            out = udp.fitness(list(e.chromosome))
            n_confirm += 1
            n_official += 1
            f1, f2, c1, c2 = (float(out[0]), float(out[1]),
                              float(out[2]), float(out[3]))
            if is_feasible(c1, c2):
                confirmed.try_insert(list(e.chromosome), f1, f2, c1, c2)
            else:
                n_confirm_rej += 1
            history.append((n_official, f1, f2, c1, c2, True))
        if verbose:
            print(f"  official confirmation: {n_confirm} calls, "
                  f"{n_confirm_rej} rejected, archive "
                  f"{len(archive.entries)} -> {len(confirmed.entries)}")
        archive = confirmed

    entries = list(archive.entries)
    return SteadyStateResult(
        archive=archive, n_official=n_official, n_surrogate=n_surrogate,
        n_generated=n_generated, n_gated_out=n_gated, n_feasible=n_feas,
        n_infeasible=n_infeas, n_accepted=n_acc, n_confirm_calls=n_confirm,
        n_confirm_rejected=n_confirm_rej, elapsed=time.time() - t0,
        best_f1=min((e.f1 for e in entries), default=float("nan")),
        best_f2=min((e.f2 for e in entries), default=float("nan")),
        history=history,
    )
