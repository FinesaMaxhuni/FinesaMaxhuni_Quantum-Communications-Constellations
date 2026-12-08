"""Hybrid NSGA-II: rover-aware repair and optional local search.

This module does **not** modify ``optimizer/nsga2.py``. That file remains
the unchanged experimental control; this one carries its own generational
loop so the two can be run side by side.

The duplication of the loop is deliberate and *verified* rather than
assumed: with ``rover_aware=False`` and ``local_search=False`` this
implementation consumes the random stream in exactly the same order as
``optimizer.nsga2.run_nsga2`` and therefore produces bit-identical
evaluation records for the same seed. ``tests/test_hybrid_nsga2.py``
asserts that equivalence, so the two loops cannot silently drift apart.

Every algorithmic component is reused unchanged - sorting, crowding,
constraint domination, the genetic operators, both selection steps, the
Pareto archive, the rover geometry and the local search. Only the
orchestration is new.

Two independent switches
------------------------
``rover_aware``  Repair the four rover genes of every chromosome - initial
                 population and offspring alike - **before** it is
                 evaluated. ``c1`` depends only on those genes and is
                 predictable from a precomputed compatibility matrix at
                 ~19 us against ~1.3 s for an evaluator call, so a ``c1``
                 violation is a guaranteed wasted evaluation. Measured on
                 the recorded runs, this constraint causes ~95-96% of all
                 infeasibility. Repair does **not** guarantee feasibility:
                 ``c2`` is still decided by the evaluator.

``local_search`` Spend a small, explicitly reserved slice of the budget on
                 multi-objective local search around an archive member.
                 **Off by default.** The Module C pilot found local search
                 gaining less Hypervolume per evaluation than plain random
                 sampling (+0.030 combined vs +0.043 random, 3 seeds), so
                 it is included as an ablation arm to be measured, not as a
                 recommended component. See ``docs/HYBRID_IMPLEMENTATION.md``.

Like ``optimizer/nsga2.py``, nothing here imports the official evaluator.
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, List, NamedTuple, Optional, Sequence, Set, Tuple

import numpy as np

from optimizer.archive import ParetoArchive, is_feasible
from optimizer.initialization import random_chromosome
from optimizer.local_search import LocalSearchParams, local_search
from optimizer.nsga2 import _validate_fitness_result, _all_finite, _validate_budget
from optimizer.nsga2_operators import crossover, mutate
from optimizer.rover_geometry import is_compatible_set
from optimizer.rover_operators import repair_rover_indices
from optimizer.stratified_init import (
    default_bands,
    pick_gap_band,
    sample_in_band,
    stratified_population,
)
from optimizer.selection import (
    assign_ranks_and_crowding,
    binary_tournament_selection,
    environmental_selection,
)

_NUMERIC_TYPES = (int, float, np.integer, np.floating)


@dataclass(frozen=True)
class HybridParams:
    """Configuration for one hybrid run.

    The NSGA-II core parameters mirror ``optimizer.nsga2.NSGA2Params``
    exactly, so an ablation can hold them fixed while toggling only the
    hybrid switches.

    Args:
        population_size, n_generations, p_crossover, eta_c, eta_m,
        p_mutation_cont, p_mutation_int, p_swap: the NSGA-II core, as in
            ``NSGA2Params``.
        rover_aware: repair rover genes before every evaluation.
        local_search: enable the optional local-search component.
        local_search_budget_fraction: share of the total evaluation budget
            reserved for local search. Kept small deliberately.
        local_search_interval: run local search after every N generations.
        local_search_mode: ``"continuous"``, ``"rover"`` or ``"combined"``.
            ``"combined"`` was the best of the three in the Module C pilot.
        local_search_step_fraction: continuous perturbation size.
    """

    population_size: int = 30
    n_generations: int = 4
    p_crossover: float = 0.9
    eta_c: float = 15.0
    eta_m: float = 20.0
    p_mutation_cont: float = 0.1
    p_mutation_int: float = 0.1
    p_swap: float = 0.5

    rover_aware: bool = True
    local_search: bool = False
    stratified_init: bool = False
    gap_targeting: bool = False
    gap_injection_rate: float = 0.20
    local_search_budget_fraction: float = 0.10
    local_search_interval: int = 1
    local_search_mode: str = "combined"
    local_search_step_fraction: float = 0.05

    def __post_init__(self) -> None:
        for name in ("population_size", "n_generations", "local_search_interval"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise TypeError(
                    f"{name} must be a genuine integer (bool is not accepted); "
                    f"got {type(value).__name__}"
                )
        if self.population_size < 2:
            raise ValueError(
                f"population_size must be at least 2; got {self.population_size}"
            )
        if self.n_generations < 0:
            raise ValueError(f"n_generations must be non-negative; got {self.n_generations}")
        if self.local_search_interval < 1:
            raise ValueError(
                f"local_search_interval must be at least 1; got {self.local_search_interval}"
            )
        for name in ("p_crossover", "p_mutation_cont", "p_mutation_int", "p_swap",
                     "local_search_budget_fraction", "local_search_step_fraction"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, _NUMERIC_TYPES):
                raise TypeError(
                    f"{name} must be a real number (bool is not accepted); got "
                    f"{type(value).__name__}"
                )
            value = float(value)
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value!r}")
            if not (0.0 <= value <= 1.0):
                raise ValueError(f"{name} must be within [0, 1], got {value!r}")
        if self.local_search and not (0.0 < float(self.local_search_budget_fraction) <= 1.0):
            raise ValueError(
                "local_search_budget_fraction must be within (0, 1] when local "
                f"search is enabled; got {self.local_search_budget_fraction!r}"
            )
        if float(self.local_search_step_fraction) <= 0.0:
            raise ValueError(
                "local_search_step_fraction must be positive; got "
                f"{self.local_search_step_fraction!r}"
            )
        for name in ("rover_aware", "local_search", "stratified_init", "gap_targeting"):
            if not isinstance(getattr(self, name), bool):
                raise TypeError(f"{name} must be a bool")
        v = self.gap_injection_rate
        if isinstance(v, bool) or not isinstance(v, _NUMERIC_TYPES):
            raise TypeError("gap_injection_rate must be a real number")
        if not (0.0 <= float(v) <= 1.0) or not math.isfinite(float(v)):
            raise ValueError(
                f"gap_injection_rate must be within [0, 1]; got {v!r}"
            )
        if self.local_search_mode not in ("continuous", "rover", "combined"):
            raise ValueError(
                f"local_search_mode must be continuous/rover/combined; "
                f"got {self.local_search_mode!r}"
            )

    @property
    def budget_for_full_run(self) -> int:
        """Evaluations the GA alone would consume."""
        return self.population_size * (self.n_generations + 1)


class HybridRecord(NamedTuple):
    """One evaluator call, in call order.

    ``source`` is ``"ga"`` or ``"ls"``, so a history CSV can separate the
    two components' contributions.
    """

    eval_index: int
    generation: int
    source: str
    chromosome: tuple
    f1: float
    f2: float
    c1: float
    c2: float
    feasible: bool
    inserted: bool
    invalid: bool


class HybridResult(NamedTuple):
    """Outcome of one hybrid run. Counts are tracked separately so each
    component's contribution is attributable."""

    archive: ParetoArchive
    population: Tuple[tuple, ...]
    population_fitness: Tuple[Tuple[float, float, float, float], ...]
    n_evaluations: int
    n_ga_evaluations: int
    n_ls_evaluations: int
    n_feasible: int
    n_infeasible: int
    n_invalid: int
    n_generations_completed: int
    n_rover_repairs: int
    n_ls_calls: int
    n_ls_accepted: int
    n_gap_injected: int
    records: Tuple[HybridRecord, ...]


def run_hybrid_nsga2(
    rng: np.random.Generator,
    evaluate: Callable[[Sequence[float]], Any],
    lb: Sequence[float],
    ub: Sequence[float],
    n_int: int,
    rover_threshold: float,
    sat_threshold: float,
    max_evaluations: int,
    params: Optional[HybridParams] = None,
    compatible: Optional[np.ndarray] = None,
    on_record: Optional[Callable[[HybridRecord], None]] = None,
) -> HybridResult:
    """Run one hybrid NSGA-II optimization.

    With ``rover_aware=False`` and ``local_search=False`` this is exactly
    ``optimizer.nsga2.run_nsga2`` - same algorithm, same random stream,
    bit-identical records (asserted by the test suite).

    Args:
        rng: the sole source of randomness.
        evaluate: maps a chromosome to ``[f1, f2, c1, c2]``. Every call is
            counted against ``max_evaluations``.
        lb, ub, n_int: the official bounds and integer-tail size.
        rover_threshold, sat_threshold: the evaluator's own
            ``_min_rover_dist`` / ``_min_sat_dist``, used for
            constraint-violation normalization.
        max_evaluations: hard cap on evaluator calls, shared by the GA and
            local search. Never exceeded.
        params: configuration; defaults to rover-aware, local search off.
        compatible: rover compatibility matrix. Required when
            ``rover_aware`` or ``local_search`` is enabled.
        on_record: optional callback for streaming history to disk.

    Returns:
        A :class:`HybridResult`.
    """
    if not isinstance(rng, np.random.Generator):
        raise TypeError(
            "rng must be a numpy.random.Generator instance; got "
            f"{type(rng).__name__}"
        )
    if not callable(evaluate):
        raise TypeError(f"evaluate must be callable; got {type(evaluate).__name__}")
    if on_record is not None and not callable(on_record):
        raise TypeError("on_record must be callable or None")
    max_evaluations = _validate_budget(max_evaluations, "max_evaluations")
    if params is None:
        params = HybridParams()
    if not isinstance(params, HybridParams):
        raise TypeError(f"params must be a HybridParams; got {type(params).__name__}")

    needs_compat = (params.rover_aware or params.local_search
                    or params.stratified_init or params.gap_targeting)
    if needs_compat:
        if compatible is None:
            raise ValueError(
                "a rover compatibility matrix is required when any of "
                "rover_aware, local_search, stratified_init or gap_targeting "
                "is enabled"
            )
        if not isinstance(compatible, np.ndarray) or compatible.ndim != 2:
            raise TypeError("compatible must be a 2-D numpy array")
        if compatible.dtype != bool:
            raise TypeError("compatible must be a boolean array")

    n_vars = len(list(lb))
    rover_start = n_vars - 4

    archive = ParetoArchive()
    records: List[HybridRecord] = []
    seen: Set[tuple] = set()

    state = dict(
        n_evaluations=0, n_ga_evaluations=0, n_ls_evaluations=0,
        n_feasible=0, n_infeasible=0, n_invalid=0,
        n_rover_repairs=0, n_ls_calls=0, n_ls_accepted=0, n_gap_injected=0,
    )

    # ---- evaluation budget split --------------------------------------
    ls_budget_total = (
        int(max_evaluations * float(params.local_search_budget_fraction))
        if params.local_search else 0
    )
    ga_budget = max_evaluations - ls_budget_total
    if ga_budget < 1:
        raise ValueError(
            "the local-search budget fraction leaves no evaluations for the GA"
        )
    ls_budget_left = ls_budget_total

    def repair_rovers(chromosome: List[Any]) -> List[Any]:
        """Repair the rover tail before any evaluation is spent."""
        if not params.rover_aware or compatible is None:
            return chromosome
        genes = [int(v) for v in chromosome[rover_start:]]
        if is_compatible_set(compatible, genes):
            return chromosome
        fixed = repair_rover_indices(rng, genes, compatible)
        if fixed is None:
            return chromosome
        state["n_rover_repairs"] += 1
        out = list(chromosome)
        out[rover_start:] = [int(v) for v in fixed]
        return out

    def evaluate_one(chromosome: tuple, generation: int, source: str):
        raw_result = evaluate(list(chromosome))
        f1, f2, c1, c2 = _validate_fitness_result(raw_result)
        eval_index = state["n_evaluations"]
        state["n_evaluations"] = eval_index + 1
        state["n_ga_evaluations" if source == "ga" else "n_ls_evaluations"] += 1
        seen.add(tuple(chromosome))

        if not _all_finite(f1, f2, c1, c2):
            state["n_invalid"] += 1
            record = HybridRecord(eval_index, generation, source, chromosome,
                                  f1, f2, c1, c2, False, False, True)
            records.append(record)
            if on_record is not None:
                on_record(record)
            return None

        feasible = is_feasible(c1, c2)
        state["n_feasible" if feasible else "n_infeasible"] += 1
        inserted = archive.try_insert(chromosome, f1, f2, c1, c2)
        record = HybridRecord(eval_index, generation, source, chromosome,
                              f1, f2, c1, c2, feasible, inserted, False)
        records.append(record)
        if on_record is not None:
            on_record(record)
        return (f1, f2, c1, c2)

    # ---- initial population -------------------------------------------
    n_initial = min(params.population_size, ga_budget)
    pop_chromosomes: List[tuple] = []
    pop_fitness: List[Tuple[float, float, float, float]] = []

    if params.stratified_init:
        # Spread the initial population deliberately across f2 bands. f2 is
        # computable from the genes alone, so this costs no evaluations and
        # corrects the measured 28.8x under-sampling of the HV-critical
        # high-f2 region (docs/HV_GAP_ANALYSIS.md).
        seeded = stratified_population(
            rng, lb, ub, n_int, n_initial,
            bands=default_bands(), compatible=compatible,
        )
    else:
        seeded = None

    for i in range(n_initial):
        chromosome = seeded[i] if seeded is not None else random_chromosome(rng, lb, ub, n_int)
        chromosome = tuple(repair_rovers(chromosome))
        fitness = evaluate_one(chromosome, 0, "ga")
        if fitness is not None:
            pop_chromosomes.append(chromosome)
            pop_fitness.append(fitness)

    if not pop_fitness:
        raise RuntimeError(
            "the initial population produced no usable individual (every "
            f"one of the {n_initial} initial evaluations returned a "
            "non-finite objective or constraint), so there is nothing to evolve"
        )

    # ---- generational loop ---------------------------------------------
    n_generations_completed = 0

    for generation in range(1, params.n_generations + 1):
        remaining = ga_budget - state["n_ga_evaluations"]
        if remaining <= 0:
            break
        n_offspring = min(params.population_size, remaining)

        ranks, distances = assign_ranks_and_crowding(
            pop_fitness, rover_threshold, sat_threshold
        )
        n_parent_slots = 2 * ((n_offspring + 1) // 2)
        mating_pool = binary_tournament_selection(rng, ranks, distances, n_parent_slots)

        children: List[tuple] = []
        for slot in range(0, n_parent_slots, 2):
            parent_a = pop_chromosomes[mating_pool[slot]]
            parent_b = pop_chromosomes[mating_pool[slot + 1]]
            child_a, child_b = crossover(
                rng, parent_a, parent_b, lb, ub, n_int,
                p_crossover=params.p_crossover, eta_c=params.eta_c,
                p_swap=params.p_swap,
            )
            children.append(tuple(mutate(
                rng, child_a, lb, ub, n_int,
                p_mutation_cont=params.p_mutation_cont,
                p_mutation_int=params.p_mutation_int, eta_m=params.eta_m,
            )))
            if len(children) < n_offspring:
                children.append(tuple(mutate(
                    rng, child_b, lb, ub, n_int,
                    p_mutation_cont=params.p_mutation_cont,
                    p_mutation_int=params.p_mutation_int, eta_m=params.eta_m,
                )))

        # Replace a fraction of the offspring with fresh draws aimed at the
        # f2 band the archive covers least - the widest unclaimed slab, and
        # therefore the largest available area contribution.
        if params.gap_targeting and compatible is not None:
            n_inject = int(len(children) * float(params.gap_injection_rate))
            points = archive.objective_points()
            for j in range(min(n_inject, len(children))):
                band = pick_gap_band(rng, points, default_bands())
                candidate = sample_in_band(rng, lb, ub, n_int, band, compatible)
                if candidate is not None:
                    children[j] = tuple(candidate)
                    state["n_gap_injected"] += 1

        child_chromosomes: List[tuple] = []
        child_fitness: List[Tuple[float, float, float, float]] = []
        for child in children:
            child = tuple(repair_rovers(list(child)))
            fitness = evaluate_one(child, generation, "ga")
            if fitness is not None:
                child_chromosomes.append(child)
                child_fitness.append(fitness)

        combined_chromosomes = pop_chromosomes + child_chromosomes
        combined_fitness = pop_fitness + child_fitness
        n_survivors = min(params.population_size, len(combined_fitness))
        survivors = environmental_selection(
            combined_fitness, n_survivors, rover_threshold, sat_threshold
        )
        pop_chromosomes = [combined_chromosomes[i] for i in survivors]
        pop_fitness = [combined_fitness[i] for i in survivors]
        n_generations_completed += 1

        # ---- optional local search, from its own reserved slice --------
        if (
            params.local_search
            and ls_budget_left > 0
            and generation % params.local_search_interval == 0
        ):
            remaining_gens = params.n_generations - generation + 1
            slice_size = max(1, ls_budget_left // max(1, remaining_gens))
            slice_size = min(slice_size, ls_budget_left,
                             max_evaluations - state["n_evaluations"])
            if slice_size > 0:
                entries = archive.entries
                if entries:
                    anchor = list(entries[int(rng.integers(0, len(entries)))].chromosome)
                else:
                    anchor = list(pop_chromosomes[int(rng.integers(0, len(pop_chromosomes)))])
                ls_result = local_search(
                    rng, evaluate, anchor, lb, ub, n_int, archive, slice_size,
                    compatible=compatible,
                    params=LocalSearchParams(
                        mode=params.local_search_mode,
                        step_fraction=params.local_search_step_fraction,
                    ),
                    seen=seen,
                )
                # Mirror the local-search records into this run's history so
                # the budget and the history stay in one place.
                for r in ls_result.records:
                    eval_index = state["n_evaluations"]
                    state["n_evaluations"] = eval_index + 1
                    state["n_ls_evaluations"] += 1
                    if r.invalid:
                        state["n_invalid"] += 1
                    elif r.feasible:
                        state["n_feasible"] += 1
                    else:
                        state["n_infeasible"] += 1
                    record = HybridRecord(eval_index, generation, "ls", r.chromosome,
                                          r.f1, r.f2, r.c1, r.c2, r.feasible,
                                          r.accepted, r.invalid)
                    records.append(record)
                    if on_record is not None:
                        on_record(record)
                state["n_ls_calls"] += 1
                state["n_ls_accepted"] += ls_result.n_accepted
                ls_budget_left -= ls_result.n_evaluations

    if state["n_evaluations"] > max_evaluations:
        raise RuntimeError(
            "internal error: the evaluation budget was exceeded "
            f"({state['n_evaluations']} > {max_evaluations})"
        )

    return HybridResult(
        archive=archive,
        population=tuple(pop_chromosomes),
        population_fitness=tuple(pop_fitness),
        n_generations_completed=n_generations_completed,
        records=tuple(records),
        **state,
    )
