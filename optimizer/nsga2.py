"""The NSGA-II generational loop (``docs/NSGA2_DESIGN.md`` Section 2).

This module orchestrates the algorithm but deliberately knows **nothing**
about the official evaluator: it never imports
``evaluator.constellations_udp``, and instead receives an ``evaluate``
callable from its caller. That keeps the entire evolutionary loop
unit-testable with a cheap synthetic fitness function, with no SGP4
propagation or rover-dataset load, while the real run is assembled in
``experiments/nsga2_baseline.py``.

Nothing here reimplements chromosome sampling, dominance,
constraint-domination, non-dominated sorting, crowding distance, the
genetic operators, selection, or the Pareto archive. All of those are
reused unchanged from:

- ``optimizer.initialization``   - ``random_chromosome``
- ``optimizer.archive``          - ``ParetoArchive``, ``is_feasible``
- ``optimizer.nsga2_operators``  - ``crossover``, ``mutate``
- ``optimizer.selection``        - rank/crowding assignment and both
                                   selection steps

Evaluation-budget policy (``max_evaluations`` is a hard cap that is never
exceeded):

- The initial population costs ``min(population_size, max_evaluations)``
  evaluations.
- Each subsequent generation produces
  ``min(population_size, remaining_budget)`` offspring, so a final
  generation can legitimately be **partial** rather than overshooting.
- The loop stops as soon as the budget is exhausted, even mid-way through
  the configured number of generations.

Error-handling policy (mirrors ``experiments/baseline.py`` exactly, so the
two algorithms treat the evaluator identically):

- A structurally malformed ``evaluate`` result (not a 1-D sequence of
  exactly 4 real numbers) raises ``ValueError``/``TypeError`` and aborts
  the run.
- Any other exception raised inside ``evaluate`` propagates unchanged.
- A structurally valid result containing ``NaN``/infinity is counted as
  ``n_invalid``, excluded from the population and the archive, and the run
  continues. (Zero such results occurred in the 1,600 real Random Search
  evaluations on record, so this is a defensive path.)
"""
from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any, Callable, List, NamedTuple, Optional, Sequence, Tuple

import numpy as np

from optimizer.archive import ParetoArchive, is_feasible
from optimizer.initialization import random_chromosome
from optimizer.nsga2_operators import crossover, mutate
from optimizer.selection import (
    assign_ranks_and_crowding,
    binary_tournament_selection,
    environmental_selection,
)

_NUMERIC_TYPES = (int, float, np.integer, np.floating)


# ---------------------------------------------------------------------------
# Configuration and result records.
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class NSGA2Params:
    """Algorithm parameters. Defaults are the approved initial
    configuration from ``docs/NSGA2_DESIGN.md`` Section 9.

    ``population_size=30`` with ``n_generations=4`` gives exactly
    ``30 * (4 + 1) = 150`` evaluations - the mandated budget for the
    Random Search comparison tier (``docs/BENCHMARKING_PROTOCOL.md``
    Section 3).

    All mutation/crossover probabilities are **per gene** except
    ``p_crossover``, which is per parent pair and gates the continuous SBX
    block only (the integer block is always uniform-crossed, per design
    Section 3.2).
    """

    population_size: int = 30
    n_generations: int = 4
    p_crossover: float = 0.9
    eta_c: float = 15.0
    eta_m: float = 20.0
    p_mutation_cont: float = 0.1
    p_mutation_int: float = 0.1
    p_swap: float = 0.5

    def __post_init__(self) -> None:
        for name in ("population_size", "n_generations"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise TypeError(
                    f"{name} must be a genuine integer (bool is not "
                    f"accepted); got {type(value).__name__}"
                )
        if self.population_size < 2:
            raise ValueError(
                f"population_size must be at least 2 (a tournament needs two "
                f"candidates and crossover needs two parents); got "
                f"{self.population_size}"
            )
        if self.n_generations < 0:
            raise ValueError(
                f"n_generations must be non-negative; got {self.n_generations}"
            )
        for name in ("p_crossover", "p_mutation_cont", "p_mutation_int", "p_swap"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, _NUMERIC_TYPES):
                raise TypeError(
                    f"{name} must be a real number (bool is not accepted); "
                    f"got {type(value).__name__}"
                )
            value = float(value)
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value!r}")
            if not (0.0 <= value <= 1.0):
                raise ValueError(f"{name} must be within [0, 1], got {value!r}")
        for name in ("eta_c", "eta_m"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, _NUMERIC_TYPES):
                raise TypeError(
                    f"{name} must be a real number (bool is not accepted); "
                    f"got {type(value).__name__}"
                )
            value = float(value)
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value!r}")
            if value <= 0.0:
                raise ValueError(f"{name} must be positive, got {value!r}")

    @property
    def budget_for_full_run(self) -> int:
        """Evaluations consumed by the initial population plus every
        configured generation: ``population_size * (n_generations + 1)``."""
        return self.population_size * (self.n_generations + 1)


class EvaluationRecord(NamedTuple):
    """One evaluator call, in call order.

    ``generation`` is 0 for the initial population and ``g >= 1`` for the
    offspring produced by generation ``g``. Replaying these records through
    a fresh ``ParetoArchive`` reproduces the convergence history, which is
    the method ``docs/BENCHMARKING_PROTOCOL.md`` Section 10 already
    prescribes for Random Search.
    """

    eval_index: int
    generation: int
    chromosome: tuple
    f1: float
    f2: float
    c1: float
    c2: float
    feasible: bool
    inserted: bool
    invalid: bool


class NSGA2Result(NamedTuple):
    """Outcome of one NSGA-II run.

    ``population`` / ``population_fitness`` are the final survivors, in
    environmental-selection order (best front first). ``archive`` is the
    global feasible non-dominated archive, which accumulated **every**
    feasible individual ever evaluated - including ones later discarded
    from the population.
    """

    archive: ParetoArchive
    population: Tuple[tuple, ...]
    population_fitness: Tuple[Tuple[float, float, float, float], ...]
    n_evaluations: int
    n_feasible: int
    n_infeasible: int
    n_invalid: int
    n_generations_completed: int
    records: Tuple[EvaluationRecord, ...]


# ---------------------------------------------------------------------------
# Private helpers.
# ---------------------------------------------------------------------------


def _validate_fitness_result(raw_result: Any) -> Tuple[float, float, float, float]:
    """Require ``evaluate`` to return exactly 4 real numbers.

    Mirrors ``experiments/baseline.py::_validate_fitness_result``'s policy:
    a structural violation aborts the run rather than being silently
    tolerated. Multidimensional numpy arrays are rejected explicitly.
    """
    if isinstance(raw_result, np.ndarray):
        if raw_result.ndim != 1:
            raise ValueError(
                "evaluate() must return a 1-D sequence of 4 values; got an "
                f"array with shape {raw_result.shape}"
            )
        values = list(raw_result)
    elif isinstance(raw_result, (list, tuple)):
        values = list(raw_result)
    else:
        raise TypeError(
            "evaluate() must return a list, tuple or 1-D numpy array of 4 "
            f"values; got {type(raw_result).__name__}"
        )

    if len(values) != 4:
        raise ValueError(
            f"evaluate() must return exactly 4 values (f1, f2, c1, c2); got "
            f"{len(values)}"
        )

    out: List[float] = []
    for i, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, _NUMERIC_TYPES):
            raise TypeError(
                f"evaluate() result element {i} must be a real number (bool "
                f"is not accepted); got {type(value).__name__}"
            )
        out.append(float(value))

    return out[0], out[1], out[2], out[3]


def _all_finite(*values: float) -> bool:
    return all(math.isfinite(value) for value in values)


def _validate_budget(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(
            f"{name} must be a genuine integer (bool is not accepted); got "
            f"{type(value).__name__}"
        )
    value = int(value)
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


# ---------------------------------------------------------------------------
# The generational loop.
# ---------------------------------------------------------------------------


def run_nsga2(
    rng: np.random.Generator,
    evaluate: Callable[[Sequence[float]], Any],
    lb: Sequence[float],
    ub: Sequence[float],
    n_int: int,
    rover_threshold: float,
    sat_threshold: float,
    max_evaluations: int,
    params: Optional[NSGA2Params] = None,
    on_record: Optional[Callable[[EvaluationRecord], None]] = None,
) -> NSGA2Result:
    """Run one NSGA-II optimization.

    Args:
        rng: A ``numpy.random.Generator`` - the single source of randomness,
            so a run is fully reproducible from its seed.
        evaluate: Callable mapping a chromosome to ``[f1, f2, c1, c2]``.
            Typically ``udp.fitness``. Called exactly once per individual;
            every call is counted.
        lb: Lower bounds, one per decision variable.
        ub: Upper bounds, one per decision variable.
        n_int: Number of trailing integer variables (``udp.get_nix()``).
        rover_threshold: ``udp._min_rover_dist``, for constraint-violation
            normalization (design Section 4.1).
        sat_threshold: ``udp._min_sat_dist``.
        max_evaluations: Hard cap on evaluator calls. Never exceeded.
        params: Algorithm parameters; defaults to :class:`NSGA2Params`'s
            approved initial configuration.
        on_record: Optional callback invoked with each
            :class:`EvaluationRecord` as it is produced, for streaming a
            history CSV to disk without buffering the whole run.

    Returns:
        An :class:`NSGA2Result`.

    Raises:
        TypeError, ValueError: for malformed arguments, or propagated from
            the reused modules (bounds validation, operators, selection).
        RuntimeError: if the initial population yields no usable
            individual at all (every initial evaluation was non-finite), so
            there is nothing to evolve.
    """
    if not isinstance(rng, np.random.Generator):
        raise TypeError(
            "rng must be a numpy.random.Generator instance "
            f"(e.g. np.random.default_rng(seed)); got {type(rng).__name__}"
        )
    if not callable(evaluate):
        raise TypeError(f"evaluate must be callable; got {type(evaluate).__name__}")
    if on_record is not None and not callable(on_record):
        raise TypeError(
            f"on_record must be callable or None; got {type(on_record).__name__}"
        )
    max_evaluations = _validate_budget(max_evaluations, "max_evaluations")
    if params is None:
        params = NSGA2Params()
    if not isinstance(params, NSGA2Params):
        raise TypeError(
            f"params must be an NSGA2Params instance; got {type(params).__name__}"
        )

    archive = ParetoArchive()
    records: List[EvaluationRecord] = []

    state = {
        "n_evaluations": 0,
        "n_feasible": 0,
        "n_infeasible": 0,
        "n_invalid": 0,
    }

    def evaluate_one(chromosome: tuple, generation: int):
        """Evaluate one chromosome, update counters/archive, record it.

        Returns the ``(f1, f2, c1, c2)`` tuple, or None if the result was
        non-finite (and therefore unusable for sorting/selection).
        """
        raw_result = evaluate(list(chromosome))  # unexpected exceptions propagate
        f1, f2, c1, c2 = _validate_fitness_result(raw_result)

        eval_index = state["n_evaluations"]
        state["n_evaluations"] = eval_index + 1

        if not _all_finite(f1, f2, c1, c2):
            state["n_invalid"] += 1
            record = EvaluationRecord(
                eval_index, generation, chromosome, f1, f2, c1, c2,
                False, False, True,
            )
            records.append(record)
            if on_record is not None:
                on_record(record)
            return None

        feasible = is_feasible(c1, c2)
        if feasible:
            state["n_feasible"] += 1
        else:
            state["n_infeasible"] += 1

        # Every feasible individual is offered to the global archive, which
        # rejects infeasible/duplicate/dominated candidates itself.
        inserted = archive.try_insert(chromosome, f1, f2, c1, c2)

        record = EvaluationRecord(
            eval_index, generation, chromosome, f1, f2, c1, c2,
            feasible, inserted, False,
        )
        records.append(record)
        if on_record is not None:
            on_record(record)
        return (f1, f2, c1, c2)

    # ---- Initial population -------------------------------------------
    n_initial = min(params.population_size, max_evaluations)
    pop_chromosomes: List[tuple] = []
    pop_fitness: List[Tuple[float, float, float, float]] = []

    for _ in range(n_initial):
        # Chromosomes are stored as tuples so that no later operator or
        # caller can mutate a population member in place.
        chromosome = tuple(random_chromosome(rng, lb, ub, n_int))
        fitness = evaluate_one(chromosome, 0)
        if fitness is not None:
            pop_chromosomes.append(chromosome)
            pop_fitness.append(fitness)

    if not pop_fitness:
        raise RuntimeError(
            "the initial population produced no usable individual (every "
            f"one of the {n_initial} initial evaluations returned a "
            "non-finite objective or constraint), so there is nothing to "
            "evolve"
        )

    # ---- Generational loop --------------------------------------------
    n_generations_completed = 0

    for generation in range(1, params.n_generations + 1):
        remaining = max_evaluations - state["n_evaluations"]
        if remaining <= 0:
            break

        # A final generation may legitimately be partial rather than
        # overshooting the budget.
        n_offspring = min(params.population_size, remaining)

        ranks, distances = assign_ranks_and_crowding(
            pop_fitness, rover_threshold, sat_threshold
        )

        # Each parent pair yields two children, so an odd offspring count
        # needs one extra parent slot; its second child is simply not
        # produced.
        n_parent_slots = 2 * ((n_offspring + 1) // 2)
        mating_pool = binary_tournament_selection(
            rng, ranks, distances, n_parent_slots
        )

        children: List[tuple] = []
        for slot in range(0, n_parent_slots, 2):
            parent_a = pop_chromosomes[mating_pool[slot]]
            parent_b = pop_chromosomes[mating_pool[slot + 1]]

            child_a, child_b = crossover(
                rng, parent_a, parent_b, lb, ub, n_int,
                p_crossover=params.p_crossover,
                eta_c=params.eta_c,
                p_swap=params.p_swap,
            )

            children.append(tuple(mutate(
                rng, child_a, lb, ub, n_int,
                p_mutation_cont=params.p_mutation_cont,
                p_mutation_int=params.p_mutation_int,
                eta_m=params.eta_m,
            )))
            if len(children) < n_offspring:
                children.append(tuple(mutate(
                    rng, child_b, lb, ub, n_int,
                    p_mutation_cont=params.p_mutation_cont,
                    p_mutation_int=params.p_mutation_int,
                    eta_m=params.eta_m,
                )))

        child_chromosomes: List[tuple] = []
        child_fitness: List[Tuple[float, float, float, float]] = []
        for child in children:
            fitness = evaluate_one(child, generation)
            if fitness is not None:
                child_chromosomes.append(child)
                child_fitness.append(fitness)

        # ---- Elitist environmental selection over P_t + Q_t ------------
        combined_chromosomes = pop_chromosomes + child_chromosomes
        combined_fitness = pop_fitness + child_fitness

        n_survivors = min(params.population_size, len(combined_fitness))
        survivors = environmental_selection(
            combined_fitness, n_survivors, rover_threshold, sat_threshold
        )

        pop_chromosomes = [combined_chromosomes[i] for i in survivors]
        pop_fitness = [combined_fitness[i] for i in survivors]

        n_generations_completed += 1

    if state["n_evaluations"] > max_evaluations:
        raise RuntimeError(
            "internal error: the evaluation budget was exceeded "
            f"({state['n_evaluations']} > {max_evaluations})"
        )

    return NSGA2Result(
        archive=archive,
        population=tuple(pop_chromosomes),
        population_fitness=tuple(pop_fitness),
        n_evaluations=state["n_evaluations"],
        n_feasible=state["n_feasible"],
        n_infeasible=state["n_infeasible"],
        n_invalid=state["n_invalid"],
        n_generations_completed=n_generations_completed,
        records=tuple(records),
    )
