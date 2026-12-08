"""Multi-objective local search for the ESA SpOC2 constellations problem.

This is an independent component: it is **not** wired into NSGA-II here.
Like ``optimizer/nsga2.py`` it never imports the official evaluator and
instead receives an ``evaluate`` callable, so the whole search is testable
with a cheap synthetic fitness function.

Acceptance is multi-objective by construction
---------------------------------------------
A neighbour is "accepted" exactly when ``ParetoArchive.try_insert``
returns True - i.e. it is feasible, non-dominated against everything found
so far, and not an objective-space duplicate. There is no single-objective
greedy rule anywhere in this module: a neighbour that improves ``f1`` while
being dominated overall is rejected, and a neighbour that improves neither
objective individually but adds a new non-dominated trade-off is accepted.
Improvement is therefore judged against the existing archive, never
against one objective.

Free constraint screening
-------------------------
``c1`` (rover separation) is a function of the four rover genes alone and
is predictable from a precomputed compatibility matrix at ~19 us, against
~1.3 s for an evaluator call. Every neighbour is therefore screened - and
repaired where possible - **before** any evaluation is spent.

``c1`` feasibility does **not** imply overall feasibility: ``c2``
(satellite separation, which depends on the orbital genes and all epochs)
is only knowable from the evaluator. Screening removes a known-wasted
class of candidates; the official evaluator still decides feasibility and
both objectives for every neighbour that survives screening.

Neighbourhood modes
-------------------
``"continuous"``  perturb continuous genes only (rover genes untouched)
``"rover"``       replace rover genes only (orbital genes untouched)
``"combined"``    each neighbour is randomly one of the two

Integer *count* genes (``S1,P1,F1,S2,P2,F2``, indices 10-15) are
deliberately **not** part of any neighbourhood here. They are a different
move class - large discrete jumps that change the satellite count and so
both objectives at once - and the three modes above are the ones under
comparison. This is a scoped exclusion, not an oversight; see
``docs/LOCAL_SEARCH_DESIGN.md``.
"""
from __future__ import annotations

import math
import time
from dataclasses import dataclass
from typing import Any, Callable, List, NamedTuple, Optional, Sequence, Set, Tuple

import numpy as np

from optimizer.archive import ParetoArchive, is_feasible
from optimizer.rover_geometry import is_compatible_set
from optimizer.rover_operators import repair_rover_indices

_NUMERIC_TYPES = (int, float, np.integer, np.floating)

MODES = ("continuous", "rover", "combined")


@dataclass(frozen=True)
class LocalSearchParams:
    """Neighbourhood configuration.

    Args:
        mode: one of ``"continuous"``, ``"rover"``, ``"combined"``.
        step_fraction: continuous perturbation size, as a fraction of each
            gene's own ``ub - lb`` range. Each selected gene moves by a
            uniform draw in ``[-s, +s]`` with ``s = step_fraction * range``,
            then is clipped to its bounds.
        n_continuous_genes: how many continuous genes a continuous move
            perturbs (chosen without replacement).
        n_rover_genes: how many rover genes a rover move replaces.
        p_rover_move: in ``"combined"`` mode, the probability that a given
            neighbour is a rover move rather than a continuous one.
        move_on_accept: if True, an accepted neighbour becomes the new
            search centre (a Pareto-guided walk); if False the centre stays
            fixed on the original chromosome.
    """

    mode: str = "combined"
    step_fraction: float = 0.05
    n_continuous_genes: int = 1
    n_rover_genes: int = 1
    p_rover_move: float = 0.5
    move_on_accept: bool = True

    def __post_init__(self) -> None:
        if self.mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}; got {self.mode!r}")
        for name in ("step_fraction", "p_rover_move"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, _NUMERIC_TYPES):
                raise TypeError(
                    f"{name} must be a real number (bool is not accepted); got "
                    f"{type(value).__name__}"
                )
            value = float(value)
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value!r}")
        if not (0.0 < float(self.step_fraction) <= 1.0):
            raise ValueError(
                f"step_fraction must be within (0, 1]; got {self.step_fraction!r}"
            )
        if not (0.0 <= float(self.p_rover_move) <= 1.0):
            raise ValueError(
                f"p_rover_move must be within [0, 1]; got {self.p_rover_move!r}"
            )
        for name in ("n_continuous_genes", "n_rover_genes"):
            value = getattr(self, name)
            if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
                raise TypeError(
                    f"{name} must be a genuine integer (bool is not accepted); "
                    f"got {type(value).__name__}"
                )
            if int(value) <= 0:
                raise ValueError(f"{name} must be positive, got {value}")
        if not isinstance(self.move_on_accept, bool):
            raise TypeError(
                f"move_on_accept must be a bool; got {type(self.move_on_accept).__name__}"
            )


class LocalSearchRecord(NamedTuple):
    """One evaluated neighbour, in call order."""

    eval_index: int
    move_kind: str          # "continuous" or "rover"
    chromosome: tuple
    f1: float
    f2: float
    c1: float
    c2: float
    feasible: bool
    accepted: bool          # entered the Pareto archive
    invalid: bool


class LocalSearchResult(NamedTuple):
    """Outcome of one local-search call.

    ``hv_before``/``hv_after``/``hv_gain`` are None unless a
    ``hypervolume_fn`` was supplied. ``hv_gain`` is the change in the
    *shared* archive's Hypervolume across this call, which is exactly the
    local search's contribution when the archive is not touched elsewhere
    during it.
    """

    n_evaluations: int
    n_feasible: int
    n_infeasible: int
    n_invalid: int
    n_accepted: int
    n_screened_c1: int        # neighbours rejected before evaluation
    n_repaired_c1: int        # neighbours repaired before evaluation
    n_duplicates_skipped: int
    n_continuous_moves: int
    n_rover_moves: int
    hv_before: Optional[float]
    hv_after: Optional[float]
    hv_gain: Optional[float]
    elapsed_seconds: float
    final_chromosome: tuple
    records: Tuple[LocalSearchRecord, ...]


def _validate_rng(rng: Any) -> None:
    if not isinstance(rng, np.random.Generator):
        raise TypeError(
            "rng must be a numpy.random.Generator instance "
            f"(e.g. np.random.default_rng(seed)); got {type(rng).__name__}"
        )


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


def _validate_fitness_result(raw_result: Any) -> Tuple[float, float, float, float]:
    """Require ``evaluate`` to return exactly 4 real numbers.

    Same policy as ``optimizer/nsga2.py`` and ``experiments/baseline.py``:
    a structural violation aborts rather than being silently tolerated.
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
            f"evaluate() must return exactly 4 values (f1, f2, c1, c2); got {len(values)}"
        )
    out: List[float] = []
    for i, value in enumerate(values):
        if isinstance(value, bool) or not isinstance(value, _NUMERIC_TYPES):
            raise TypeError(
                f"evaluate() result element {i} must be a real number (bool is "
                f"not accepted); got {type(value).__name__}"
            )
        out.append(float(value))
    return out[0], out[1], out[2], out[3]


def _continuous_neighbour(
    rng: np.random.Generator,
    chromosome: List[Any],
    lb: np.ndarray,
    ub: np.ndarray,
    n_cont: int,
    params: LocalSearchParams,
) -> List[Any]:
    """Perturb up to ``n_continuous_genes`` continuous genes, bounded.

    Genes whose range is zero (``lb == ub``) cannot move and are skipped,
    so a fixed-width variable is never disturbed.
    """
    out = list(chromosome)
    movable = [i for i in range(n_cont) if ub[i] > lb[i]]
    if not movable:
        return out
    k = min(params.n_continuous_genes, len(movable))
    picks = rng.choice(len(movable), size=k, replace=False)
    for p in np.atleast_1d(picks):
        i = movable[int(p)]
        span = float(ub[i]) - float(lb[i])
        step = params.step_fraction * span
        value = float(out[i]) + float(rng.uniform(-step, step))
        out[i] = float(min(max(value, float(lb[i])), float(ub[i])))
    return out


def _rover_neighbour(
    rng: np.random.Generator,
    chromosome: List[Any],
    rover_start: int,
    compatible: np.ndarray,
    params: LocalSearchParams,
) -> List[Any]:
    """Replace up to ``n_rover_genes`` rover genes with values compatible
    with the rover genes left untouched, so ``c1`` stays satisfied."""
    out = list(chromosome)
    n_rover = compatible.shape[0]
    slots = list(range(rover_start, len(out)))
    k = min(params.n_rover_genes, len(slots))
    picks = rng.choice(len(slots), size=k, replace=False)
    for p in np.atleast_1d(picks):
        slot = slots[int(p)]
        others = [int(out[s]) for s in slots if s != slot]
        if others:
            mask = compatible[:, others].all(axis=1)
            cands = np.nonzero(mask)[0]
        else:
            cands = np.arange(n_rover)
        if cands.size == 0:
            continue
        out[slot] = int(cands[rng.integers(0, cands.size)])
    return out


def local_search(
    rng: np.random.Generator,
    evaluate: Callable[[Sequence[float]], Any],
    chromosome: Sequence[float],
    lb: Sequence[float],
    ub: Sequence[float],
    n_int: int,
    archive: ParetoArchive,
    max_evaluations: int,
    *,
    compatible: Optional[np.ndarray] = None,
    n_rover_genes_in_chromosome: int = 4,
    params: Optional[LocalSearchParams] = None,
    hypervolume_fn: Optional[Callable[[List[Tuple[float, float]]], float]] = None,
    seen: Optional[Set[tuple]] = None,
) -> LocalSearchResult:
    """Run a multi-objective local search around ``chromosome``.

    Args:
        rng: the sole source of randomness, so a call is reproducible.
        evaluate: maps a chromosome to ``[f1, f2, c1, c2]`` (typically
            ``udp.fitness``). Every call is counted.
        chromosome: the starting point. Never modified.
        lb, ub: official bounds, one entry per decision variable.
        n_int: number of trailing integer variables.
        archive: the **shared** ``ParetoArchive``. Acceptance is defined by
            ``try_insert`` returning True, which is what makes this search
            multi-objective. Never replaced or truncated here.
        max_evaluations: hard cap on evaluator calls. Never exceeded.
        compatible: rover compatibility matrix. Required for ``"rover"``
            and ``"combined"`` modes; used to screen or repair every
            neighbour before an evaluation is spent.
        n_rover_genes_in_chromosome: how many trailing genes are rover
            indices (4 for the official problem).
        params: neighbourhood configuration.
        hypervolume_fn: optional callable mapping archive objective points
            to a Hypervolume, used only to report this call's contribution.
        seen: optional shared set of already-evaluated chromosome tuples.
            Supplying one lets a caller avoid re-evaluating chromosomes
            across several local-search calls. Updated in place.

    Returns:
        A :class:`LocalSearchResult`.

    Raises:
        TypeError, ValueError: for malformed arguments, or a structurally
            invalid ``evaluate`` result.
    """
    _validate_rng(rng)
    if not callable(evaluate):
        raise TypeError(f"evaluate must be callable; got {type(evaluate).__name__}")
    if not isinstance(archive, ParetoArchive):
        raise TypeError(
            f"archive must be a ParetoArchive; got {type(archive).__name__}"
        )
    max_evaluations = _validate_budget(max_evaluations, "max_evaluations")
    if params is None:
        params = LocalSearchParams()
    if not isinstance(params, LocalSearchParams):
        raise TypeError(
            f"params must be a LocalSearchParams; got {type(params).__name__}"
        )
    if hypervolume_fn is not None and not callable(hypervolume_fn):
        raise TypeError("hypervolume_fn must be callable or None")

    lb_arr = np.asarray(lb, dtype=float)
    ub_arr = np.asarray(ub, dtype=float)
    if lb_arr.ndim != 1 or lb_arr.shape != ub_arr.shape:
        raise ValueError("lb and ub must be equal-length one-dimensional sequences")
    n = lb_arr.shape[0]
    if not np.all(np.isfinite(lb_arr)) or not np.all(np.isfinite(ub_arr)):
        raise ValueError("lb and ub must contain only finite values")
    if np.any(lb_arr > ub_arr):
        raise ValueError("each lower bound must be <= its corresponding upper bound")
    if isinstance(n_int, bool) or not isinstance(n_int, (int, np.integer)):
        raise TypeError("n_int must be a genuine integer (bool is not accepted)")
    n_int = int(n_int)
    if not (0 <= n_int <= n):
        raise ValueError(f"n_int must satisfy 0 <= n_int <= {n}; got {n_int}")
    n_cont = n - n_int

    if isinstance(n_rover_genes_in_chromosome, bool) or not isinstance(
        n_rover_genes_in_chromosome, (int, np.integer)
    ):
        raise TypeError("n_rover_genes_in_chromosome must be a genuine integer")
    n_rover_genes = int(n_rover_genes_in_chromosome)
    if not (0 < n_rover_genes <= n_int):
        raise ValueError(
            f"n_rover_genes_in_chromosome must satisfy 0 < k <= n_int ({n_int}); "
            f"got {n_rover_genes}"
        )
    rover_start = n - n_rover_genes

    needs_rover = params.mode in ("rover", "combined")
    if needs_rover:
        if compatible is None:
            raise ValueError(
                f"mode {params.mode!r} requires a rover compatibility matrix"
            )
        if not isinstance(compatible, np.ndarray) or compatible.ndim != 2:
            raise TypeError("compatible must be a 2-D numpy array")
        if compatible.dtype != bool:
            raise TypeError("compatible must be a boolean array")

    current = list(chromosome)
    if len(current) != n:
        raise ValueError(f"chromosome must have length {n}; got {len(current)}")

    # Normalize types up front so neighbours inherit the representation
    # contract: leading genes float, trailing genes genuine int.
    for i in range(n_cont):
        if isinstance(current[i], bool) or not isinstance(current[i], _NUMERIC_TYPES):
            raise TypeError(f"chromosome[{i}] must be a real number")
        current[i] = float(current[i])
    for i in range(n_cont, n):
        if isinstance(current[i], bool) or not isinstance(current[i], (int, np.integer)):
            raise TypeError(f"chromosome[{i}] must be a genuine integer")
        current[i] = int(current[i])

    if seen is None:
        seen = set()

    counters = dict(
        n_evaluations=0, n_feasible=0, n_infeasible=0, n_invalid=0, n_accepted=0,
        n_screened_c1=0, n_repaired_c1=0, n_duplicates_skipped=0,
        n_continuous_moves=0, n_rover_moves=0,
    )
    records: List[LocalSearchRecord] = []

    hv_before = (
        hypervolume_fn(archive.objective_points()) if hypervolume_fn is not None else None
    )

    start_time = time.perf_counter()

    # Repair the starting point's rover genes once, so every subsequent
    # neighbour inherits a c1-satisfying rover set.
    if needs_rover and compatible is not None:
        base = [int(v) for v in current[rover_start:]]
        if not is_compatible_set(compatible, base):
            repaired = repair_rover_indices(rng, base, compatible)
            if repaired is not None:
                current[rover_start:] = [int(v) for v in repaired]
                counters["n_repaired_c1"] += 1

    # Each loop pass generates at most one neighbour; only evaluated
    # neighbours consume budget, so screened and duplicate candidates are
    # retried rather than wasting an evaluation. The attempt cap stops a
    # pathological case (e.g. every neighbour a duplicate) from looping
    # forever.
    max_attempts = 50 * max_evaluations
    attempts = 0

    while counters["n_evaluations"] < max_evaluations and attempts < max_attempts:
        attempts += 1

        if params.mode == "continuous":
            kind = "continuous"
        elif params.mode == "rover":
            kind = "rover"
        else:
            kind = "rover" if rng.random() < params.p_rover_move else "continuous"

        if kind == "continuous":
            neighbour = _continuous_neighbour(rng, current, lb_arr, ub_arr, n_cont, params)
        else:
            neighbour = _rover_neighbour(rng, current, rover_start, compatible, params)

        # --- free c1 screening, before any evaluator call ---------------
        if compatible is not None:
            rover_genes = [int(v) for v in neighbour[rover_start:]]
            if not is_compatible_set(compatible, rover_genes):
                repaired = repair_rover_indices(rng, rover_genes, compatible)
                if repaired is None:
                    counters["n_screened_c1"] += 1
                    continue
                neighbour[rover_start:] = [int(v) for v in repaired]
                counters["n_repaired_c1"] += 1

        key = tuple(neighbour)
        if key in seen:
            counters["n_duplicates_skipped"] += 1
            continue
        seen.add(key)

        raw = evaluate(list(neighbour))     # unexpected exceptions propagate
        f1, f2, c1, c2 = _validate_fitness_result(raw)
        eval_index = counters["n_evaluations"]
        counters["n_evaluations"] = eval_index + 1
        counters["n_continuous_moves" if kind == "continuous" else "n_rover_moves"] += 1

        if not all(math.isfinite(v) for v in (f1, f2, c1, c2)):
            counters["n_invalid"] += 1
            records.append(LocalSearchRecord(
                eval_index, kind, key, f1, f2, c1, c2, False, False, True))
            continue

        feasible = is_feasible(c1, c2)
        counters["n_feasible" if feasible else "n_infeasible"] += 1

        # The ONLY acceptance test: did the shared Pareto archive take it?
        accepted = archive.try_insert(list(neighbour), f1, f2, c1, c2)
        if accepted:
            counters["n_accepted"] += 1
            if params.move_on_accept:
                current = list(neighbour)

        records.append(LocalSearchRecord(
            eval_index, kind, key, f1, f2, c1, c2, feasible, accepted, False))

    elapsed = time.perf_counter() - start_time

    hv_after = (
        hypervolume_fn(archive.objective_points()) if hypervolume_fn is not None else None
    )
    hv_gain = None if hv_before is None or hv_after is None else hv_after - hv_before

    if counters["n_evaluations"] > max_evaluations:
        raise RuntimeError(
            "internal error: local search exceeded its evaluation budget "
            f"({counters['n_evaluations']} > {max_evaluations})"
        )

    return LocalSearchResult(
        hv_before=hv_before, hv_after=hv_after, hv_gain=hv_gain,
        elapsed_seconds=elapsed, final_chromosome=tuple(current),
        records=tuple(records), **counters,
    )
