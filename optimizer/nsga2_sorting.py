"""Constraint-domination, fast non-dominated sorting, and crowding distance
for NSGA-II, as designed in ``docs/NSGA2_DESIGN.md`` (Sections 4-5).

This module contains only pure sorting/ranking logic. It has no dependency
on, and does not import or instantiate, the official evaluator
(``evaluator.constellations_udp``) - it only ever consumes already-computed
``(f1, f2, c1, c2)`` tuples handed to it by the caller, exactly like
``optimizer/archive.py``. The only project dependency is
``optimizer.archive`` itself, whose ``dominates``/``is_feasible`` functions
are reused directly (never re-derived), so this module's notion of Pareto
dominance among feasible individuals is identical to the external archive's.

Convention (matching the official UDP and ``optimizer/archive.py``
exactly): ``f1``/``f2`` are objectives to minimize, ``c1``/``c2`` are
inequality constraints, and a candidate is feasible iff ``c1 <= 0 and c2
<= 0``.

Constraint-violation normalization (``docs/NSGA2_DESIGN.md`` Section 4.1,
verified against 1,600 real recorded evaluations, not assumed from a single
example)::

    CV(x) = max(0, c1) / rover_threshold + max(0, c2) / sat_threshold

``rover_threshold``/``sat_threshold`` are the evaluator's own
``udp._min_rover_dist`` (3000) / ``udp._min_sat_dist`` (50) attributes -
this module never hardcodes those evaluator-specific numbers itself and
never imports the evaluator to obtain them; callers must supply them
explicitly.
"""
from __future__ import annotations

import math
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np

from optimizer.archive import dominates, is_feasible

_NUMERIC_TYPES = (int, float, np.integer, np.floating)

_CANDIDATE_FIELD_NAMES = ("f1", "f2", "c1", "c2")


def _validate_scalar(value: Any, name: str) -> float:
    """Validate that ``value`` is a real, finite number (bool rejected)."""
    if isinstance(value, bool) or not isinstance(value, _NUMERIC_TYPES):
        raise TypeError(
            f"{name} must be a real number (bool is not accepted); got "
            f"{type(value).__name__}"
        )
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


def _validate_threshold(value: Any, name: str) -> float:
    """Validate a constraint-normalization constant: finite and positive."""
    value = _validate_scalar(value, name)
    if value <= 0.0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return value


def _validate_candidate(candidate: Any, label: Any) -> Tuple[float, float, float, float]:
    """Validate that ``candidate`` is a 4-element ``(f1, f2, c1, c2)``
    sequence of real, finite numbers, and return it as a plain float tuple.
    """
    try:
        length = len(candidate)
    except TypeError:
        raise TypeError(
            f"candidate {label!r} must be a sequence of (f1, f2, c1, c2); "
            f"got {type(candidate).__name__}"
        )
    if length != 4:
        raise ValueError(
            f"candidate {label!r} must have exactly 4 elements "
            f"(f1, f2, c1, c2); got {length}"
        )
    return tuple(
        _validate_scalar(candidate[i], f"candidate {label!r} field {name!r}")
        for i, name in enumerate(_CANDIDATE_FIELD_NAMES)
    )


def constraint_violation(
    c1: float,
    c2: float,
    rover_threshold: float,
    sat_threshold: float,
) -> float:
    """Normalized constraint-violation magnitude (``docs/NSGA2_DESIGN.md``
    Section 4.1): ``max(0, c1) / rover_threshold + max(0, c2) /
    sat_threshold``.

    Evaluates to exactly ``0.0`` for any feasible candidate (``c1 <= 0 and
    c2 <= 0``), since both ``max(0, ...)`` terms vanish - callers do not
    need to special-case feasibility before calling this function.

    Args:
        c1: first inequality constraint value.
        c2: second inequality constraint value.
        rover_threshold: the evaluator's rover-separation threshold
            (``udp._min_rover_dist``, 3000 km at the time of writing).
            Must be finite and strictly positive.
        sat_threshold: the evaluator's satellite-separation threshold
            (``udp._min_sat_dist``, 50 km at the time of writing). Must be
            finite and strictly positive.

    Raises:
        TypeError: if any argument is not a real number (bool rejected).
        ValueError: if any argument is non-finite, or if either threshold
            is not strictly positive.
    """
    c1 = _validate_scalar(c1, "c1")
    c2 = _validate_scalar(c2, "c2")
    rover_threshold = _validate_threshold(rover_threshold, "rover_threshold")
    sat_threshold = _validate_threshold(sat_threshold, "sat_threshold")
    return max(0.0, c1) / rover_threshold + max(0.0, c2) / sat_threshold


def constraint_dominates(
    a: Sequence[float],
    b: Sequence[float],
    rover_threshold: float,
    sat_threshold: float,
) -> bool:
    """Constraint-domination between two candidates (``docs/NSGA2_DESIGN.md``
    Section 4.2, Deb et al. 2002), covering all 5 required cases:

    1. Both feasible: delegates to ``optimizer.archive.dominates`` on
       ``(f1, f2)`` alone - identical semantics to the external archive.
    2. ``a`` feasible, ``b`` infeasible: ``a`` unconditionally
       constraint-dominates ``b`` (objectives/CV not consulted).
    3. ``a`` infeasible, ``b`` feasible: ``a`` never constraint-dominates.
    4. Both infeasible: the strictly smaller normalized
       :func:`constraint_violation` wins; objectives are not compared.
    5. Both infeasible with exactly equal CV (or both feasible with exactly
       equal objectives): neither dominates the other. No tolerance is
       applied anywhere in this function - comparisons use exact IEEE 754
       equality/ordering, matching ``optimizer.archive.dominates``'s own
       exact (epsilon-free) comparisons.

    Args:
        a: a ``(f1, f2, c1, c2)`` candidate.
        b: a ``(f1, f2, c1, c2)`` candidate.
        rover_threshold: see :func:`constraint_violation`.
        sat_threshold: see :func:`constraint_violation`.

    Returns:
        True iff ``a`` constraint-dominates ``b``.

    Raises:
        TypeError: if ``a``/``b`` are not length-4 numeric sequences, or
            either threshold is not a real number.
        ValueError: if any value is non-finite, or either threshold is not
            strictly positive.
    """
    f1_a, f2_a, c1_a, c2_a = _validate_candidate(a, "a")
    f1_b, f2_b, c1_b, c2_b = _validate_candidate(b, "b")
    rover_threshold = _validate_threshold(rover_threshold, "rover_threshold")
    sat_threshold = _validate_threshold(sat_threshold, "sat_threshold")

    a_feasible = is_feasible(c1_a, c2_a)
    b_feasible = is_feasible(c1_b, c2_b)

    if a_feasible and b_feasible:
        return dominates((f1_a, f2_a), (f1_b, f2_b))
    if a_feasible and not b_feasible:
        return True
    if not a_feasible and b_feasible:
        return False

    # Both infeasible: compare normalized constraint violation only.
    cv_a = max(0.0, c1_a) / rover_threshold + max(0.0, c2_a) / sat_threshold
    cv_b = max(0.0, c1_b) / rover_threshold + max(0.0, c2_b) / sat_threshold
    return cv_a < cv_b


def fast_non_dominated_sort(
    population: Sequence[Sequence[float]],
    rover_threshold: float,
    sat_threshold: float,
) -> List[List[int]]:
    """Fast non-dominated sort (Deb et al. 2002) under constraint-domination.

    Args:
        population: a non-empty sequence of ``(f1, f2, c1, c2)`` candidates.
            Not modified by this function.
        rover_threshold: see :func:`constraint_violation`.
        sat_threshold: see :func:`constraint_violation`.

    Returns:
        A list of fronts in rank order (``fronts[0]`` is the best,
        non-constraint-dominated front). Each front is a list of indices
        into ``population``, in the order they were assigned to that
        front. Every valid index of ``population`` appears in exactly one
        front.

    Raises:
        TypeError: if ``population`` is empty-incompatible or any
            candidate/threshold has the wrong type (bool rejected).
        ValueError: if ``population`` is empty, any candidate is malformed
            or non-finite, or either threshold is not finite/positive.
    """
    population = list(population)
    n = len(population)
    if n == 0:
        raise ValueError("population must not be empty")

    candidates = [_validate_candidate(ind, i) for i, ind in enumerate(population)]
    rover_threshold = _validate_threshold(rover_threshold, "rover_threshold")
    sat_threshold = _validate_threshold(sat_threshold, "sat_threshold")

    domination_counts = [0] * n
    dominated_sets: List[List[int]] = [[] for _ in range(n)]

    for i in range(n):
        for j in range(i + 1, n):
            if constraint_dominates(candidates[i], candidates[j], rover_threshold, sat_threshold):
                dominated_sets[i].append(j)
                domination_counts[j] += 1
            elif constraint_dominates(candidates[j], candidates[i], rover_threshold, sat_threshold):
                dominated_sets[j].append(i)
                domination_counts[i] += 1

    fronts: List[List[int]] = []
    current_front = [i for i in range(n) if domination_counts[i] == 0]

    while current_front:
        fronts.append(current_front)
        next_front: List[int] = []
        for i in current_front:
            for j in dominated_sets[i]:
                domination_counts[j] -= 1
                if domination_counts[j] == 0:
                    next_front.append(j)
        current_front = next_front

    assigned = sum(len(front) for front in fronts)
    if assigned != n:
        raise RuntimeError(
            "internal error: fast_non_dominated_sort did not assign every "
            f"individual to exactly one front ({assigned} of {n} assigned); "
            "this would indicate a cycle in constraint_dominates, which "
            "should be impossible for a valid partial order"
        )

    return fronts


def crowding_distance(
    population: Sequence[Sequence[float]],
    indices: Sequence[int],
) -> Dict[int, float]:
    """Crowding distance (Deb et al. 2002) for one front.

    Uses ``f1``/``f2`` (objectives) only - constraint violation is never
    consulted here, even for a front made entirely of infeasible
    individuals (``docs/NSGA2_DESIGN.md`` Section 4.2's "Interaction with
    crowding distance").

    Args:
        population: the full population, as ``(f1, f2, c1, c2)``
            candidates (only ``f1``/``f2`` are read). Not modified.
        indices: the indices (into ``population``) belonging to one front.
            Must be non-empty, contain no duplicates, and each must be a
            valid index into ``population``.

    Returns:
        A dict mapping each of ``indices`` to its crowding distance.
        Boundary individuals (smallest/largest value of an objective) get
        ``float('inf')`` **only when that objective has a nonzero range
        across the front** - this includes every individual when the
        front has 1 or 2 members and at least one objective is non
        -degenerate, by construction. An objective whose value is
        identical across the whole front (``f_m^max == f_m^min``)
        contributes exactly 0 to every individual's distance for that
        objective and never assigns an infinite boundary distance for it
        either (assigning one based on an arbitrary tie-break order would
        be meaningless when every individual shares the same value) -
        instead of raising or propagating ``NaN``.

    Raises:
        TypeError: if any index is not a genuine integer (bool rejected).
        ValueError: if ``indices`` is empty, contains a duplicate or an
            out-of-range index, or if an objective value for one of the
            referenced individuals is non-finite. This is checked for
            every referenced individual - including fronts of size 1 or
            2 - before any distance is computed or returned.
    """
    if len(indices) == 0:
        raise ValueError("indices must not be empty")
    if len(set(indices)) != len(indices):
        raise ValueError("indices must not contain duplicates")

    n = len(population)
    for idx in indices:
        if isinstance(idx, bool) or not isinstance(idx, (int, np.integer)):
            raise TypeError(
                f"every index must be a genuine integer (bool is not "
                f"accepted); got {type(idx).__name__}"
            )
        if not (0 <= idx < n):
            raise ValueError(
                f"index {idx} is out of range for a population of size {n}"
            )

    # Validate every referenced individual's objectives up front, before
    # the small-front early return below - a front of size 1 or 2 must
    # still reject a non-finite f1/f2 rather than silently returning
    # float('inf') for it.
    objective_values: Dict[int, Tuple[float, float]] = {}
    for idx in indices:
        idx = int(idx)
        f1 = _validate_scalar(population[idx][0], f"f1 of population index {idx}")
        f2 = _validate_scalar(population[idx][1], f"f2 of population index {idx}")
        objective_values[idx] = (f1, f2)

    distances: Dict[int, float] = {int(idx): 0.0 for idx in indices}

    if len(indices) <= 2:
        for idx in distances:
            distances[idx] = math.inf
        return distances

    for objective_position in (0, 1):
        values = {idx: objective_values[idx][objective_position] for idx in distances}

        ordered = sorted(distances.keys(), key=lambda i: (values[i], i))

        value_range = values[ordered[-1]] - values[ordered[0]]
        if value_range == 0.0:
            # Degenerate objective: every individual shares this value, so
            # there is no meaningful boundary to mark infinite - this
            # objective contributes 0 to every individual, exactly as if
            # it were absent.
            continue

        distances[ordered[0]] = math.inf
        distances[ordered[-1]] = math.inf

        for position in range(1, len(ordered) - 1):
            left = values[ordered[position - 1]]
            right = values[ordered[position + 1]]
            distances[ordered[position]] += (right - left) / value_range

    return distances
