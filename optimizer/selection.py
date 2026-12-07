"""Selection operators for NSGA-II (``docs/NSGA2_DESIGN.md`` Sections 3.3
and 6).

This module contains only pure selection logic. Like
``optimizer/nsga2_sorting.py`` and ``optimizer/nsga2_operators.py``, it has
no dependency on, and never imports, the official evaluator
(``evaluator.constellations_udp``) - it consumes already-computed
``(f1, f2, c1, c2)`` tuples and already-computed rank/crowding-distance
arrays handed to it by the caller.

Nothing here reimplements Pareto dominance, constraint-domination,
non-dominated sorting or crowding distance: all four are reused unchanged
from ``optimizer.nsga2_sorting``, so the algorithm has exactly one
definition of each.

Public API:

- :func:`assign_ranks_and_crowding` - turns a population into the
  ``(ranks, distances)`` pair that both selection steps consume.
- :func:`binary_tournament_selection` - parent selection (Section 3.3).
- :func:`environmental_selection` - elitist ``2N -> N`` survivor selection
  (Section 6).

Convention (matching the rest of the project exactly): an individual is a
``(f1, f2, c1, c2)`` tuple; ``f1``/``f2`` are minimized; feasible means
``c1 <= 0 and c2 <= 0``; a *lower* non-dominated rank is better and, within
one rank, a *larger* crowding distance is better.
"""
from __future__ import annotations

import math
from typing import Any, List, Sequence, Tuple

import numpy as np

from optimizer.nsga2_sorting import crowding_distance, fast_non_dominated_sort

_NUMERIC_TYPES = (int, float, np.integer, np.floating)


# ---------------------------------------------------------------------------
# Private validation helpers.
# ---------------------------------------------------------------------------


def _validate_rng(rng: Any) -> None:
    if not isinstance(rng, np.random.Generator):
        raise TypeError(
            "rng must be a numpy.random.Generator instance "
            "(e.g. np.random.default_rng(seed)); got "
            f"{type(rng).__name__}"
        )


def _validate_count(value: Any, name: str) -> int:
    """Validate a positive, genuine integer count (bool rejected)."""
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(
            f"{name} must be a genuine integer (bool is not accepted); got "
            f"{type(value).__name__}"
        )
    value = int(value)
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _validate_rank_distance_arrays(
    ranks: Any, distances: Any
) -> Tuple[List[int], List[float]]:
    """Validate parallel rank/crowding-distance arrays.

    Ranks must be genuine non-negative integers. Distances must be real
    numbers; ``+inf`` is explicitly **allowed** (boundary individuals of a
    front legitimately receive it, see
    ``optimizer.nsga2_sorting.crowding_distance``), while ``NaN`` and
    ``-inf`` are rejected - neither is producible by that function, so
    either would indicate a caller bug rather than a meaningful value.
    """
    for values, name in ((ranks, "ranks"), (distances, "distances")):
        if not isinstance(values, (list, tuple)):
            raise TypeError(
                f"{name} must be a list or tuple; got {type(values).__name__}"
            )
    if len(ranks) != len(distances):
        raise ValueError(
            "ranks and distances must have the same length, got "
            f"{len(ranks)} and {len(distances)}"
        )
    if len(ranks) == 0:
        raise ValueError("ranks and distances must not be empty")

    ranks_out: List[int] = []
    for i, value in enumerate(ranks):
        if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
            raise TypeError(
                f"ranks[{i}] must be a genuine integer (bool is not "
                f"accepted); got {type(value).__name__}"
            )
        value = int(value)
        if value < 0:
            raise ValueError(f"ranks[{i}] must be non-negative, got {value}")
        ranks_out.append(value)

    distances_out: List[float] = []
    for i, value in enumerate(distances):
        if isinstance(value, bool) or not isinstance(value, _NUMERIC_TYPES):
            raise TypeError(
                f"distances[{i}] must be a real number (bool is not "
                f"accepted); got {type(value).__name__}"
            )
        value = float(value)
        if math.isnan(value):
            raise ValueError(f"distances[{i}] must not be NaN")
        if value == -math.inf:
            raise ValueError(f"distances[{i}] must not be -inf")
        distances_out.append(value)

    return ranks_out, distances_out


# ---------------------------------------------------------------------------
# Rank + crowding-distance assignment.
# ---------------------------------------------------------------------------


def assign_ranks_and_crowding(
    population: Sequence[Sequence[float]],
    rover_threshold: float,
    sat_threshold: float,
) -> Tuple[List[int], List[float]]:
    """Assign a non-dominated rank and a crowding distance to every
    individual, by composing ``fast_non_dominated_sort`` with a per-front
    ``crowding_distance`` call.

    This is pure composition of ``optimizer.nsga2_sorting``'s functions -
    no sorting, dominance or distance logic is reimplemented here.
    Crowding distance is always computed **within a single front**, using
    the objectives only, exactly as Deb et al. (2002) specify.

    Args:
        population: a non-empty sequence of ``(f1, f2, c1, c2)``
            individuals. Not modified.
        rover_threshold: the evaluator's rover-separation threshold
            (``udp._min_rover_dist``), used only for constraint-violation
            normalization inside constraint-domination.
        sat_threshold: the evaluator's satellite-separation threshold
            (``udp._min_sat_dist``).

    Returns:
        ``(ranks, distances)``: two lists of length ``len(population)``,
        aligned with the population's own indices. ``ranks[i] == 0`` means
        individual ``i`` is in the best (non-constraint-dominated) front.

    Raises:
        TypeError, ValueError: propagated unchanged from
            ``fast_non_dominated_sort``/``crowding_distance`` for a malformed
            population, a non-finite objective/constraint, or a
            non-positive threshold.
    """
    population = list(population)
    fronts = fast_non_dominated_sort(population, rover_threshold, sat_threshold)

    ranks: List[int] = [0] * len(population)
    distances: List[float] = [0.0] * len(population)

    for rank, front in enumerate(fronts):
        front_distances = crowding_distance(population, front)
        for index in front:
            ranks[index] = rank
            distances[index] = front_distances[index]

    return ranks, distances


# ---------------------------------------------------------------------------
# Parent selection: binary tournament.
# ---------------------------------------------------------------------------


def _tournament_winner(
    rng: np.random.Generator,
    i: int,
    j: int,
    ranks: Sequence[int],
    distances: Sequence[float],
) -> int:
    """The crowded-comparison operator (Deb et al. 2002): lower rank wins;
    on equal rank the larger crowding distance wins; on a full tie the
    winner is drawn from ``rng``.

    A full tie includes the ``i == j`` case (a competitor can be drawn
    twice, since tournament candidates are sampled with replacement) and
    the case where both individuals are front boundaries with an infinite
    distance. Both consume exactly one extra ``rng`` draw, which keeps the
    random stream a deterministic function of the seed.
    """
    if ranks[i] < ranks[j]:
        return i
    if ranks[j] < ranks[i]:
        return j
    if distances[i] > distances[j]:
        return i
    if distances[j] > distances[i]:
        return j
    return i if rng.random() < 0.5 else j


def binary_tournament_selection(
    rng: np.random.Generator,
    ranks: Sequence[int],
    distances: Sequence[float],
    n_select: int,
) -> List[int]:
    """Binary tournament selection on ``(rank, crowding distance)``
    (``docs/NSGA2_DESIGN.md`` Section 3.3).

    For each of the ``n_select`` mating-pool slots, two candidates are
    drawn uniformly at random **with replacement** and compared with the
    crowded-comparison operator (see :func:`_tournament_winner`). Using the
    same comparator as :func:`environmental_selection` means the algorithm
    has one ranking definition, not two.

    Args:
        rng: A ``numpy.random.Generator`` instance - the only source of
            randomness, so results are reproducible per seed.
        ranks: non-dominated rank per individual (lower is better).
        distances: crowding distance per individual (higher is better);
            ``+inf`` is permitted.
        n_select: number of mating-pool slots to fill. Must be a positive
            genuine integer. May exceed, equal or fall below the population
            size - sampling is with replacement, so the same individual can
            win several slots.

    Returns:
        A list of ``n_select`` population indices, in selection order.
        Duplicates are expected and normal.

    Raises:
        TypeError: if ``rng`` is not a ``numpy.random.Generator``, if
            ``ranks``/``distances`` are not list/tuple, if a rank is not a
            genuine integer, if a distance is not a real number, or if
            ``n_select`` is not a genuine integer (bool rejected
            throughout).
        ValueError: if ``ranks``/``distances`` have different lengths or are
            empty, if a rank is negative, if a distance is ``NaN`` or
            ``-inf``, or if ``n_select`` is not positive.
    """
    _validate_rng(rng)
    ranks_list, distances_list = _validate_rank_distance_arrays(ranks, distances)
    n_select = _validate_count(n_select, "n_select")

    n = len(ranks_list)
    selected: List[int] = []
    for _ in range(n_select):
        i = int(rng.integers(0, n))
        j = int(rng.integers(0, n))
        selected.append(_tournament_winner(rng, i, j, ranks_list, distances_list))

    return selected


# ---------------------------------------------------------------------------
# Environmental selection: elitist 2N -> N truncation.
# ---------------------------------------------------------------------------


def environmental_selection(
    population: Sequence[Sequence[float]],
    n_select: int,
    rover_threshold: float,
    sat_threshold: float,
) -> List[int]:
    """Elitist environmental selection (``docs/NSGA2_DESIGN.md`` Section 6,
    Deb et al. 2002).

    The combined parent+offspring population is constraint-sorted into
    fronts; whole fronts are accepted in rank order while they fit; the
    first front that would overflow is sorted by **descending crowding
    distance** (computed within that front only, from the objectives only)
    and truncated to land on exactly ``n_select`` survivors.

    This is what makes NSGA-II elitist: parents and offspring are ranked in
    one unified sort, so no individual from a worse front can displace one
    from a better front, and a parent that no offspring beats survives on
    its own merit.

    Args:
        population: the combined population (typically size ``2N``) as
            ``(f1, f2, c1, c2)`` individuals. **Not modified** - only
            indices into it are returned.
        n_select: exact number of survivors to return (typically ``N``).
            Must be a positive genuine integer and at most
            ``len(population)``.
        rover_threshold: see :func:`assign_ranks_and_crowding`.
        sat_threshold: see :func:`assign_ranks_and_crowding`.

    Returns:
        Exactly ``n_select`` indices into ``population``, ordered best-front
        first. Within a fully accepted front the original sort order is
        preserved; within a truncated front, survivors are ordered by
        descending crowding distance, with the population index as a
        deterministic tie-break.

    Raises:
        TypeError: if ``n_select`` is not a genuine integer (bool
            rejected), or propagated from the sorting module for a
            malformed population/threshold.
        ValueError: if ``n_select`` is not positive or exceeds
            ``len(population)``, or propagated from the sorting module.
    """
    population = list(population)
    n_select = _validate_count(n_select, "n_select")
    if n_select > len(population):
        raise ValueError(
            f"n_select ({n_select}) must not exceed the population size "
            f"({len(population)})"
        )

    fronts = fast_non_dominated_sort(population, rover_threshold, sat_threshold)

    selected: List[int] = []
    for front in fronts:
        if len(selected) + len(front) <= n_select:
            selected.extend(front)
            if len(selected) == n_select:
                break
            continue

        remaining = n_select - len(selected)
        front_distances = crowding_distance(population, front)
        # Descending crowding distance; population index breaks exact ties
        # deterministically (-inf sorts first, i.e. an infinite distance is
        # kept first, which is the intended "never discard a front
        # boundary" behavior).
        ordered = sorted(front, key=lambda index: (-front_distances[index], index))
        selected.extend(ordered[:remaining])
        break

    if len(selected) != n_select:
        raise RuntimeError(
            "internal error: environmental_selection produced "
            f"{len(selected)} survivors instead of the requested {n_select}; "
            "this should be impossible because fast_non_dominated_sort "
            "assigns every individual to exactly one front"
        )

    return selected
