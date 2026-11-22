"""Hypervolume scoring for the ESA SpOC2 constellations problem.

This module never computes a hypervolume itself. Both public functions
ultimately delegate to the official ``combine_scores()`` function in
``evaluator.constellations_udp`` (imported lazily, inside the function
body, so merely importing this module does not trigger the evaluator's
expensive module-level construction - see ``docs/ENVIRONMENT_SETUP.md``).
That official function already hardcodes the reference point ``[1.2, 1.4]``
and the ``-HV * 10000`` score convention; this module preserves both
unchanged and adds no reference point of its own.

Feasibility and Pareto filtering are deliberately *not* performed here,
matching the official function's own behavior: the caller is responsible
for passing only feasible objective points (e.g. via
``optimizer.archive.ParetoArchive.objective_points()``), which already
guarantees feasible, mutually non-dominated points.
"""
from __future__ import annotations

import math
from typing import Any, Iterable, List, Tuple

import numpy as np

_NUMERIC_TYPES = (int, float, np.integer, np.floating)


def _validate_coordinate(value: Any, name: str) -> float:
    """Validate a single objective coordinate: a real, finite, non-bool
    number (Python or NumPy). Returns it as a plain Python float."""
    if isinstance(value, bool) or not isinstance(value, _NUMERIC_TYPES):
        raise TypeError(
            f"{name} must be a real number (bool is not accepted); got "
            f"{type(value).__name__}"
        )
    value_f = float(value)
    if not math.isfinite(value_f):
        raise ValueError(f"{name} must be finite, got {value_f!r}")
    return value_f


def _validate_point(point: Any, index: int) -> Tuple[float, float]:
    """Validate one point: an ordered, indexable, 2-element sequence of
    finite numeric coordinates. Returns a clean ``(f1, f2)`` float tuple.

    A bare scalar (no ``__len__``) and ``str``/``bytes`` (which have a
    ``__len__`` but are not meaningful (f1, f2) containers) are rejected,
    as is any sequence whose length is not exactly 2.
    """
    if isinstance(point, (str, bytes)) or not hasattr(point, "__len__"):
        raise TypeError(
            f"point at index {index} must be a 2-element (f1, f2) "
            f"sequence; got {type(point).__name__}"
        )
    if len(point) != 2:
        raise ValueError(
            f"point at index {index} must have exactly 2 coordinates "
            f"(f1, f2); got {len(point)}"
        )
    f1 = _validate_coordinate(point[0], f"point {index}'s f1")
    f2 = _validate_coordinate(point[1], f"point {index}'s f2")
    return (f1, f2)


def official_hypervolume_score(points: Iterable[Any]) -> float:
    """Official leaderboard score for a collection of ``(f1, f2)`` points.

    Delegates the entire calculation to
    ``evaluator.constellations_udp.combine_scores`` - this function never
    computes a hypervolume itself. That official function hardcodes the
    reference point ``[1.2, 1.4]`` and returns ``-HV * 10000`` (so a more
    negative result means a larger, better hypervolume); both are
    preserved here completely unchanged.

    No feasibility or Pareto-dominance filtering is performed by this
    function - only the official reference-point filtering that
    ``combine_scores`` itself already applies. Callers are responsible for
    passing only feasible objective points (e.g. from
    ``ParetoArchive.objective_points()``).

    Args:
        points: an iterable of 2-element ``(f1, f2)`` sequences. Iterated
            (materialized into a list) exactly once, so a one-shot
            iterable such as a generator is accepted. An empty iterable is
            valid input, not an error, and yields the official ``0.0``.

    Returns:
        The official score, unchanged from what ``combine_scores`` itself
        returns for the equivalent ``(f1, f2)`` values.

    Raises:
        TypeError: if any point is not an indexable 2-element sequence
            (e.g. a bare scalar, or a ``str``/``bytes``), or if any
            coordinate is not a real number (``bool`` is rejected).
        ValueError: if any point does not have exactly 2 coordinates, or
            if any coordinate is NaN or infinite.
    """
    points_list = list(points)  # single materialization of the iterable

    validated_points: List[Tuple[float, float]] = [
        _validate_point(point, i) for i, point in enumerate(points_list)
    ]

    from evaluator.constellations_udp import combine_scores

    return combine_scores(validated_points)


def hypervolume(points: Iterable[Any]) -> float:
    """Plain, non-negative hypervolume value for a collection of
    ``(f1, f2)`` points.

    Computed exclusively from :func:`official_hypervolume_score` - this
    function never imports or calls PyGMO directly, and never computes a
    hypervolume itself:

        hypervolume(points) == -official_hypervolume_score(points) / 10000.0

    Args:
        points: see :func:`official_hypervolume_score`.

    Returns:
        The non-negative hypervolume (``0.0`` if no point dominates the
        official reference point, including for empty input).

    Raises:
        Same as :func:`official_hypervolume_score`.
    """
    return -official_hypervolume_score(points) / 10000.0
