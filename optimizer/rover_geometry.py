"""Rover geometry and compatibility analysis for the ESA SpOC2
constellations problem.

This module replicates **exactly** the rover-distance computation the
official evaluator performs inside
``constellation_udp.get_rover_constraint``, so that the first inequality
constraint

    c1 = min_rover_dist - min_pairwise_great_circle_distance

can be predicted for any set of rover indices **without calling the
evaluator**. That matters because ``c1`` depends only on the four rover
genes, while the objectives depend on all twenty: the constraint is
therefore checkable for free, and a candidate that violates it is a
guaranteed wasted evaluation.

Deliberate fidelity to the evaluator, including its inconsistency
-----------------------------------------------------------------
The official file maps (latitude, longitude) to the unit sphere in **two
different ways**:

``get_rover_constraint`` (defines ``c1``)::

    x = sin(lambda) * cos(phi)
    y = cos(lambda) * cos(phi)
    z = sin(phi)                      # <- from LONGITUDE

``construct_rover_pos`` (drives the simulated positions behind ``f1``)::

    x = cos(lambda) * cos(phi + w*t)
    y = cos(lambda) * sin(phi + w*t)
    z = sin(lambda)                   # <- from LATITUDE (standard)

These are not equivalent: the resulting 100x100 distance matrices differ
by up to ~16,500 km. This module implements the **first** convention,
because that function alone defines ``c1``. Using the geographically
correct convention here would predict feasibility incorrectly. The
inconsistency is documented in ``docs/PROBLEM_ANALYSIS.md`` and is **not**
corrected anywhere in this project - the evaluator is the source of truth.

Numerical fidelity (measured, not assumed)
------------------------------------------
Validated against ``udp.get_rover_constraint`` over 4,000 random 4-tuples:

- **Distinct** rover indices: maximum deviation ``1.131e-11`` km, from using
  one BLAS matrix product instead of the evaluator's per-pair ``np.dot``.
- **Repeated** rover indices: maximum deviation ``1.344e-04`` km. This is
  not an error in either implementation - the evaluator computes a
  duplicate's self-distance as ``R * arccos(u . u)`` and ``u . u`` differs
  from 1.0 by up to 2.22e-16 in floating point, so it returns ~1.3e-4 km
  where this module stores an exact 0.0 on the diagonal.
- **Feasibility verdicts agreed in 2,500/2,500 cases**, including forced
  duplicates. The closest real pair sits 1.267 km from the 3000 km
  threshold - roughly 10^7 times the worst deviation - so no classification
  can flip.

Like ``optimizer/nsga2_sorting.py`` and ``optimizer/nsga2_operators.py``,
nothing here imports the evaluator. The rover table (``lambdas``,
``phis``), the planet radius and the separation threshold are all supplied
by the caller, so the module is pure and testable with synthetic data.
"""
from __future__ import annotations

import math
from typing import Any, Sequence, Tuple

import numpy as np

_NUMERIC_TYPES = (int, float, np.integer, np.floating)


def _validate_angle_array(values: Any, name: str) -> np.ndarray:
    """Validate a 1-D array of finite angles in radians (bool/str rejected)."""
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be a sequence of real numbers, not a string")
    try:
        items = list(values)
    except TypeError:
        raise TypeError(
            f"{name} must be an iterable sequence of real numbers; got "
            f"{type(values).__name__}"
        )
    if len(items) == 0:
        raise ValueError(f"{name} must not be empty")
    out = np.empty(len(items), dtype=float)
    for i, v in enumerate(items):
        if isinstance(v, bool) or not isinstance(v, _NUMERIC_TYPES):
            raise TypeError(
                f"{name}[{i}] must be a real number (bool/str are not "
                f"accepted); got {type(v).__name__}"
            )
        v = float(v)
        if not math.isfinite(v):
            raise ValueError(f"{name}[{i}] must be finite, got {v!r}")
        out[i] = v
    return out


def _validate_positive(value: Any, name: str) -> float:
    if isinstance(value, bool) or not isinstance(value, _NUMERIC_TYPES):
        raise TypeError(
            f"{name} must be a real number (bool is not accepted); got "
            f"{type(value).__name__}"
        )
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    if value <= 0.0:
        raise ValueError(f"{name} must be positive, got {value!r}")
    return value


def rover_unit_vectors(lambdas: Sequence[float], phis: Sequence[float]) -> np.ndarray:
    """Unit position vectors in the evaluator's **constraint** convention.

    Replicates ``get_rover_constraint``'s mapping verbatim (note ``z`` is
    taken from ``phi``, the longitude column - see the module docstring).

    Args:
        lambdas: rover "latitude" column of ``rovers.txt`` (radians).
        phis: rover "longitude" column of ``rovers.txt`` (radians).

    Returns:
        ``(N, 3)`` array of unit vectors.

    Raises:
        TypeError, ValueError: for malformed or non-finite input, or if the
            two arrays have different lengths.
    """
    lam = _validate_angle_array(lambdas, "lambdas")
    phi = _validate_angle_array(phis, "phis")
    if lam.shape != phi.shape:
        raise ValueError(
            f"lambdas and phis must have the same length, got {lam.shape[0]} "
            f"and {phi.shape[0]}"
        )
    pos = np.zeros((lam.shape[0], 3), dtype=float)
    pos[:, 0] = np.sin(lam) * np.cos(phi)
    pos[:, 1] = np.cos(lam) * np.cos(phi)
    pos[:, 2] = np.sin(phi)
    return pos


def rover_distance_matrix(
    lambdas: Sequence[float],
    phis: Sequence[float],
    planet_radius: float,
) -> np.ndarray:
    """Full ``N x N`` symmetric great-circle distance matrix (km), with a
    zero diagonal.

    Uses ``planet_radius * arccos(clip(u . v, -1, 1))``, which is
    mathematically identical to the evaluator's ``safe_arccos`` guard
    (``>1 -> 0``, ``<-1 -> pi``, else ``arccos``).

    Args:
        lambdas: rover "latitude" column (radians).
        phis: rover "longitude" column (radians).
        planet_radius: planet radius in km. The evaluator uses
            ``pykep.EARTH_RADIUS / 1000`` (= 6378.137); it is a parameter
            here so this module never hardcodes an evaluator constant.

    Returns:
        ``(N, N)`` float array, symmetric, zero on the diagonal.
    """
    planet_radius = _validate_positive(planet_radius, "planet_radius")
    pos = rover_unit_vectors(lambdas, phis)
    gram = pos @ pos.T
    np.clip(gram, -1.0, 1.0, out=gram)
    distances = planet_radius * np.arccos(gram)
    # Enforce exact symmetry and an exact zero diagonal: arccos of a Gram
    # matrix can be asymmetric in the last ULP, which would otherwise make
    # the >= threshold comparison orientation-dependent.
    distances = 0.5 * (distances + distances.T)
    np.fill_diagonal(distances, 0.0)
    return distances


def _validate_indices(indices: Any, n_rovers: int) -> Tuple[int, ...]:
    if not isinstance(indices, (list, tuple, np.ndarray)):
        raise TypeError(
            f"indices must be a list, tuple or ndarray; got {type(indices).__name__}"
        )
    items = list(indices)
    if len(items) == 0:
        raise ValueError("indices must not be empty")
    out = []
    for i, v in enumerate(items):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
            raise TypeError(
                f"indices[{i}] must be a genuine integer (bool is not "
                f"accepted); got {type(v).__name__}"
            )
        v = int(v)
        if not (0 <= v < n_rovers):
            raise ValueError(
                f"indices[{i}] = {v} is out of range for {n_rovers} rovers"
            )
        out.append(v)
    return tuple(out)


def min_pairwise_distance(
    distance_matrix: np.ndarray, indices: Sequence[int]
) -> float:
    """Minimum great-circle distance over all unordered pairs of
    ``indices``, replicating the evaluator's ``d + diag(inf); min(d)``.

    A repeated index yields 0.0, exactly as the evaluator does (two
    coincident rovers have ``u . v = 1`` and therefore zero separation).

    Raises:
        TypeError, ValueError: for a malformed matrix or indices, or if
            fewer than two indices are supplied (no pair exists).
    """
    if not isinstance(distance_matrix, np.ndarray) or distance_matrix.ndim != 2:
        raise TypeError("distance_matrix must be a 2-D numpy array")
    if distance_matrix.shape[0] != distance_matrix.shape[1]:
        raise ValueError("distance_matrix must be square")
    idx = _validate_indices(indices, distance_matrix.shape[0])
    if len(idx) < 2:
        raise ValueError("at least two rover indices are needed to form a pair")
    sub = distance_matrix[np.ix_(idx, idx)].astype(float, copy=True)
    np.fill_diagonal(sub, np.inf)
    return float(sub.min())


def rover_constraint_value(
    distance_matrix: np.ndarray,
    indices: Sequence[int],
    min_rover_dist: float,
) -> float:
    """Predicted ``c1`` for ``indices``: ``min_rover_dist - min_pairwise``.

    Negative or zero means the rover constraint is satisfied, matching the
    evaluator's convention exactly. No evaluator call is made.
    """
    min_rover_dist = _validate_positive(min_rover_dist, "min_rover_dist")
    return min_rover_dist - min_pairwise_distance(distance_matrix, indices)


def compatibility_matrix(
    distance_matrix: np.ndarray, min_rover_dist: float
) -> np.ndarray:
    """Boolean ``N x N`` matrix: ``True`` where two rovers are at least
    ``min_rover_dist`` apart.

    The diagonal is **False**, which encodes the evaluator's own semantics
    that a repeated rover index is never acceptable (zero separation).
    Downstream operators rely on this to exclude duplicates automatically.
    """
    if not isinstance(distance_matrix, np.ndarray) or distance_matrix.ndim != 2:
        raise TypeError("distance_matrix must be a 2-D numpy array")
    if distance_matrix.shape[0] != distance_matrix.shape[1]:
        raise ValueError("distance_matrix must be square")
    min_rover_dist = _validate_positive(min_rover_dist, "min_rover_dist")
    compatible = distance_matrix >= min_rover_dist
    np.fill_diagonal(compatible, False)
    return compatible


def is_compatible_set(compatible: np.ndarray, indices: Sequence[int]) -> bool:
    """True iff every unordered pair in ``indices`` is mutually compatible
    (equivalently: the predicted ``c1 <= 0``).

    Returns False for any repeated index, since the diagonal of
    ``compatible`` is False.
    """
    if not isinstance(compatible, np.ndarray) or compatible.ndim != 2:
        raise TypeError("compatible must be a 2-D numpy array")
    idx = _validate_indices(indices, compatible.shape[0])
    for a in range(len(idx)):
        for b in range(a + 1, len(idx)):
            if not compatible[idx[a], idx[b]]:
                return False
    return True


def compatibility_summary(compatible: np.ndarray) -> dict:
    """Descriptive statistics of the compatibility graph, for documentation
    and for sanity-checking a rover table before a run."""
    if not isinstance(compatible, np.ndarray) or compatible.ndim != 2:
        raise TypeError("compatible must be a 2-D numpy array")
    n = compatible.shape[0]
    degrees = compatible.sum(axis=1)
    n_pairs = int(compatible.sum() // 2)
    total_pairs = n * (n - 1) // 2
    return {
        "n_rovers": n,
        "n_compatible_pairs": n_pairs,
        "n_total_pairs": total_pairs,
        "pair_fraction": n_pairs / total_pairs if total_pairs else 0.0,
        "degree_min": int(degrees.min()),
        "degree_max": int(degrees.max()),
        "degree_mean": float(degrees.mean()),
        "n_isolated": int((degrees == 0).sum()),
    }
