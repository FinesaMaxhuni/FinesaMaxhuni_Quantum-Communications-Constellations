"""Objective-space-stratified initialisation for the ESA SpOC2 problem.

Motivation (measured, see docs/HV_GAP_ANALYSIS.md). Decomposing the
Hypervolume of every feasible solution ever evaluated
(9,100 calls -> 7,033 feasible -> a 54-point front, HV 0.5780289) by f2
band shows a severe mismatch between where Hypervolume comes from and
where the search budget was spent:

    f2 band      share of HV   share of evals   leverage
    [0.9, 1.1)      15.5%           2.8%          5.4x
    [1.1, 1.4)      23.4%           0.8%         28.8x

The cause is structural. The second objective is

    f2 = (eta1 * S1 * P1 + eta2 * S2 * P2) / 100000

and uniform sampling of ``eta ~ U(1, 1000)`` with ``S in [4,10]``,
``P in [2,10]`` concentrates probability mass at low f2, so the
HV-critical high-f2 region is reached only by accident.

The key enabling fact: **f2 is free to compute.** Like ``c1`` (which
depends only on the four rover genes), f2 depends only on genes 4, 9, 10,
11, 13 and 14 - no evaluator call is needed to know it. A candidate can
therefore be placed in a chosen f2 band *before* any of the ~1.3 s
evaluator budget is spent on it.

This module samples chromosomes stratified across f2 bands by rejection on
that free quantity. It changes **which candidates are proposed**, never
what the evaluator computes: the official objectives, constraints, bounds,
representation and scoring are untouched.

Like the other ``optimizer/*`` modules, nothing here imports the
evaluator; bounds, the integer count and the rover compatibility matrix
are supplied by the caller.
"""
from __future__ import annotations

import math
from typing import Any, List, Optional, Sequence, Tuple

import numpy as np

from optimizer.initialization import random_chromosome
from optimizer.rover_geometry import is_compatible_set
from optimizer.rover_operators import repair_rover_indices

_NUMERIC_TYPES = (int, float, np.integer, np.floating)

# Gene indices of the official 20-variable chromosome that determine f2.
ETA1, ETA2 = 4, 9
S1, P1 = 10, 11
S2, P2 = 13, 14

F2_SCALE = 100000.0


def f2_of(chromosome: Sequence[float]) -> float:
    """The official second objective, computed directly from the genes.

    Mirrors ``constellation_udp.fitness``'s line
    ``f2 = eta1 * N1 + eta2 * N2`` with ``nf2 = 100000``. Exact, not an
    approximation - and free, so it can gate candidates before any
    evaluator call.
    """
    x = chromosome
    n1 = int(x[S1]) * int(x[P1])
    n2 = int(x[S2]) * int(x[P2])
    return (float(x[ETA1]) * n1 + float(x[ETA2]) * n2) / F2_SCALE


def _validate_rng(rng: Any) -> None:
    if not isinstance(rng, np.random.Generator):
        raise TypeError(
            "rng must be a numpy.random.Generator instance; got "
            f"{type(rng).__name__}"
        )


def _validate_bands(bands: Any) -> List[Tuple[float, float]]:
    if not isinstance(bands, (list, tuple)) or len(bands) == 0:
        raise ValueError("bands must be a non-empty sequence of (lo, hi) pairs")
    out: List[Tuple[float, float]] = []
    for i, b in enumerate(bands):
        if not isinstance(b, (list, tuple)) or len(b) != 2:
            raise ValueError(f"bands[{i}] must be a (lo, hi) pair")
        lo, hi = b
        for v, n in ((lo, "lo"), (hi, "hi")):
            if isinstance(v, bool) or not isinstance(v, _NUMERIC_TYPES):
                raise TypeError(f"bands[{i}] {n} must be a real number")
            if not math.isfinite(float(v)):
                raise ValueError(f"bands[{i}] {n} must be finite")
        lo, hi = float(lo), float(hi)
        if not (0.0 <= lo < hi):
            raise ValueError(f"bands[{i}] must satisfy 0 <= lo < hi; got ({lo}, {hi})")
        out.append((lo, hi))
    return out


def default_bands(reference_f2: float = 1.4) -> List[Tuple[float, float]]:
    """Bands weighted toward the high-f2 region that dominates Hypervolume.

    The upper edge stops just below the reference point: a solution with
    ``f2 >= 1.4`` does not dominate the reference and is discarded by the
    official scorer, so proposing one wastes an evaluation.
    """
    top = reference_f2 * 0.995
    return [(0.00, 0.10), (0.10, 0.30), (0.30, 0.50), (0.50, 0.70),
            (0.70, 0.90), (0.90, 1.10), (1.10, top)]


def sample_in_band(
    rng: np.random.Generator,
    lb: Sequence[float],
    ub: Sequence[float],
    n_int: int,
    band: Tuple[float, float],
    compatible: Optional[np.ndarray] = None,
    max_attempts: int = 4000,
) -> Optional[list]:
    """Draw one chromosome whose (free) f2 lies inside ``band``.

    Rejection sampling on ``f2_of``. Every proposal is an ordinary uniform
    draw from ``random_chromosome``, so the marginal distribution within a
    band is exactly the uniform distribution conditioned on that band - no
    new bias is introduced beyond the intended stratification.

    Rover genes are repaired when a compatibility matrix is supplied, so
    the candidate also satisfies ``c1`` before costing an evaluation.

    Returns None if the band could not be hit within ``max_attempts``
    (callers should fall back to an unconditioned draw rather than
    fabricating one).
    """
    _validate_rng(rng)
    lo, hi = band
    for _ in range(max_attempts):
        chromosome = random_chromosome(rng, lb, ub, n_int)
        if not (lo <= f2_of(chromosome) < hi):
            continue
        if compatible is not None:
            genes = [int(v) for v in chromosome[-4:]]
            if not is_compatible_set(compatible, genes):
                fixed = repair_rover_indices(rng, genes, compatible)
                if fixed is None:
                    continue
                chromosome[-4:] = [int(v) for v in fixed]
        return chromosome
    return None


def stratified_population(
    rng: np.random.Generator,
    lb: Sequence[float],
    ub: Sequence[float],
    n_int: int,
    size: int,
    bands: Optional[Sequence[Tuple[float, float]]] = None,
    compatible: Optional[np.ndarray] = None,
    weights: Optional[Sequence[float]] = None,
) -> List[list]:
    """Build a population spread deliberately across f2 bands.

    Slots are allocated to bands proportionally to ``weights`` (uniform by
    default), then filled by :func:`sample_in_band`. A band that cannot be
    hit falls back to an unconditioned uniform draw, so the population is
    always exactly ``size`` individuals and never silently short.

    Costs **zero evaluator calls** - f2 and c1 are both computable from the
    genes alone.
    """
    _validate_rng(rng)
    if isinstance(size, bool) or not isinstance(size, (int, np.integer)):
        raise TypeError("size must be a genuine integer (bool is not accepted)")
    size = int(size)
    if size <= 0:
        raise ValueError(f"size must be positive; got {size}")

    band_list = _validate_bands(bands if bands is not None else default_bands())

    if weights is None:
        w = np.ones(len(band_list), dtype=float)
    else:
        w = np.asarray([float(v) for v in weights], dtype=float)
        if w.shape != (len(band_list),):
            raise ValueError("weights must have one entry per band")
        if np.any(w < 0) or not np.all(np.isfinite(w)):
            raise ValueError("weights must be finite and non-negative")
        if w.sum() <= 0:
            raise ValueError("weights must not sum to zero")
    w = w / w.sum()

    # Largest-remainder allocation so the slots sum to exactly `size`.
    raw = w * size
    counts = np.floor(raw).astype(int)
    for i in np.argsort(-(raw - counts))[: size - int(counts.sum())]:
        counts[i] += 1

    population: List[list] = []
    for band, k in zip(band_list, counts):
        for _ in range(int(k)):
            chromosome = sample_in_band(rng, lb, ub, n_int, band, compatible)
            if chromosome is None:
                chromosome = random_chromosome(rng, lb, ub, n_int)
                if compatible is not None:
                    genes = [int(v) for v in chromosome[-4:]]
                    fixed = repair_rover_indices(rng, genes, compatible)
                    if fixed is not None:
                        chromosome[-4:] = [int(v) for v in fixed]
            population.append(chromosome)
    return population


def band_coverage(
    objective_points: Sequence[Tuple[float, float]],
    bands: Optional[Sequence[Tuple[float, float]]] = None,
) -> List[int]:
    """How many archive points currently sit in each f2 band.

    Used to steer offspring toward the bands the archive covers least -
    the f2 slabs that contribute Hypervolume but hold no solutions.
    """
    band_list = _validate_bands(bands if bands is not None else default_bands())
    counts = [0] * len(band_list)
    for _, f2 in objective_points:
        for i, (lo, hi) in enumerate(band_list):
            if lo <= f2 < hi:
                counts[i] += 1
                break
    return counts


def band_density(
    objective_points: Sequence[Tuple[float, float]],
    bands: Optional[Sequence[Tuple[float, float]]] = None,
) -> List[float]:
    """Archive points per unit of f2 width, band by band.

    Raw counts are **not** a valid gap measure here because the default
    bands have unequal widths (0.10 to 0.29). A narrow band with two
    points can be better covered than a wide band with three. Hypervolume
    accrues per unit of f2 slab, so density is the width-neutral quantity
    that actually tracks how much unclaimed area a band still holds.
    """
    band_list = _validate_bands(bands if bands is not None else default_bands())
    counts = band_coverage(objective_points, band_list)
    return [c / (hi - lo) for c, (lo, hi) in zip(counts, band_list)]


def pick_gap_band(
    rng: np.random.Generator,
    objective_points: Sequence[Tuple[float, float]],
    bands: Optional[Sequence[Tuple[float, float]]] = None,
) -> Tuple[float, float]:
    """Choose the f2 band with the lowest archive **density**, ties broken
    randomly.

    Density rather than raw count, because the bands are unequal in width
    (see :func:`band_density`). The lowest-density band is where a new
    non-dominated point can claim the widest unclaimed f2 slab and so
    contribute the most area.
    """
    _validate_rng(rng)
    band_list = _validate_bands(bands if bands is not None else default_bands())
    density = band_density(objective_points, band_list)
    lowest = min(density)
    candidates = [i for i, d in enumerate(density) if d == lowest]
    return band_list[int(candidates[rng.integers(0, len(candidates))])]
