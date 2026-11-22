"""Random chromosome initialization for the ESA SpOC2 constellations problem.

This module contains only pure sampling logic. It has no dependency on, and
does not import, the official evaluator (``evaluator.constellations_udp``) -
instantiating that module is expensive (it propagates SGP4 mothership orbits
and loads the rover dataset at import time) and is not needed to generate a
chromosome. Callers are expected to obtain the official bounds themselves
(e.g. via ``udp.get_bounds()`` and ``udp.get_nix()``) and pass them in, so
this module never duplicates or hardcodes the evaluator's bound values.

The chromosome layout this module assumes (but does not enforce by name) is
the one described in ``docs/PROBLEM_ANALYSIS.md``: ``lb``/``ub`` describe
all decision variables in order, and the trailing ``n_int`` entries are the
integer-typed variables, matching the official UDP's ``get_nix()`` contract
(pygmo's mixed-integer convention places integer variables at the end of the
chromosome).
"""
from __future__ import annotations

from typing import List, Sequence

import numpy as np


def _is_integral(value: float) -> bool:
    """Return True if ``value`` is mathematically equal to an integer."""
    return float(value) == float(round(value))


def random_chromosome(
    rng: np.random.Generator,
    lb: Sequence[float],
    ub: Sequence[float],
    n_int: int,
) -> list[float | int]:
    """Generate a single random chromosome within ``[lb, ub]``.

    Continuous variables (the leading ``len(lb) - n_int`` entries) are drawn
    uniformly from ``[lb[i], ub[i])`` as Python floats. Integer variables
    (the trailing ``n_int`` entries) are drawn uniformly from the *inclusive*
    range ``[lb[i], ub[i]]`` as Python ints. No additional restriction (e.g.
    uniqueness between variables) is applied beyond the supplied bounds -
    every variable is sampled independently, matching the official search
    space exactly.

    Args:
        rng: A ``numpy.random.Generator`` instance (e.g.
            ``np.random.default_rng(seed)``), supplied by the caller so that
            sampling is explicit and reproducible.
        lb: Lower bounds, one per decision variable. Every entry must be
            finite.
        ub: Upper bounds, one per decision variable, with ``ub[i] >= lb[i]``.
            Every entry must be finite.
        n_int: Number of trailing integer variables. Must be a genuine
            integer (not a ``bool`` or ``float``) satisfying
            ``0 <= n_int <= len(lb)``. The bounds for those trailing
            ``n_int`` variables must themselves be mathematically integral
            (e.g. ``4.0`` is accepted, ``4.5`` is not) - they are not
            silently rounded.

    Returns:
        A list of length ``len(lb)``: the first ``len(lb) - n_int`` entries
        are ``float``, the last ``n_int`` entries are ``int``. This is a
        plain Python list in the exact variable order of ``lb``/``ub``,
        directly usable as the ``x`` argument to the official UDP's
        ``fitness(x)`` method.

    Raises:
        TypeError: if ``rng`` is not a ``numpy.random.Generator``, or if
            ``n_int`` is not a genuine integer (``bool`` and ``float``
            values are rejected).
        ValueError: if ``lb``/``ub`` are not equal-length, non-empty,
            one-dimensional, finite sequences; if any ``lb[i] > ub[i]``; if
            ``n_int`` is out of range; or if any of the trailing ``n_int``
            bounds is not mathematically integral.
    """
    if not isinstance(rng, np.random.Generator):
        raise TypeError(
            "rng must be a numpy.random.Generator instance "
            "(e.g. np.random.default_rng(seed)); got "
            f"{type(rng).__name__}"
        )
    if isinstance(n_int, bool) or not isinstance(n_int, (int, np.integer)):
        raise TypeError(
            f"n_int must be a genuine integer (not bool/float); got "
            f"{type(n_int).__name__}"
        )

    lb_arr = np.asarray(lb, dtype=float)
    ub_arr = np.asarray(ub, dtype=float)

    if lb_arr.ndim != 1 or ub_arr.ndim != 1:
        raise ValueError("lb and ub must be one-dimensional sequences")
    if lb_arr.shape != ub_arr.shape:
        raise ValueError(
            f"lb and ub must have the same length, got {lb_arr.shape[0]} "
            f"and {ub_arr.shape[0]}"
        )
    n = lb_arr.shape[0]
    if n == 0:
        raise ValueError("lb and ub must not be empty")
    if not np.all(np.isfinite(lb_arr)) or not np.all(np.isfinite(ub_arr)):
        raise ValueError("lb and ub must contain only finite values")
    if not (0 <= n_int <= n):
        raise ValueError(f"n_int must satisfy 0 <= n_int <= {n}, got {n_int}")
    if np.any(lb_arr > ub_arr):
        raise ValueError("Each lower bound must be <= its corresponding upper bound")

    n_cont = n - n_int
    for i in range(n_cont, n):
        if not (_is_integral(lb_arr[i]) and _is_integral(ub_arr[i])):
            raise ValueError(
                f"Integer variable bound at index {i} must be mathematically "
                f"integral, got lb={lb_arr[i]!r}, ub={ub_arr[i]!r}"
            )

    chromosome: list[float | int] = [0.0] * n

    for i in range(n_cont):
        chromosome[i] = float(rng.uniform(lb_arr[i], ub_arr[i]))

    for i in range(n_cont, n):
        low = int(round(lb_arr[i]))
        high = int(round(ub_arr[i]))
        # rng.integers has an exclusive upper bound; +1 makes ub inclusive.
        chromosome[i] = int(rng.integers(low, high + 1))

    return chromosome
