"""Mixed-variable genetic operators (crossover, mutation) for NSGA-II, as
designed in ``docs/NSGA2_DESIGN.md`` (Section 3).

This module contains only pure genetic-operator logic. It has no
dependency on, and does not import or instantiate, the official evaluator
(``evaluator.constellations_udp``) - it only ever consumes already-built
chromosomes and bounds handed to it by the caller, exactly like
``optimizer/initialization.py``.

Chromosome convention (matching ``optimizer/initialization.py`` and
``docs/NSGA2_DESIGN.md`` Section 1 exactly): a chromosome is a plain
``list``/``tuple`` of ``len(lb)`` genes; the leading ``len(lb) - n_int``
genes are continuous (``float``), the trailing ``n_int`` genes are
integer (genuine Python ``int``, never ``float``). Every operator in this
module preserves that exact per-gene type split in its returned
chromosomes/segments.

Two independent variable-type operator pairs are provided, matching
``docs/NSGA2_DESIGN.md`` Section 3:

- Continuous genes (0-9): Simulated Binary Crossover (SBX, Deb & Agrawal
  1995) and polynomial mutation (Deb & Goyal 1996) - the standard
  real-coded NSGA-II operator pair.
- Integer genes (10-19): uniform crossover (Syswerda 1989) and uniform
  random-reset mutation - chosen over a rounded-SBX adaptation because
  several integer genes (``r1..r4``, rover-selection indices) carry no
  locality meaning (see ``docs/NSGA2_DESIGN.md`` Section 3.2).

Each pair is exposed both as a pure, single-variable-type function
(``sbx_crossover``/``polynomial_mutation`` and
``uniform_integer_crossover``/``integer_reset_mutation``) and as a
chromosome-level convenience wrapper (``crossover``/``mutate``) that
splits a full mixed chromosome into its continuous/integer blocks,
applies the matching operator to each, and reassembles the result.
"""
from __future__ import annotations

import math
from typing import Any, List, Sequence, Tuple

import numpy as np

_NUMERIC_TYPES = (int, float, np.integer, np.floating)

# Parents whose values differ by less than this are treated as equal by
# SBX (bypassing the main formula, which would otherwise divide by
# ``y2 - y1 == 0``). Matches the epsilon used in common reference
# implementations (e.g. the original NSGA-II C code, DEAP, pymoo).
_SBX_EPS = 1e-14


# ---------------------------------------------------------------------------
# Private validation helpers (deliberately not imported from
# optimizer/initialization.py or optimizer/nsga2_sorting.py - each of those
# modules' validators are private by convention, and per prior project
# review, helpers are duplicated rather than extracted into a shared module
# unless a concrete necessity arises).
# ---------------------------------------------------------------------------


def _is_integral(value: float) -> bool:
    """Return True if ``value`` is mathematically equal to an integer."""
    return float(value) == float(round(value))


def _validate_rng(rng: Any) -> None:
    if not isinstance(rng, np.random.Generator):
        raise TypeError(
            "rng must be a numpy.random.Generator instance "
            "(e.g. np.random.default_rng(seed)); got "
            f"{type(rng).__name__}"
        )


def _validate_probability(value: Any, name: str) -> float:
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
    return value


def _validate_distribution_index(value: Any, name: str) -> float:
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


def _validate_bound_sequence(values: Any, name: str) -> List[float]:
    """Validate that ``values`` is an iterable sequence of real numbers
    (bool and str/bytes rejected, element-wise) and return it as a plain
    ``list[float]``. ``np.asarray(..., dtype=float)`` alone would silently
    accept booleans (``True`` -> ``1.0``) and numeric strings (``"1.0"``
    -> ``1.0``) - this helper rejects both *before* any such conversion."""
    if isinstance(values, (str, bytes)):
        raise TypeError(f"{name} must be an iterable sequence of real numbers, not a string")
    try:
        items = list(values)
    except TypeError:
        raise TypeError(f"{name} must be an iterable sequence of real numbers; got {type(values).__name__}")
    out: List[float] = []
    for i, v in enumerate(items):
        if isinstance(v, bool) or not isinstance(v, _NUMERIC_TYPES):
            raise TypeError(
                f"{name}[{i}] must be a real number (bool/str are not "
                f"accepted); got {type(v).__name__}"
            )
        out.append(float(v))
    return out


def _validate_bounds_arrays(lb: Sequence[float], ub: Sequence[float]) -> Tuple[np.ndarray, np.ndarray]:
    """Validate that ``lb``/``ub`` are equal-length, non-empty sequences of
    genuine real numbers (bool and numeric-string entries rejected), that
    are finite and satisfy ``lb[i] <= ub[i]`` everywhere. No integrality
    requirement here - that is layered on separately where needed."""
    lb_values = _validate_bound_sequence(lb, "lb")
    ub_values = _validate_bound_sequence(ub, "ub")
    if len(lb_values) != len(ub_values):
        raise ValueError(
            f"lb and ub must have the same length, got {len(lb_values)} "
            f"and {len(ub_values)}"
        )
    if len(lb_values) == 0:
        raise ValueError("lb and ub must not be empty")
    lb_arr = np.asarray(lb_values, dtype=float)
    ub_arr = np.asarray(ub_values, dtype=float)
    if not np.all(np.isfinite(lb_arr)) or not np.all(np.isfinite(ub_arr)):
        raise ValueError("lb and ub must contain only finite values")
    if np.any(lb_arr > ub_arr):
        raise ValueError("Each lower bound must be <= its corresponding upper bound")
    return lb_arr, ub_arr


def _validate_within_bounds(values: Sequence[float], lb_arr: np.ndarray, ub_arr: np.ndarray, label: str) -> None:
    """Validate that every gene in ``values`` lies within its declared
    inclusive bounds ``[lb_arr[i], ub_arr[i]]``. Works identically for
    continuous (``float``) and integer (``int``) gene values - the
    comparison is purely numeric. Raises before any random-number
    generation occurs in every caller, so an invalid input never advances
    the supplied ``rng``'s state."""
    for i, value in enumerate(values):
        if value < lb_arr[i] or value > ub_arr[i]:
            raise ValueError(
                f"{label}[{i}] = {value!r} is outside its declared bounds "
                f"[{lb_arr[i]!r}, {ub_arr[i]!r}]"
            )


def _validate_integral_bounds(lb_arr: np.ndarray, ub_arr: np.ndarray, start: int, end: int) -> None:
    for i in range(start, end):
        if not (_is_integral(lb_arr[i]) and _is_integral(ub_arr[i])):
            raise ValueError(
                f"Integer variable bound at index {i} must be mathematically "
                f"integral, got lb={lb_arr[i]!r}, ub={ub_arr[i]!r}"
            )


def _validate_mixed_bounds(
    lb: Sequence[float], ub: Sequence[float], n_int: Any
) -> Tuple[np.ndarray, np.ndarray, int, int]:
    """Validate mixed continuous/integer bounds exactly like
    ``optimizer.initialization.random_chromosome`` does, and return
    ``(lb_arr, ub_arr, n, n_cont)``."""
    if isinstance(n_int, bool) or not isinstance(n_int, (int, np.integer)):
        raise TypeError(
            f"n_int must be a genuine integer (not bool/float); got "
            f"{type(n_int).__name__}"
        )
    lb_arr, ub_arr = _validate_bounds_arrays(lb, ub)
    n = lb_arr.shape[0]
    if not (0 <= n_int <= n):
        raise ValueError(f"n_int must satisfy 0 <= n_int <= {n}, got {n_int}")
    n_cont = n - n_int
    _validate_integral_bounds(lb_arr, ub_arr, n_cont, n)
    return lb_arr, ub_arr, n, n_cont


def _validate_continuous_sequence(values: Any, n: int, label: str) -> List[float]:
    if not isinstance(values, (list, tuple)):
        raise TypeError(f"{label} must be a list or tuple; got {type(values).__name__}")
    if len(values) != n:
        raise ValueError(f"{label} must have length {n}, got {len(values)}")
    out: List[float] = []
    for i, v in enumerate(values):
        if isinstance(v, bool) or not isinstance(v, _NUMERIC_TYPES):
            raise TypeError(
                f"{label}[{i}] must be a real number (bool is not accepted); "
                f"got {type(v).__name__}"
            )
        v = float(v)
        if not math.isfinite(v):
            raise ValueError(f"{label}[{i}] must be finite, got {v!r}")
        out.append(v)
    return out


def _validate_integer_sequence(values: Any, n: int, label: str) -> List[int]:
    if not isinstance(values, (list, tuple)):
        raise TypeError(f"{label} must be a list or tuple; got {type(values).__name__}")
    if len(values) != n:
        raise ValueError(f"{label} must have length {n}, got {len(values)}")
    out: List[int] = []
    for i, v in enumerate(values):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
            raise TypeError(
                f"{label}[{i}] must be a genuine integer (not bool/float); "
                f"got {type(v).__name__}"
            )
        out.append(int(v))
    return out


def _validate_chromosome(
    chromosome: Any, n: int, n_cont: int, label: str
) -> Tuple[List[float], List[int]]:
    """Validate a full mixed chromosome and split it into
    ``(continuous_genes, integer_genes)``."""
    if not isinstance(chromosome, (list, tuple)):
        raise TypeError(f"{label} must be a list or tuple; got {type(chromosome).__name__}")
    if len(chromosome) != n:
        raise ValueError(f"{label} must have length {n}, got {len(chromosome)}")
    cont = _validate_continuous_sequence(list(chromosome[:n_cont]), n_cont, f"{label} continuous genes")
    integer = _validate_integer_sequence(list(chromosome[n_cont:]), n - n_cont, f"{label} integer genes")
    return cont, integer


# ---------------------------------------------------------------------------
# Continuous-gene operators: SBX crossover, polynomial mutation.
# ---------------------------------------------------------------------------


def sbx_crossover(
    rng: np.random.Generator,
    parent_a: Sequence[float],
    parent_b: Sequence[float],
    lb: Sequence[float],
    ub: Sequence[float],
    eta_c: float,
) -> Tuple[List[float], List[float]]:
    """Simulated Binary Crossover (SBX, Deb & Agrawal 1995) on a pair of
    continuous-only gene vectors, following the bounded formulation used
    in the original NSGA-II reference implementation.

    Each gene is crossed independently: if the two parents' values at
    that gene differ by more than a tiny numerical epsilon, two
    trial offspring values are computed from the standard SBX
    spread-factor formula (using the gene's own bounds to keep both
    children within ``[lb[i], ub[i]]`` by construction) and then randomly
    assigned between the two returned children; a ``min``/``max`` clip is
    applied afterward purely to guard against floating-point boundary
    drift in that formula, not as the primary bound-enforcement
    mechanism. If the two parents' values are equal (within the epsilon),
    SBX is skipped for that gene and both children simply copy the shared
    parent value - this also safely covers the fixed-width case
    ``lb[i] == ub[i]`` (both parents must already equal that single
    allowed value, so the equality branch is always taken for it).

    Args:
        rng: A ``numpy.random.Generator`` instance.
        parent_a: First parent's continuous genes, length ``len(lb)``.
        parent_b: Second parent's continuous genes, length ``len(lb)``.
        lb: Lower bounds, one per continuous gene. Must be finite.
        ub: Upper bounds, one per continuous gene, ``ub[i] >= lb[i]``.
            Must be finite.
        eta_c: SBX distribution index. Must be a finite, strictly
            positive real number (commonly 10-20).

    Returns:
        ``(child_a, child_b)``: two new ``list[float]`` chromosome
        segments, each of length ``len(lb)``, independent of the inputs
        (the parents are never modified).

    Raises:
        TypeError: if ``rng`` is not a ``numpy.random.Generator``, if
            ``eta_c`` is not a real number (bool rejected), or if either
            parent is not a list/tuple of real numbers (bool rejected).
        ValueError: if ``lb``/``ub`` are malformed (see
            ``docs/NSGA2_DESIGN.md``: equal length, non-empty,
            one-dimensional, finite, ``lb[i] <= ub[i]``), if ``eta_c`` is
            not finite/positive, if either parent has the wrong length or
            a non-finite gene value, or if either parent has a gene
            outside its declared ``[lb[i], ub[i]]`` bounds (checked
            before any random-number generation, so an invalid input
            never advances ``rng``'s state).
    """
    _validate_rng(rng)
    eta_c = _validate_distribution_index(eta_c, "eta_c")
    lb_arr, ub_arr = _validate_bounds_arrays(lb, ub)
    n = lb_arr.shape[0]
    a = _validate_continuous_sequence(parent_a, n, "parent_a")
    b = _validate_continuous_sequence(parent_b, n, "parent_b")
    _validate_within_bounds(a, lb_arr, ub_arr, "parent_a")
    _validate_within_bounds(b, lb_arr, ub_arr, "parent_b")

    child_a: List[float] = [0.0] * n
    child_b: List[float] = [0.0] * n
    exponent = eta_c + 1.0
    inv_exponent = 1.0 / exponent

    for i in range(n):
        y1, y2 = a[i], b[i]
        if abs(y1 - y2) <= _SBX_EPS:
            child_a[i] = y1
            child_b[i] = y2
            continue

        yl, yu = float(lb_arr[i]), float(ub_arr[i])
        if y1 > y2:
            y1, y2 = y2, y1
        spread = y2 - y1
        u = rng.random()

        beta = 1.0 + (2.0 * (y1 - yl) / spread)
        alpha = 2.0 - beta ** (-exponent)
        if u <= 1.0 / alpha:
            beta_q = (u * alpha) ** inv_exponent
        else:
            beta_q = (1.0 / (2.0 - u * alpha)) ** inv_exponent
        c1 = 0.5 * ((y1 + y2) - beta_q * spread)

        beta = 1.0 + (2.0 * (yu - y2) / spread)
        alpha = 2.0 - beta ** (-exponent)
        if u <= 1.0 / alpha:
            beta_q = (u * alpha) ** inv_exponent
        else:
            beta_q = (1.0 / (2.0 - u * alpha)) ** inv_exponent
        c2 = 0.5 * ((y1 + y2) + beta_q * spread)

        c1 = min(max(c1, yl), yu)
        c2 = min(max(c2, yl), yu)

        if rng.random() <= 0.5:
            child_a[i], child_b[i] = float(c2), float(c1)
        else:
            child_a[i], child_b[i] = float(c1), float(c2)

    return child_a, child_b


def polynomial_mutation(
    rng: np.random.Generator,
    chromosome: Sequence[float],
    lb: Sequence[float],
    ub: Sequence[float],
    eta_m: float,
    p_mutation: float,
) -> List[float]:
    """Polynomial mutation (Deb & Goyal 1996) on a continuous-only gene
    vector, following the bounded formulation used in the original
    NSGA-II reference implementation.

    Each gene is mutated independently with probability ``p_mutation``.
    When selected, the new value is drawn from the standard polynomial
    perturbation distribution around the current value (parameterized by
    ``eta_m`` and the gene's own bounds), then clipped to
    ``[lb[i], ub[i]]`` purely to guard against floating-point boundary
    drift - the formula itself is derived from the bounds, so this is a
    safety net, not the primary bound-enforcement mechanism.

    A fixed-width gene (``lb[i] == ub[i]``) is left unchanged regardless
    of ``p_mutation`` - there is no value other than the single allowed
    one to mutate toward, and the standard formula would otherwise divide
    by a zero-width range.

    Args:
        rng: A ``numpy.random.Generator`` instance.
        chromosome: Continuous genes to mutate, length ``len(lb)``. Not
            modified in place.
        lb: Lower bounds, one per gene. Must be finite.
        ub: Upper bounds, one per gene, ``ub[i] >= lb[i]``. Must be
            finite.
        eta_m: Polynomial mutation distribution index. Must be finite and
            strictly positive (commonly 20).
        p_mutation: Per-gene mutation probability, in ``[0, 1]``.

    Returns:
        A new ``list[float]`` of length ``len(lb)``; ``chromosome`` is
        never modified.

    Raises:
        TypeError: if ``rng`` is not a ``numpy.random.Generator``, if
            ``eta_m``/``p_mutation`` are not real numbers (bool
            rejected), or if ``chromosome`` is not a list/tuple of real
            numbers (bool rejected).
        ValueError: if ``lb``/``ub`` are malformed, if ``eta_m`` is not
            finite/positive, if ``p_mutation`` is not within ``[0, 1]``,
            if ``chromosome`` has the wrong length or a non-finite gene
            value, or if ``chromosome`` has a gene outside its declared
            ``[lb[i], ub[i]]`` bounds (checked before any random-number
            generation - and regardless of ``p_mutation``, including
            ``p_mutation == 0`` - so an invalid input never advances
            ``rng``'s state).
    """
    _validate_rng(rng)
    eta_m = _validate_distribution_index(eta_m, "eta_m")
    p_mutation = _validate_probability(p_mutation, "p_mutation")
    lb_arr, ub_arr = _validate_bounds_arrays(lb, ub)
    n = lb_arr.shape[0]
    values = _validate_continuous_sequence(chromosome, n, "chromosome")
    _validate_within_bounds(values, lb_arr, ub_arr, "chromosome")

    child = list(values)
    exponent = eta_m + 1.0
    mut_pow = 1.0 / exponent

    for i in range(n):
        if rng.random() >= p_mutation:
            continue

        yl, yu = float(lb_arr[i]), float(ub_arr[i])
        if yu == yl:
            continue

        y = child[i]
        span = yu - yl
        delta1 = (y - yl) / span
        delta2 = (yu - y) / span
        rnd = rng.random()

        if rnd <= 0.5:
            xy = 1.0 - delta1
            val = 2.0 * rnd + (1.0 - 2.0 * rnd) * (xy ** exponent)
            delta_q = val ** mut_pow - 1.0
        else:
            xy = 1.0 - delta2
            val = 2.0 * (1.0 - rnd) + 2.0 * (rnd - 0.5) * (xy ** exponent)
            delta_q = 1.0 - val ** mut_pow

        y = y + delta_q * span
        y = min(max(y, yl), yu)
        child[i] = float(y)

    return child


# ---------------------------------------------------------------------------
# Integer-gene operators: uniform crossover, uniform random-reset mutation.
# ---------------------------------------------------------------------------


def uniform_integer_crossover(
    rng: np.random.Generator,
    parent_a: Sequence[int],
    parent_b: Sequence[int],
    p_swap: float = 0.5,
) -> Tuple[List[int], List[int]]:
    """Uniform crossover (Syswerda 1989) on a pair of integer-only gene
    vectors: each gene is independently exchanged between the two
    children with probability ``p_swap``.

    No rounding, bounds, or locality assumption is involved - a child
    gene is always exactly one of the two parents' already-valid integer
    values, so the result is trivially within bounds and never needs
    clipping (``docs/NSGA2_DESIGN.md`` Section 3.2's stated reason for
    preferring this over a rounded-SBX adaptation for the rover-selection
    genes).

    Args:
        rng: A ``numpy.random.Generator`` instance.
        parent_a: First parent's integer genes (genuine ``int``/
            ``np.integer`` values, bool rejected).
        parent_b: Second parent's integer genes, same length as
            ``parent_a``.
        p_swap: Per-gene probability of exchanging the two parents'
            values, in ``[0, 1]``. Default ``0.5``
            (``docs/NSGA2_DESIGN.md`` Section 9).

    Returns:
        ``(child_a, child_b)``: two new ``list[int]`` chromosome
        segments, each of length ``len(parent_a)``, independent of the
        inputs.

    Raises:
        TypeError: if ``rng`` is not a ``numpy.random.Generator``, if
            ``p_swap`` is not a real number (bool rejected), or if either
            parent is not a list/tuple of genuine integers (bool
            rejected).
        ValueError: if ``p_swap`` is not within ``[0, 1]``, or if the two
            parents have different lengths.
    """
    _validate_rng(rng)
    p_swap = _validate_probability(p_swap, "p_swap")
    if not isinstance(parent_a, (list, tuple)) or not isinstance(parent_b, (list, tuple)):
        raise TypeError(
            "parent_a and parent_b must each be a list or tuple of genuine "
            f"integers; got {type(parent_a).__name__} and {type(parent_b).__name__}"
        )
    if len(parent_a) != len(parent_b):
        raise ValueError(
            "parent_a and parent_b must have the same length, got "
            f"{len(parent_a)} and {len(parent_b)}"
        )
    n = len(parent_a)
    a = _validate_integer_sequence(parent_a, n, "parent_a")
    b = _validate_integer_sequence(parent_b, n, "parent_b")

    child_a: List[int] = [0] * n
    child_b: List[int] = [0] * n
    for i in range(n):
        if rng.random() < p_swap:
            child_a[i], child_b[i] = b[i], a[i]
        else:
            child_a[i], child_b[i] = a[i], b[i]

    return child_a, child_b


def integer_reset_mutation(
    rng: np.random.Generator,
    chromosome: Sequence[int],
    lb: Sequence[float],
    ub: Sequence[float],
    p_mutation: float,
) -> List[int]:
    """Uniform random-reset mutation on an integer-only gene vector: each
    gene is independently replaced, with probability ``p_mutation``, by a
    fresh uniform draw from its own *inclusive* integer range - the exact
    sampling call used by ``optimizer.initialization.random_chromosome``,
    reused here for consistency.

    Args:
        rng: A ``numpy.random.Generator`` instance.
        chromosome: Integer genes to mutate (genuine ``int``/
            ``np.integer`` values, bool rejected). Not modified in place.
        lb: Lower bounds, one per gene. Must be finite and mathematically
            integral (e.g. ``4.0`` is accepted, ``4.5`` is not).
        ub: Upper bounds, one per gene, ``ub[i] >= lb[i]``. Must be
            finite and mathematically integral.
        p_mutation: Per-gene mutation probability, in ``[0, 1]``.

    Returns:
        A new ``list[int]`` of length ``len(lb)``; ``chromosome`` is
        never modified. ``lb[i] == ub[i]`` is supported (the gene is
        simply "reset" to that single allowed value whenever selected).

    Raises:
        TypeError: if ``rng`` is not a ``numpy.random.Generator``, if
            ``p_mutation`` is not a real number (bool rejected), or if
            ``chromosome`` is not a list/tuple of genuine integers (bool
            rejected).
        ValueError: if ``lb``/``ub`` are malformed or not integral, if
            ``p_mutation`` is not within ``[0, 1]``, if ``chromosome`` has
            the wrong length, or if ``chromosome`` has a gene outside its
            declared ``[lb[i], ub[i]]`` bounds (checked before any
            random-number generation - and regardless of ``p_mutation``,
            including ``p_mutation == 0`` - so an invalid input never
            advances ``rng``'s state).
    """
    _validate_rng(rng)
    p_mutation = _validate_probability(p_mutation, "p_mutation")
    lb_arr, ub_arr = _validate_bounds_arrays(lb, ub)
    n = lb_arr.shape[0]
    _validate_integral_bounds(lb_arr, ub_arr, 0, n)
    values = _validate_integer_sequence(chromosome, n, "chromosome")
    _validate_within_bounds(values, lb_arr, ub_arr, "chromosome")

    child = list(values)
    for i in range(n):
        if rng.random() >= p_mutation:
            continue
        low = int(round(lb_arr[i]))
        high = int(round(ub_arr[i]))
        # rng.integers has an exclusive upper bound; +1 makes ub inclusive.
        child[i] = int(rng.integers(low, high + 1))

    return child


# ---------------------------------------------------------------------------
# Chromosome-level convenience wrappers (mixed continuous + integer genes).
# ---------------------------------------------------------------------------


def crossover(
    rng: np.random.Generator,
    parent_a: Sequence[float],
    parent_b: Sequence[float],
    lb: Sequence[float],
    ub: Sequence[float],
    n_int: int,
    *,
    p_crossover: float = 0.9,
    eta_c: float = 15.0,
    p_swap: float = 0.5,
) -> Tuple[list, list]:
    """Full mixed-chromosome crossover (``docs/NSGA2_DESIGN.md`` Section
    3): SBX on the leading continuous genes, uniform crossover on the
    trailing integer genes.

    ``p_crossover`` gates the continuous block only, at the
    individual-pair level (one coin flip decides whether SBX is applied
    to *all* continuous genes for this pair, or none - matching the
    design's "apply crossover with probability ``p_crossover``, else
    offspring = exact parent copies for these genes"). The integer block
    is always uniform-crossed, independent of ``p_crossover``, per the
    design's Section 3.2/Section 9.

    Args:
        rng: A ``numpy.random.Generator`` instance.
        parent_a: First parent chromosome, length ``len(lb)``: the
            leading ``len(lb) - n_int`` genes ``float``, the trailing
            ``n_int`` genes genuine ``int``.
        parent_b: Second parent chromosome, same layout as ``parent_a``.
        lb: Lower bounds, one per decision variable.
        ub: Upper bounds, one per decision variable.
        n_int: Number of trailing integer variables (see
            ``optimizer.initialization.random_chromosome``).
        p_crossover: Probability of applying SBX to the continuous genes
            for this pair, in ``[0, 1]``. Default ``0.9``.
        eta_c: SBX distribution index (see :func:`sbx_crossover`).
            Default ``15.0``.
        p_swap: Per-gene integer swap probability (see
            :func:`uniform_integer_crossover`). Default ``0.5``.

    Returns:
        ``(child_a, child_b)``: two new, full-length chromosomes with the
        same ``float``/``int`` per-gene type split as the inputs.
        Neither input parent is modified.

    Raises:
        TypeError: see :func:`sbx_crossover`/:func:`uniform_integer_crossover`.
        ValueError: see :func:`sbx_crossover`/:func:`uniform_integer_crossover`;
            also raised if either parent's length does not match
            ``len(lb)``, or if either parent has a gene (continuous or
            integer) outside its declared ``[lb[i], ub[i]]`` bounds.
            Both parents' full gene sets are checked before any
            random-number generation - including the ``p_crossover``
            coin flip - so an invalid input never advances ``rng``'s
            state.
    """
    _validate_rng(rng)
    p_crossover = _validate_probability(p_crossover, "p_crossover")
    eta_c = _validate_distribution_index(eta_c, "eta_c")
    p_swap = _validate_probability(p_swap, "p_swap")
    lb_arr, ub_arr, n, n_cont = _validate_mixed_bounds(lb, ub, n_int)
    a_cont, a_int = _validate_chromosome(parent_a, n, n_cont, "parent_a")
    b_cont, b_int = _validate_chromosome(parent_b, n, n_cont, "parent_b")
    _validate_within_bounds(a_cont, lb_arr[:n_cont], ub_arr[:n_cont], "parent_a continuous genes")
    _validate_within_bounds(a_int, lb_arr[n_cont:], ub_arr[n_cont:], "parent_a integer genes")
    _validate_within_bounds(b_cont, lb_arr[:n_cont], ub_arr[:n_cont], "parent_b continuous genes")
    _validate_within_bounds(b_int, lb_arr[n_cont:], ub_arr[n_cont:], "parent_b integer genes")

    if n_cont > 0 and rng.random() < p_crossover:
        child_a_cont, child_b_cont = sbx_crossover(
            rng, a_cont, b_cont, lb_arr[:n_cont], ub_arr[:n_cont], eta_c
        )
    else:
        child_a_cont, child_b_cont = list(a_cont), list(b_cont)

    if n_int > 0:
        child_a_int, child_b_int = uniform_integer_crossover(rng, a_int, b_int, p_swap)
    else:
        child_a_int, child_b_int = [], []

    return child_a_cont + child_a_int, child_b_cont + child_b_int


def mutate(
    rng: np.random.Generator,
    chromosome: Sequence[float],
    lb: Sequence[float],
    ub: Sequence[float],
    n_int: int,
    *,
    p_mutation_cont: float = 0.1,
    p_mutation_int: float = 0.1,
    eta_m: float = 20.0,
) -> list:
    """Full mixed-chromosome mutation (``docs/NSGA2_DESIGN.md`` Section
    3): polynomial mutation on the leading continuous genes, uniform
    random-reset mutation on the trailing integer genes - each applied
    independently with its own per-gene probability.

    Args:
        rng: A ``numpy.random.Generator`` instance.
        chromosome: Chromosome to mutate, length ``len(lb)``: the leading
            ``len(lb) - n_int`` genes ``float``, the trailing ``n_int``
            genes genuine ``int``. Not modified in place.
        lb: Lower bounds, one per decision variable.
        ub: Upper bounds, one per decision variable.
        n_int: Number of trailing integer variables.
        p_mutation_cont: Per-gene mutation probability for continuous
            genes, in ``[0, 1]``. Default ``0.1`` (``docs/NSGA2_DESIGN.md``
            Section 9's "1/L" heuristic, ``L=10``).
        p_mutation_int: Per-gene mutation probability for integer genes,
            in ``[0, 1]``. Default ``0.1``.
        eta_m: Polynomial mutation distribution index (see
            :func:`polynomial_mutation`). Default ``20.0``.

    Returns:
        A new, full-length chromosome with the same ``float``/``int``
        per-gene type split as the input. ``chromosome`` is never
        modified.

    Raises:
        TypeError: see :func:`polynomial_mutation`/:func:`integer_reset_mutation`.
        ValueError: see :func:`polynomial_mutation`/:func:`integer_reset_mutation`;
            also raised if ``chromosome``'s length does not match
            ``len(lb)``, or if ``chromosome`` has a gene (continuous or
            integer) outside its declared ``[lb[i], ub[i]]`` bounds. The
            full chromosome is checked before either sub-operator runs -
            including when both mutation probabilities are 0 - so an
            invalid input never advances ``rng``'s state.
    """
    _validate_rng(rng)
    p_mutation_cont = _validate_probability(p_mutation_cont, "p_mutation_cont")
    p_mutation_int = _validate_probability(p_mutation_int, "p_mutation_int")
    eta_m = _validate_distribution_index(eta_m, "eta_m")
    lb_arr, ub_arr, n, n_cont = _validate_mixed_bounds(lb, ub, n_int)
    cont, integer = _validate_chromosome(chromosome, n, n_cont, "chromosome")
    _validate_within_bounds(cont, lb_arr[:n_cont], ub_arr[:n_cont], "chromosome continuous genes")
    _validate_within_bounds(integer, lb_arr[n_cont:], ub_arr[n_cont:], "chromosome integer genes")

    if n_cont > 0:
        mutated_cont = polynomial_mutation(
            rng, cont, lb_arr[:n_cont], ub_arr[:n_cont], eta_m, p_mutation_cont
        )
    else:
        mutated_cont = []

    if n_int > 0:
        mutated_int = integer_reset_mutation(
            rng, integer, lb_arr[n_cont:], ub_arr[n_cont:], p_mutation_int
        )
    else:
        mutated_int = []

    return mutated_cont + mutated_int
