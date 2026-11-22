"""Pareto archive for the ESA SpOC2 constellations problem.

This module contains only pure data-structure logic. It has no dependency
on, and does not import or instantiate, the official evaluator
(``evaluator.constellations_udp``) - it only ever consumes already-computed
``(f1, f2, c1, c2)`` values handed to it by the caller (a future
``experiments/baseline.py``).

Convention (matching the official UDP exactly, see
``docs/PROBLEM_ANALYSIS.md``): ``f1``/``f2`` are objectives to minimize,
``c1``/``c2`` are inequality constraints, and a candidate is feasible iff
``c1 <= 0 and c2 <= 0``.
"""
from __future__ import annotations

import math
from typing import Any, List, NamedTuple, Sequence, Tuple

import numpy as np

_NUMERIC_TYPES = (int, float, np.integer, np.floating)


class ArchiveEntry(NamedTuple):
    """One retained solution: its chromosome snapshot and evaluation."""

    chromosome: tuple
    f1: float
    f2: float
    c1: float
    c2: float

    @property
    def objectives(self) -> Tuple[float, float]:
        return (self.f1, self.f2)


def dominates(a: Tuple[float, float], b: Tuple[float, float]) -> bool:
    """Standard Pareto dominance for two minimization objectives.

    ``a`` dominates ``b`` iff ``a`` is no worse than ``b`` in both
    objectives and strictly better in at least one.
    """
    return a[0] <= b[0] and a[1] <= b[1] and (a[0] < b[0] or a[1] < b[1])


def is_feasible(c1: float, c2: float) -> bool:
    """True iff both inequality constraints are satisfied (``<= 0``)."""
    return c1 <= 0.0 and c2 <= 0.0


def _validate_scalar(value: Any, name: str) -> float:
    """Validate that ``value`` is a real number, not a bool. Does not check
    finiteness - that is checked separately (see try_insert's step order).
    """
    if isinstance(value, bool) or not isinstance(value, _NUMERIC_TYPES):
        raise TypeError(
            f"{name} must be a real number (bool is not accepted); got "
            f"{type(value).__name__}"
        )
    return float(value)


def _validate_chromosome(chromosome: Any) -> tuple:
    """Validate that ``chromosome`` is a non-empty ``list`` or ``tuple`` of
    finite, non-bool numeric values, and return it as an immutable tuple
    snapshot (original per-gene types, e.g. int vs float, are preserved).

    Only ``list`` and ``tuple`` are accepted. A chromosome has a fixed
    variable order (see ``docs/PROBLEM_ANALYSIS.md``), so unordered
    containers (``set``/``frozenset``/``dict``) and one-shot/arbitrary
    iterables (generators, etc.) are rejected outright, even if their
    elements would otherwise be valid numeric genes - accepting them could
    silently produce a scrambled or non-reproducible decision vector.
    """
    if not isinstance(chromosome, (list, tuple)):
        raise TypeError(
            "chromosome must be a list or tuple (an ordered sequence) of "
            f"numbers; got {type(chromosome).__name__}"
        )

    genes = list(chromosome)

    if len(genes) == 0:
        raise ValueError("chromosome must not be empty")

    for i, gene in enumerate(genes):
        if isinstance(gene, bool) or not isinstance(gene, _NUMERIC_TYPES):
            raise TypeError(
                f"chromosome element {i} must be a real number (bool is "
                f"not accepted); got {type(gene).__name__}"
            )
        if not math.isfinite(float(gene)):
            raise ValueError(
                f"chromosome element {i} must be finite, got {gene!r}"
            )

    return tuple(genes)


class ParetoArchive:
    """Archive of feasible, mutually non-dominated solutions.

    Deduplication policy: a candidate whose ``(f1, f2)`` pair exactly
    matches an already-retained entry is rejected and the first-inserted
    representative is kept unchanged (see ``docs`` discussion in Module 2's
    design proposal).
    """

    def __init__(self) -> None:
        self._entries: List[ArchiveEntry] = []

    def try_insert(
        self,
        chromosome: Sequence[float],
        f1: float,
        f2: float,
        c1: float,
        c2: float,
    ) -> bool:
        """Attempt to insert one evaluated candidate.

        Args:
            chromosome: the decision vector that produced these values; a
                non-empty sequence of finite, non-bool numeric genes.
            f1: first objective (minimize).
            f2: second objective (minimize).
            c1: first inequality constraint (feasible iff ``<= 0``).
            c2: second inequality constraint (feasible iff ``<= 0``).

        Returns:
            True if the candidate was accepted and stored. False if it was
            rejected for any of the following *normal, non-error* reasons:
            infeasible (``c1 > 0`` or ``c2 > 0``), an exact ``(f1, f2)``
            duplicate of an existing entry, or dominated by an existing
            entry. On any False return, the archive is left completely
            unchanged.

        Raises:
            TypeError: if ``chromosome`` is not an iterable sequence of
                real numbers, or if any of ``f1``/``f2``/``c1``/``c2`` is
                not a real number (``bool`` values are rejected).
            ValueError: if ``chromosome`` is empty or contains a
                non-finite gene, or if any of ``f1``/``f2``/``c1``/``c2``
                is NaN or infinite. No archive mutation occurs in this
                case either.
        """
        # Step 1: validate candidate inputs (types, chromosome structure).
        chromosome_tuple = _validate_chromosome(chromosome)
        f1 = _validate_scalar(f1, "f1")
        f2 = _validate_scalar(f2, "f2")
        c1 = _validate_scalar(c1, "c1")
        c2 = _validate_scalar(c2, "c2")

        # Step 2: reject non-finite objective or constraint values.
        for name, value in (("f1", f1), ("f2", f2), ("c1", c1), ("c2", c2)):
            if not math.isfinite(value):
                raise ValueError(f"{name} must be finite, got {value!r}")

        # Step 3: reject infeasible candidates.
        if not is_feasible(c1, c2):
            return False

        candidate = (f1, f2)

        # Step 4: reject exact duplicate (f1, f2) pairs (first wins).
        for entry in self._entries:
            if entry.objectives == candidate:
                return False

        # Step 5: reject a candidate dominated by any existing entry.
        for entry in self._entries:
            if dominates(entry.objectives, candidate):
                return False

        # Step 6: remove all existing entries dominated by the candidate.
        self._entries = [
            entry for entry in self._entries if not dominates(candidate, entry.objectives)
        ]

        # Step 7: store the new immutable entry.
        self._entries.append(ArchiveEntry(chromosome_tuple, f1, f2, c1, c2))

        # Step 8: accepted.
        return True

    @property
    def entries(self) -> Tuple[ArchiveEntry, ...]:
        """Read-only snapshot of all currently retained entries."""
        return tuple(self._entries)

    def objective_points(self) -> List[Tuple[float, float]]:
        """``[(f1, f2), ...]`` for every retained entry, in insertion
        order. Intended for direct use by the upcoming hypervolume/metrics
        module (the official evaluator's ``combine_scores`` consumes
        exactly this shape)."""
        return [entry.objectives for entry in self._entries]

    def __len__(self) -> int:
        return len(self._entries)
