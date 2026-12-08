"""Compatibility-aware rover operators for the ESA SpOC2 constellations
problem.

Motivation (measured, see ``docs/ROVER_OPTIMIZATION.md``): the rover
separation constraint ``c1`` accounts for roughly 95-96% of all infeasible
evaluations in the recorded Random Search and NSGA-II runs. Because ``c1``
is a function of the four rover genes alone - while both objectives depend
on all twenty - it can be evaluated for free from a precomputed
compatibility matrix. Every ``c1`` violation is therefore an avoidable
wasted evaluator call, not an unexplored region.

These operators **do not change the official chromosome representation**:
rover genes remain four independent integers in ``[0, 99]``, repeats remain
representable, and no new constraint is introduced. They only steer *which*
valid values are chosen, using the evaluator's own threshold and its own
distance convention (``optimizer.rover_geometry``).

Duplicate handling falls out of the data structure rather than being a
special case: ``compatibility_matrix`` sets the diagonal to ``False``, so a
rover is never "compatible with itself" and can never be selected twice by
these operators - which matches the evaluator, where a repeated index
yields zero separation and thus guaranteed infeasibility.

Like the other ``optimizer/*`` modules, nothing here imports the evaluator.
"""
from __future__ import annotations

import math
from typing import Any, List, Optional, Sequence

import numpy as np

from optimizer.rover_geometry import is_compatible_set

_NUMERIC_TYPES = (int, float, np.integer, np.floating)


def _validate_rng(rng: Any) -> None:
    if not isinstance(rng, np.random.Generator):
        raise TypeError(
            "rng must be a numpy.random.Generator instance "
            f"(e.g. np.random.default_rng(seed)); got {type(rng).__name__}"
        )


def _validate_compatible(compatible: Any) -> np.ndarray:
    if not isinstance(compatible, np.ndarray) or compatible.ndim != 2:
        raise TypeError("compatible must be a 2-D numpy array")
    if compatible.shape[0] != compatible.shape[1]:
        raise ValueError("compatible must be square")
    if compatible.dtype != bool:
        raise TypeError(f"compatible must be a boolean array; got dtype {compatible.dtype}")
    if compatible.shape[0] == 0:
        raise ValueError("compatible must not be empty")
    return compatible


def _validate_indices(indices: Any, n_rovers: int) -> List[int]:
    if not isinstance(indices, (list, tuple, np.ndarray)):
        raise TypeError(
            f"indices must be a list, tuple or ndarray; got {type(indices).__name__}"
        )
    items = list(indices)
    if len(items) == 0:
        raise ValueError("indices must not be empty")
    out: List[int] = []
    for i, v in enumerate(items):
        if isinstance(v, bool) or not isinstance(v, (int, np.integer)):
            raise TypeError(
                f"indices[{i}] must be a genuine integer (bool is not "
                f"accepted); got {type(v).__name__}"
            )
        v = int(v)
        if not (0 <= v < n_rovers):
            raise ValueError(f"indices[{i}] = {v} is out of range for {n_rovers} rovers")
        out.append(v)
    return out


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


def _validate_count(value: Any, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)):
        raise TypeError(
            f"{name} must be a genuine integer (bool is not accepted); got "
            f"{type(value).__name__}"
        )
    value = int(value)
    if value <= 0:
        raise ValueError(f"{name} must be positive, got {value}")
    return value


def _candidates(compatible: np.ndarray, kept: Sequence[int]) -> np.ndarray:
    """Rover indices compatible with every member of ``kept``.

    With ``kept`` empty every rover qualifies. Because the compatibility
    diagonal is False, members of ``kept`` are automatically excluded, so
    duplicates cannot be produced.
    """
    if len(kept) == 0:
        return np.arange(compatible.shape[0])
    mask = compatible[:, list(kept)].all(axis=1)
    return np.nonzero(mask)[0]


def random_compatible_set(
    rng: np.random.Generator,
    compatible: np.ndarray,
    k: int,
    max_restarts: int = 16,
) -> Optional[List[int]]:
    """Draw ``k`` mutually compatible rover indices uniformly at random.

    Builds the set greedily, at each step sampling uniformly among the
    rovers compatible with everything chosen so far. This is *not* a
    uniform distribution over all valid k-cliques - it is a cheap,
    diversity-preserving sampler, which is what an initial population
    needs. Enumerating all 2.5 million valid 4-cliques would be both
    unnecessary and slow.

    Args:
        rng: a ``numpy.random.Generator``.
        compatible: boolean compatibility matrix with a ``False`` diagonal
            (see ``optimizer.rover_geometry.compatibility_matrix``).
        k: how many mutually compatible rovers to draw.
        max_restarts: how many times to retry if a greedy pass dead-ends.

    Returns:
        A list of ``k`` genuine ``int`` indices, mutually compatible, or
        ``None`` if no set could be built within ``max_restarts``.
    """
    _validate_rng(rng)
    compatible = _validate_compatible(compatible)
    k = _validate_count(k, "k")
    max_restarts = _validate_count(max_restarts, "max_restarts")
    if k > compatible.shape[0]:
        raise ValueError(
            f"k ({k}) cannot exceed the number of rovers ({compatible.shape[0]})"
        )

    for _ in range(max_restarts):
        kept: List[int] = []
        for _ in range(k):
            cands = _candidates(compatible, kept)
            if cands.size == 0:
                break
            kept.append(int(cands[rng.integers(0, cands.size)]))
        if len(kept) == k:
            return kept
    return None


def repair_rover_indices(
    rng: np.random.Generator,
    indices: Sequence[int],
    compatible: np.ndarray,
    max_restarts: int = 8,
) -> Optional[List[int]]:
    """Make a set of rover indices satisfy the rover separation constraint,
    changing as little as possible.

    An already-compatible set is returned unchanged and **consumes no
    randomness**, so repair is free for candidates that need none.

    Otherwise: slots are visited in a random order; each original index is
    kept if it is compatible with everything kept so far, and the remaining
    slots are refilled by uniform sampling among valid candidates. Random
    slot ordering avoids a positional bias toward keeping earlier genes,
    which would otherwise erode diversity in the rover tail.

    Args:
        rng: a ``numpy.random.Generator``.
        indices: the rover genes to repair. Not modified.
        compatible: boolean compatibility matrix (``False`` diagonal).
        max_restarts: retries before giving up.

    Returns:
        A new list of genuine ``int`` indices of the same length, mutually
        compatible, or ``None`` if repair failed (the caller should then
        fall back to leaving the candidate unrepaired rather than
        fabricating one).
    """
    _validate_rng(rng)
    compatible = _validate_compatible(compatible)
    idx = _validate_indices(indices, compatible.shape[0])
    max_restarts = _validate_count(max_restarts, "max_restarts")

    if is_compatible_set(compatible, idx):
        return list(idx)

    k = len(idx)
    for _ in range(max_restarts):
        order = [int(s) for s in rng.permutation(k)]
        kept: List[int] = []
        result: List[Optional[int]] = [None] * k

        for slot in order:
            candidate = idx[slot]
            if len(kept) == 0 or bool(compatible[candidate, kept].all()):
                result[slot] = candidate
                kept.append(candidate)

        failed = False
        for slot in order:
            if result[slot] is None:
                cands = _candidates(compatible, kept)
                if cands.size == 0:
                    failed = True
                    break
                pick = int(cands[rng.integers(0, cands.size)])
                result[slot] = pick
                kept.append(pick)

        if not failed:
            return [int(v) for v in result]

    return None


def rover_aware_mutation(
    rng: np.random.Generator,
    indices: Sequence[int],
    compatible: np.ndarray,
    p_mutation: float,
) -> List[int]:
    """Per-gene rover mutation that preserves compatibility.

    Each rover gene is independently selected with probability
    ``p_mutation``; a selected gene is replaced by a uniform draw among the
    rovers compatible with **all the other** rover genes. If no such
    replacement exists, the gene is left unchanged rather than forcing an
    invalid value.

    Applied to an already-compatible set this keeps it compatible. Applied
    to an incompatible set it improves but does not guarantee compatibility
    - combine it with :func:`repair_rover_indices` when a guarantee is
    wanted.

    This is the compatibility-aware counterpart to
    ``optimizer.nsga2_operators.integer_reset_mutation``, which resamples
    uniformly from the whole ``[0, 99]`` range and therefore produces an
    infeasible rover set roughly 40% of the time.

    Returns:
        A new list of genuine ``int`` indices; ``indices`` is never
        modified.
    """
    _validate_rng(rng)
    compatible = _validate_compatible(compatible)
    idx = _validate_indices(indices, compatible.shape[0])
    p_mutation = _validate_probability(p_mutation, "p_mutation")

    out = list(idx)
    for slot in range(len(out)):
        if rng.random() >= p_mutation:
            continue
        others = [out[j] for j in range(len(out)) if j != slot]
        cands = _candidates(compatible, others)
        if cands.size == 0:
            continue
        out[slot] = int(cands[rng.integers(0, cands.size)])
    return out
