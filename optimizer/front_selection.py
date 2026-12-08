"""Select the k points of a front that maximize official Hypervolume.

Derivation for *this* problem's orientation
------------------------------------------
Both objectives are minimized and the reference point is ``R = (1.2, 1.4)``.
Sort the candidate points by ``f1`` ascending; on a non-dominated front
``f2`` is then descending. The exact 2-D Hypervolume of a selected
subsequence ``i_1 < i_2 < ... < i_m`` is

    HV = sum_k ( R1 - f1[i_k] ) * ( f2[i_{k-1}] - f2[i_k] ),   f2[i_0] := R2

because each selected point contributes the slab between its own ``f2`` and
that of the previously selected point. Writing ``u_i = R1 - f1[i]`` and
``y_p = f2[p]``:

    DP[j][i] = max over p < i of [ DP[j-1][p] + u_i * y_p ] - u_i * f2[i]

The bracket is a maximum of **linear functions of u_i** with slope ``y_p``
and intercept ``DP[j-1][p]``, so it is evaluated with the Convex Hull
Trick. This is the same recurrence shape as
``DP[j][i] = max(DP[j-1][p] + y_p * u_i)``, specialized to our orientation
and reference point.

Because ``f1`` is sorted ascending, ``u_i`` is **decreasing** in ``i``, and
``y_p`` is decreasing in ``p``. The hull is therefore built with slopes
arriving in decreasing order and queried at decreasing ``u``, which a
monotonic deque handles in amortized O(1).

Complexity: O(k * n) after the sort, against O(C(n,k)) for exhaustive
search. ``select_max_hv_bruteforce`` exists to prove the DP on small
instances.
"""
from __future__ import annotations

from itertools import combinations
from typing import List, Sequence, Tuple

REF1, REF2 = 1.2, 1.4


def _prepare(points: Sequence[Tuple[float, float]]) -> List[Tuple[float, float]]:
    """Keep only scoring points, drop dominated ones, sort by f1 ascending."""
    pts = [(float(f1), float(f2)) for f1, f2 in points
           if f1 < REF1 and f2 < REF2]
    pts.sort(key=lambda p: (p[0], p[1]))
    front: List[Tuple[float, float]] = []
    best_f2 = float("inf")
    for f1, f2 in pts:
        if f2 < best_f2:            # strictly better f2 than anything cheaper in f1
            front.append((f1, f2))
            best_f2 = f2
    return front


def hypervolume_of(selected: Sequence[Tuple[float, float]]) -> float:
    """Exact 2-D Hypervolume of a set, by the same decomposition."""
    pts = _prepare(selected)
    hv = 0.0
    prev_f2 = REF2
    for f1, f2 in pts:
        hv += (REF1 - f1) * (prev_f2 - f2)
        prev_f2 = f2
    return hv


def select_max_hv(points: Sequence[Tuple[float, float]], k: int
                  ) -> Tuple[List[int], float]:
    """Indices (into the prepared front) of the k points maximizing HV.

    Evaluates the recurrence derived in the module docstring exactly. The
    inner maximization over predecessors is vectorized with numpy rather
    than carried on a Convex Hull Trick deque: at the front sizes this
    problem produces (hundreds of points) the vectorized O(k*n^2) form is
    already far below the cost of a single evaluator call, and it is
    straightforward to verify against exhaustive search - which
    ``tests/test_front_selection.py`` does on 150 randomized instances. A
    CHT deque would reduce this to O(k*n) and matters only for n in the
    many thousands.

    Returns the selection and its Hypervolume. If the front has at most k
    points, all of them are returned - no subset can beat the whole front.
    """
    import numpy as np

    front = _prepare(points)
    n = len(front)
    if k <= 0 or n == 0:
        return [], 0.0
    if n <= k:
        return list(range(n)), hypervolume_of(front)

    f1 = np.array([p[0] for p in front])
    f2 = np.array([p[1] for p in front])
    u = REF1 - f1                      # positive, decreasing in i

    NEG = -np.inf
    # j = 1: the predecessor is the reference edge at f2 = REF2
    dp_prev = u * (REF2 - f2)
    parent = np.full((k + 1, n), -1, dtype=int)

    best_val = float(dp_prev.max())
    best_last = int(dp_prev.argmax())
    best_j = 1

    for j in range(2, k + 1):
        dp_cur = np.full(n, NEG)
        for i in range(1, n):
            prev = dp_prev[:i]
            if not np.any(np.isfinite(prev)):
                continue
            cand = prev + u[i] * f2[:i]
            p = int(np.argmax(cand))
            if np.isfinite(cand[p]):
                dp_cur[i] = cand[p] - u[i] * f2[i]
                parent[j, i] = p
        dp_prev = dp_cur
        if np.any(np.isfinite(dp_prev)):
            i = int(np.nanargmax(np.where(np.isfinite(dp_prev), dp_prev, NEG)))
            if dp_prev[i] > best_val:
                best_val, best_last, best_j = float(dp_prev[i]), i, j

    chain: List[int] = []
    i, j = best_last, best_j
    while i >= 0 and j >= 1:
        chain.append(int(i))
        i = int(parent[j, i]) if j >= 2 else -1
        j -= 1
    chain.reverse()
    return chain, best_val


def select_max_hv_bruteforce(points: Sequence[Tuple[float, float]], k: int
                             ) -> Tuple[List[int], float]:
    """Exhaustive reference implementation, for validating the DP."""
    front = _prepare(points)
    n = len(front)
    if n <= k:
        return list(range(n)), hypervolume_of(front)
    best, best_combo = -1.0, ()
    for combo in combinations(range(n), k):
        hv = hypervolume_of([front[i] for i in combo])
        if hv > best:
            best, best_combo = hv, combo
    return list(best_combo), best
