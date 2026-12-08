"""Phase-resolved refinement of the semi-major axes.

The observation (adapted from colleague repository A, `phase_search_v13.py`)
-------------------------------------------------------------------------
`f1` is sampled at only 10 epochs, one per year. A very small change in the
semi-major axis `a` leaves the orbit's shape untouched but changes the mean
motion, so by epoch k each satellite has drifted along-track by roughly
`k * u`, where `u` is the drift per epoch interval. For a fixed coarse
geometry (S, P, F, e, i, w) the fine choice of `a1`, `a2` is therefore a
two-dimensional lottery over along-track phases, periodic with period
`2*pi/S` in each walker.

Why our search could not exploit it
-----------------------------------
The phase is an extremely high-frequency function of `a`. One full phase
period corresponds to a change in `a` of order 1e-6 Earth radii, while our
Gaussian mutation used a step of `sigma * (ub - lb)` with sigma no smaller
than 1e-3, i.e. about 7e-4 - some three orders of magnitude too coarse.
Every mutation of `a` therefore landed on an effectively random phase.
Scanning the phase directly, at its own scale, turns that lottery into a
search.

Crucially `a` does not appear in `f2 = (eta1*N1 + eta2*N2)/100000`, so every
improvement found here is a pure Hypervolume gain: the point keeps its
exact `f2` and its slab simply gets taller.
"""
from __future__ import annotations

import math
from typing import List, Optional, Sequence, Tuple

import numpy as np

A1_I, A2_I = 0, 5
S1_I, S2_I = 10, 13


def mean_motion(a: float, mu: float, radius: float) -> float:
    """Mean motion for a semi-major axis given in units of planet radii."""
    return math.sqrt(mu / (a ** 3) / (radius ** 3))


def da_for_phase(a: float, u: float, period: float, mu: float,
                 radius: float, dt: float) -> float:
    """Change in `a` producing an along-track drift of `u` per epoch step.

    Inverts the mean-motion relation: a satellite whose mean motion changes
    from `n` to `n + u/dt` accumulates `u` radians of extra along-track
    angle in one epoch interval. Wrapped to +-period/2 so the smallest
    equivalent change is always used.
    """
    u = (u + period / 2.0) % period - period / 2.0
    n = mean_motion(a, mu, radius)
    return a * (n / (n + u / dt)) ** (2.0 / 3.0) - a


def phase_periods(x: Sequence[float]) -> Tuple[float, float]:
    """Along-track phase period of each walker: 2*pi / S."""
    s1 = max(int(x[S1_I]), 1)
    s2 = max(int(x[S2_I]), 1)
    return 2.0 * math.pi / s1, 2.0 * math.pi / s2


def epoch_interval(udp) -> float:
    """Seconds between consecutive epochs on the evaluator's own grid."""
    jds = np.asarray(udp.jds)
    return float((jds[1] - jds[0]) * 24.0 * 3600.0)


def phase_candidates(x: Sequence[float], grid: int, udp,
                     mu: float, radius: float) -> List[Tuple[float, float, float, float]]:
    """`(a1, a2, u1, u2)` for a `grid x grid` lattice of phase offsets."""
    p1, p2 = phase_periods(x)
    dt = epoch_interval(udp)
    out = []
    for i in range(grid):
        u1 = p1 * i / grid
        d1 = da_for_phase(float(x[A1_I]), u1, p1, mu, radius, dt)
        for j in range(grid):
            u2 = p2 * j / grid
            d2 = da_for_phase(float(x[A2_I]), u2, p2, mu, radius, dt)
            out.append((float(x[A1_I]) + d1, float(x[A2_I]) + d2, u1, u2))
    return out


def refine_phase(udp, x: Sequence[float], compatible: np.ndarray,
                 grid: int = 12, lb=None, ub=None,
                 polish_rounds: int = 2) -> Optional[Tuple[list, float, float]]:
    """Best phase for this geometry. Returns `(chromosome, f1, c2)`.

    `f2` is untouched by construction, so only `f1` can move. Each candidate
    is evaluated exactly with the validated rover cost model, which also
    re-solves the optimal rover set - the optimum depends on the geometry
    and so on the phase.
    """
    from optimizer.rover_f1 import RoverCostModel, optimal_rover_set

    if lb is None or ub is None:
        lb, ub = udp.get_bounds()
    k_rov = int(udp.n_rovers)

    def evaluate(a1: float, a2: float) -> Optional[Tuple[list, float, float]]:
        if not (lb[A1_I] <= a1 <= ub[A1_I] and lb[A2_I] <= a2 <= ub[A2_I]):
            return None
        y = list(x)
        y[A1_I], y[A2_I] = float(a1), float(a2)
        try:
            model = RoverCostModel(udp, y)
        except Exception:
            return None
        try:
            best, _ = optimal_rover_set(model.cost_vector(), compatible, k_rov)
        except ValueError:
            return None
        y[-k_rov:] = [int(r) for r in best]
        return y, model.f1_of_set(best), model.c2_of_set(best)

    best: Optional[Tuple[list, float, float]] = None
    for a1, a2, _, _ in phase_candidates(x, grid, udp, _MU(udp), _RADIUS(udp)):
        got = evaluate(a1, a2)
        if got is None:
            continue
        if got[2] > 0.0:
            continue
        if best is None or got[1] < best[1]:
            best = got

    # local polish at half the lattice spacing, twice
    if best is not None and polish_rounds > 0:
        p1, p2 = phase_periods(x)
        dt = epoch_interval(udp)
        step1, step2 = p1 / grid / 2.0, p2 / grid / 2.0
        cur = best
        for _ in range(polish_rounds):
            improved = False
            a1c, a2c = cur[0][A1_I], cur[0][A2_I]
            for d1, d2 in ((step1, 0.0), (-step1, 0.0), (0.0, step2), (0.0, -step2),
                           (step1, step2), (-step1, -step2),
                           (step1, -step2), (-step1, step2)):
                na1 = a1c + da_for_phase(a1c, d1, p1, _MU(udp), _RADIUS(udp), dt)
                na2 = a2c + da_for_phase(a2c, d2, p2, _MU(udp), _RADIUS(udp), dt)
                got = evaluate(na1, na2)
                if got is None or got[2] > 0.0:
                    continue
                if got[1] < cur[1]:
                    cur, improved = got, True
            step1 /= 2.0
            step2 /= 2.0
            if not improved:
                break
        best = cur
    return best


def _MU(udp) -> float:
    import pykep as pk
    return pk.MU_EARTH


def _RADIUS(udp) -> float:
    import pykep as pk
    return pk.EARTH_RADIUS
