"""Cached geometry with eta applied at query time: one build, a whole curve.

The structural fact
-------------------
`eta1` and `eta2` do not affect satellite positions, do not affect which
links exist, and do not affect either constraint. In `qkd_metric` they
enter only as an additive term on every edge:

    w = -log(eta_j) + 2*log(d)        [+ zenith term, for a rover link]

So for one geometry (every gene except `eta1`, `eta2`) the expensive part -
SGP4 propagation, line-of-sight, distances, zenith terms - can be computed
**once**, and each (eta1, eta2) pair then costs only a reweight plus
Dijkstra. One expensive evaluation yields an entire curve of Pareto points
instead of a single one.

Two consequences that matter for the constraints:

* `c2` is built from the minimum link distance, which is pure geometry, so
  it is computed once and is **identical for every eta**.
* `c1` depends only on the rover indices.

The optimal rover set *does* depend on eta, because the edge weights do, so
the exact branch-and-bound from `optimizer.rover_f1` is re-run per eta - it
costs about 10 ms and keeps every curve point rover-optimal.

This module adds a capability; it changes no existing behaviour and no
evaluator code.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

from optimizer.rover_f1 import NO_PATH_PENALTY, F1_NORM, optimal_rover_set

NO_EDGE, USES_ETA1, USES_ETA2 = 0, 1, 2


class GeometryCache:
    """Everything about one geometry that does not depend on eta.

    Attributes:
        ok: False when the walkers cannot be propagated.
        d_min: minimum link distance over existing edges, over all epochs.
            `c2 = _min_sat_dist - d_min`, constant in eta.
    """

    def __init__(self, udp, chromosome: Sequence[float]):
        self.udp = udp
        self.x = list(chromosome)
        self.ok = True
        self.n_epochs = int(udp.n_epochs)
        self.n_motherships = int(udp.n_motherships)
        self.k_rov = int(udp.n_rovers)
        self.N1 = int(self.x[10]) * int(self.x[11])

        try:
            w1, w2 = udp.construct_walkers(self.x)
            e1, pos_w1, _ = w1.sgp4(udp.jds, udp.frs)
            e2, pos_w2, _ = w2.sgp4(udp.jds, udp.frs)
            if not (np.all(e1 == 0) and np.all(e2 == 0)):
                self.ok = False
                return
        except Exception:
            self.ok = False
            return

        sat_pos = np.concatenate((pos_w1, pos_w2, udp.pos_m))
        self.M = sat_pos.shape[0]
        self.N = self.M + self.k_rov
        self.n_cand = len(udp.lambdas)

        rover_pos = self._rover_positions(np.asarray(udp.lambdas),
                                          np.asarray(udp.phis))

        E = self.n_epochs - 1
        self._D2 = np.zeros((E, self.M, self.M))
        self._K = np.zeros((E, self.M, self.M), dtype=np.int8)
        self._rD2 = np.zeros((E, self.n_cand, self.M))
        self._rZ = np.zeros((E, self.n_cand, self.M))
        self._rK = np.zeros((E, self.n_cand, self.M), dtype=np.int8)
        self.d_min = np.inf
        self._rover_dmin = np.full(self.n_cand, np.inf)

        for ep in range(1, self.n_epochs):
            e = ep - 1
            self._sat_block(e, sat_pos[:, ep, :])
            self._rover_block(e, sat_pos[:, ep, :], rover_pos[:, ep, :])

    # ---- geometry, computed once --------------------------------------
    def _rover_positions(self, lam: np.ndarray, phi: np.ndarray) -> np.ndarray:
        udp = self.udp
        pos = np.zeros((len(lam), udp.jds.shape[0], 3))
        t_range = (udp.jds - udp.jds[0]) * 24 * 3600
        for i, t in enumerate(t_range):
            pos[:, i, 0] = udp.R_p * np.cos(lam) * np.cos(phi + udp.w_p * t)
            pos[:, i, 1] = udp.R_p * np.cos(lam) * np.sin(phi + udp.w_p * t)
            pos[:, i, 2] = udp.R_p * np.sin(lam)
        return pos

    def _sat_block(self, e: int, P: np.ndarray) -> None:
        nrm = np.linalg.norm(P, axis=1)
        diff = P[None, :, :] - P[:, None, :]
        D = np.linalg.norm(diff, axis=2)
        np.fill_diagonal(D, 1.0)
        cz = np.einsum("ijk,ik->ij", diff, P) / (D * nrm[:, None])
        h1 = np.einsum("ijk,ik->ij", diff / D[:, :, None], P)
        arg = nrm[:, None] ** 2 - h1 ** 2
        los = np.where(arg > 1e-6, np.sqrt(np.maximum(arg, 0.0)), 0.0)
        exists = (los >= self.udp.LOS) | (cz > 0)
        tri = np.tril(np.ones_like(D, dtype=bool), -1)
        live = exists & tri
        if np.any(live):
            self.d_min = min(self.d_min, float(np.min(D[live])))
        with np.errstate(divide="ignore"):
            d2 = 2.0 * np.log(D)
        k = np.where(np.arange(self.M) < self.N1, USES_ETA1, USES_ETA2)
        K = np.where(exists, k[None, :], NO_EDGE).astype(np.int8)
        K = np.tril(K, -1)
        d2 = np.where(exists, d2, 0.0)
        d2 = np.tril(d2, -1)
        # mirror: the evaluator writes the lower triangle then copies it,
        # and eta is taken from the *smaller* index, so the mirrored half
        # must carry the same class as the lower triangle
        self._D2[e] = d2 + d2.T
        self._K[e] = K + K.T

    def _rover_block(self, e: int, P: np.ndarray, R: np.ndarray) -> None:
        nrmP = np.linalg.norm(P, axis=1)
        k_sat = np.where(np.arange(self.M) < self.N1, USES_ETA1, USES_ETA2)
        for c in range(self.n_cand):
            r = R[c]
            diff = P - r
            d = np.linalg.norm(diff, axis=1)
            nr = np.linalg.norm(r)
            with np.errstate(invalid="ignore", divide="ignore"):
                cz = np.where(d < 1e-6, 0.0, (diff @ r) / (d * nr))
                u = diff / np.where(d[:, None] < 1e-6, 1.0, d[:, None])
                h1 = u @ r
                arg = nr ** 2 - h1 ** 2
                los = np.where(d < 1e-6, nr,
                               np.where(arg > 1e-6, np.sqrt(np.maximum(arg, 0.0)), 0.0))
            geom = (los >= self.udp.LOS) | (cz > 0)
            if np.any(geom):
                self._rover_dmin[c] = min(self._rover_dmin[c], float(np.min(d[geom])))
            # a rover link with cos_z below eps_z gets weight 0, i.e. no edge
            live = geom & (cz >= self.udp.eps_z)
            with np.errstate(divide="ignore", invalid="ignore"):
                z = 1.0 / np.sin(np.pi / 2 - np.arccos(np.clip(cz, -1.0, 1.0)))
                d2 = 2.0 * np.log(d)
            self._rD2[e, c] = np.where(live, d2, 0.0)
            self._rZ[e, c] = np.where(live, z, 0.0)
            self._rK[e, c] = np.where(live, k_sat, NO_EDGE).astype(np.int8)

    # ---- eta applied at query time -------------------------------------
    def c2_of(self, rovers: Sequence[int]) -> float:
        d = self.d_min
        for r in rovers:
            d = min(d, float(self._rover_dmin[int(r)]))
        return float(self.udp._min_sat_dist) - d

    def rover_costs(self, eta1: float, eta2: float) -> np.ndarray:
        """`sum_ep sum_m d(m, rover)` for all 100 candidates, at this eta."""
        le = np.array([0.0, np.log(eta1), np.log(eta2)])
        costs = np.zeros(self.n_cand)
        for e in range(self.n_epochs - 1):
            K = self._K[e]
            W = np.where(K == NO_EDGE, 0.0, -le[K] + self._D2[e])
            W = np.where((K != NO_EDGE) & (W < 0), 1e3, W)
            W = np.where(K == NO_EDGE, 0.0, W)
            src = [self.M - self.n_motherships + k for k in range(self.n_motherships)]
            field = dijkstra(csr_matrix(W), directed=False, indices=src)

            rK = self._rK[e]
            rW = np.where(rK == NO_EDGE, 0.0, -le[rK] + self._rD2[e])
            rW = np.where((rK != NO_EDGE) & (rW < 0), 1e3, rW)
            rW = rW + np.where(rK == NO_EDGE, 0.0, self._rZ[e])
            for c in range(self.n_cand):
                mask = rK[c] != NO_EDGE
                if not np.any(mask):
                    costs[c] += NO_PATH_PENALTY * self.n_motherships
                    continue
                tot = field[:, mask] + rW[c][mask][None, :]
                best = np.min(tot, axis=1)
                bad = ~np.isfinite(best)
                costs[c] += float(np.sum(np.where(bad, NO_PATH_PENALTY, best)))
        return costs

    def f1_from_costs(self, costs: np.ndarray, rovers: Sequence[int]) -> float:
        total = float(sum(costs[int(r)] for r in rovers))
        return (total / (self.n_epochs - 1) / self.n_motherships
                / self.k_rov / F1_NORM)

    def evaluate_eta(self, eta1: float, eta2: float, compatible: np.ndarray
                     ) -> Optional[Tuple[list, float, float, float]]:
        """Chromosome, f1, f2, c2 at this eta, with exactly optimal rovers."""
        costs = self.rover_costs(eta1, eta2)
        try:
            best, _ = optimal_rover_set(costs, compatible, self.k_rov)
        except ValueError:
            return None
        x = list(self.x)
        x[4], x[9] = float(eta1), float(eta2)
        x[-self.k_rov:] = [int(r) for r in best]
        f1 = self.f1_from_costs(costs, best)
        f2 = (float(eta1) * int(x[10]) * int(x[11])
              + float(eta2) * int(x[13]) * int(x[14])) / 100000.0
        return x, f1, f2, self.c2_of(best)


def eta_grid(lo: float = 1.0, hi: float = 1000.0, n: int = 12) -> List[float]:
    """Geometric grid of eta values; eta enters f1 through log(eta)."""
    return list(np.geomspace(lo, hi, n))


def sweep_geometry(cache: GeometryCache, compatible: np.ndarray,
                   etas1: Sequence[float], etas2: Sequence[float],
                   f2_max: float = 1.4) -> List[tuple]:
    """Every (eta1, eta2) pair on one cached geometry.

    Returns `(chromosome, f1, f2, c2)` for pairs that score and satisfy c2.
    """
    out: List[tuple] = []
    for a in etas1:
        costs = None
        for b in etas2:
            got = cache.evaluate_eta(a, b, compatible)
            if got is None:
                continue
            x, f1, f2, c2 = got
            if f1 < 1.2 and f2 < f2_max and c2 <= 0.0:
                out.append((tuple(x), f1, f2, c2))
    return out
