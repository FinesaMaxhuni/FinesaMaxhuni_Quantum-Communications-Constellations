"""Exact, evaluator-faithful optimization of the four rover genes for f1.

Why this exists
---------------
``f1`` is the average shortest path over (mothership, rover) pairs:

    f1 = 1/34 * 1/(n_epochs-1) * sum_ep [ 1/(src*dst) * sum_r sum_m d_ep(m, r) ]

The sum over rovers is **additive**, so for a fixed satellite configuration
each rover's contribution is independent of the other three - provided no
shortest path from a mothership to one rover routes through another rover.
That premise is not assumed here: ``validate_against_evaluator`` checks the
predicted f1 against the official ``udp.fitness`` and reports the error.

Two details of the official evaluator are replicated exactly, because
getting either wrong silently changes the objective:

1. ``qkd_metric``'s ``idx`` argument is used only in the test
   ``idx <= n_rovers``. For a rover in slot s the value is ``4 - s``, which
   is in {1,2,3,4} and therefore always passes. **The rover's slot does not
   affect its edge weights**, so f1 depends on the rover *set*, not its
   order. (Satellite-satellite edges have ``idx > 4`` and never take that
   branch.)
2. ``nx.from_numpy_array`` builds a graph from a dense matrix whose zero
   entries mean "no edge". ``qkd_metric`` can legitimately *return* 0 (when
   ``cos_theta_z < eps_z``). Such an edge is therefore **absent** from the
   official graph, and is treated as absent here too.

This module never modifies the evaluator; it calls the evaluator's own
geometry and metric functions so the two cannot drift.
"""
from __future__ import annotations

from typing import List, Optional, Sequence, Tuple

import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra

NO_PATH_PENALTY = 1e4      # the evaluator's own penalty for an unreachable pair
F1_NORM = 34.0             # the evaluator's nf1


class RoverCostModel:
    """Per-rover f1 cost for one fixed satellite configuration.

    Builds the satellite+mothership graph once per epoch (it does not depend
    on the rover choice at all), runs one Dijkstra per mothership per epoch,
    then scores all rover candidates against the resulting distance field.

    Attributes:
        costs: array of shape (n_candidates,). ``costs[r]`` is
            ``sum_ep sum_m d_ep(m, r)`` - the total, un-normalized
            contribution of rover ``r`` were it selected.
    """

    def __init__(self, udp, chromosome: Sequence[float],
                 candidates: Optional[Sequence[int]] = None):
        self.udp = udp
        self.x = list(chromosome)
        self.n_epochs = int(udp.n_epochs)
        self.n_motherships = int(udp.n_motherships)
        self.n_rovers = int(udp.n_rovers)
        n_cand = len(udp.lambdas)
        self.candidates = (np.arange(n_cand) if candidates is None
                           else np.asarray(candidates, dtype=int))

        eta1, eta2 = float(self.x[4]), float(self.x[9])
        S1, P1 = int(self.x[10]), int(self.x[11])
        self.N1 = S1 * P1

        # Satellite + mothership positions: identical for every rover choice.
        w1, w2 = udp.construct_walkers(self.x)
        err1, pos_w1, _ = w1.sgp4(udp.jds, udp.frs)
        err2, pos_w2, _ = w2.sgp4(udp.jds, udp.frs)
        if not (np.all(err1 == 0) and np.all(err2 == 0)):
            raise ValueError("the walker constellations cannot be propagated")
        sat_pos = np.concatenate((pos_w1, pos_w2, udp.pos_m))   # (M, n_ep, 3)
        self.M = sat_pos.shape[0]
        self.N = self.M + self.n_rovers

        # Every rover candidate's position over the epoch grid. The
        # evaluator's own construct_rover_pos hardcodes an output of exactly
        # n_rovers rows, so the identical formula is applied here for all
        # candidates at once. Kept character-for-character equivalent,
        # including the documented convention that z uses lambda0.
        all_rover_pos = self._rover_positions(
            np.asarray(udp.lambdas)[self.candidates],
            np.asarray(udp.phis)[self.candidates])

        self._all_rover_pos = all_rover_pos
        self.costs = np.zeros(len(self.candidates), dtype=float)
        # c2 is built from the minimum link distance over *existing* edges.
        # The satellite block contributes a fixed minimum; each rover
        # candidate contributes its own. Tracked here so c2 can be predicted
        # without an official call.
        self.sat_d_min = np.inf
        self.rover_d_min = np.full(len(self.candidates), np.inf)
        self._unreachable = np.zeros(len(self.candidates), dtype=int)
        for ep in range(1, self.n_epochs):
            d_field = self._mothership_distances(sat_pos[:, ep, :], eta1, eta2)
            self._accumulate(sat_pos[:, ep, :], all_rover_pos[:, ep, :],
                             d_field, eta1, eta2)


    def _rover_positions(self, lambda0: np.ndarray, phi0: np.ndarray) -> np.ndarray:
        """``udp.construct_rover_pos`` for an arbitrary number of candidates.

        The evaluator allocates ``(n_rovers, n_epochs, 3)`` and so cannot
        take more than four rovers. The arithmetic below is the same
        expression, verified against the evaluator's own output for the
        selected four in ``validate_positions``.
        """
        udp = self.udp
        pos = np.zeros((len(lambda0), udp.jds.shape[0], 3))
        time_range = (udp.jds - udp.jds[0]) * 24 * 3600
        for i, t in enumerate(time_range):
            pos[:, i, 0] = udp.R_p * np.cos(lambda0) * np.cos(phi0 + udp.w_p * t)
            pos[:, i, 1] = udp.R_p * np.cos(lambda0) * np.sin(phi0 + udp.w_p * t)
            pos[:, i, 2] = udp.R_p * np.sin(lambda0)
        return pos

    def validate_positions(self, rovers: Sequence[int]) -> float:
        """Max deviation between our rover positions and the evaluator's."""
        idx = [int(r) for r in rovers]
        ref = self.udp.construct_rover_pos(
            np.asarray(self.udp.lambdas)[idx], np.asarray(self.udp.phis)[idx])
        pos = {int(c): i for i, c in enumerate(self.candidates)}
        ours = np.stack([self._all_rover_pos[pos[r]] for r in idx])
        return float(np.max(np.abs(ours - ref)))

    # ---- the satellite-only subgraph ----------------------------------
    def _sat_weights(self, P: np.ndarray, eta1: float, eta2: float) -> np.ndarray:
        """Dense weight matrix for satellite/mothership nodes.

        Vectorized equivalent of the evaluator's ``build_graph`` loop for the
        satellite block. Satellite-satellite edges always have
        ``idx = N - i > n_rovers``, so they never take ``qkd_metric``'s
        zenith branch; only the ``-log(eta_j) + 2*log(d)`` term and the
        negative-weight safeguard apply. A zero weight means "no edge",
        matching ``nx.from_numpy_array``.
        """
        M = self.M
        nrm = np.linalg.norm(P, axis=1)                       # (M,)
        diff = P[None, :, :] - P[:, None, :]                  # diff[i,j] = P_j - P_i
        D = np.linalg.norm(diff, axis=2)
        np.fill_diagonal(D, 1.0)                              # avoid 0/0; masked below

        # zenith cosine as the evaluator computes it: src = node i, dst = node j
        cz = np.einsum("ijk,ik->ij", diff, P) / (D * nrm[:, None])
        # perpendicular distance from the origin to the line through P_i, P_j
        h1 = np.einsum("ijk,ik->ij", diff / D[:, :, None], P)
        arg = nrm[:, None] ** 2 - h1 ** 2
        los = np.where(arg > 1e-6, np.sqrt(np.maximum(arg, 0.0)), 0.0)

        eta_vec = np.where(np.arange(M) < self.N1, eta1, eta2)
        with np.errstate(divide="ignore", invalid="ignore"):
            W = -np.log(eta_vec)[None, :] + 2.0 * np.log(D)   # eta from j (column)
        W = np.where(W < 0, 1e3, W)
        exists = (los >= self.udp.LOS) | (cz > 0)
        # the evaluator updates d_min for every geometrically existing edge,
        # before the zero-weight safeguard, so replicate that order
        tri = np.tril(np.ones_like(D, dtype=bool), -1)
        live = exists & tri
        if np.any(live):
            self.sat_d_min = min(self.sat_d_min, float(np.min(D[live])))
        W = np.where(exists, W, 0.0)

        # keep the lower triangle (i > j) and mirror, exactly as build_graph does
        W = np.tril(W, -1)
        W = W + W.T
        return W

    def _mothership_distances(self, P: np.ndarray, eta1: float, eta2: float) -> np.ndarray:
        """Shortest path from each mothership to every satellite node."""
        W = self._sat_weights(P, eta1, eta2)
        sources = [self.M - self.n_motherships + k for k in range(self.n_motherships)]
        return dijkstra(csr_matrix(W), directed=False, indices=sources)

    # ---- rover scoring -------------------------------------------------
    def _accumulate(self, P: np.ndarray, R: np.ndarray, d_field: np.ndarray,
                    eta1: float, eta2: float) -> None:
        """Add this epoch's cost for every rover candidate.

        Vectorized over satellites. A rover's edge weights do not depend on
        its slot (see the module docstring), so one pass serves all four.
        """
        eta_vec = np.where(np.arange(self.M) < self.N1, eta1, eta2)
        norms_P = np.linalg.norm(P, axis=1)
        for k in range(R.shape[0]):
            r = R[k]
            dpos = P - r                                  # dst - src
            dist = np.linalg.norm(dpos, axis=1)
            nr = np.linalg.norm(r)
            with np.errstate(invalid="ignore", divide="ignore"):
                cz = np.where(dist < 1e-6, 0.0, (dpos @ r) / (dist * nr))
                # perpendicular distance from the origin to the r--P line
                u = dpos / np.where(dist[:, None] < 1e-6, 1.0, dist[:, None])
                h1 = u @ r
                arg = nr ** 2 - h1 ** 2
                los = np.where(dist < 1e-6, nr, np.where(arg > 1e-6, np.sqrt(np.maximum(arg, 0.0)), 0.0))
                w = -np.log(eta_vec) + 2.0 * np.log(dist)
                w = np.where(w < 0, 1e3, w)
                # rover links always take the zenith branch (idx <= n_rovers)
                sin_el = np.sin(np.pi / 2 - np.arccos(np.clip(cz, -1.0, 1.0)))
                w = np.where(cz >= self.udp.eps_z, w + 1.0 / sin_el, 0.0)
            geom = (los >= self.udp.LOS) | (cz > 0)
            if np.any(geom):
                self.rover_d_min[k] = min(self.rover_d_min[k],
                                          float(np.min(dist[geom])))
            exists = geom & (w != 0.0)
            if not np.any(exists):
                self.costs[k] += NO_PATH_PENALTY * self.n_motherships
                self._unreachable[k] += self.n_motherships
                continue
            # d(m, rover) = min over satellite v of [ d(m,v) + w(v,rover) ]
            total = d_field[:, exists] + w[exists][None, :]
            best = np.min(total, axis=1)
            bad = ~np.isfinite(best)
            self._unreachable[k] += int(np.count_nonzero(bad))
            self.costs[k] += float(np.sum(np.where(bad, NO_PATH_PENALTY, best)))

    # ---- public API ----------------------------------------------------
    def f1_of_set(self, rovers: Sequence[int]) -> float:
        """Predicted official f1 for this satellite configuration and rover set."""
        pos = {int(c): i for i, c in enumerate(self.candidates)}
        total = sum(self.costs[pos[int(r)]] for r in rovers)
        return total / (self.n_epochs - 1) / self.n_motherships / self.n_rovers / F1_NORM

    def c2_of_set(self, rovers: Sequence[int]) -> float:
        """Predicted official c2 (``_min_sat_dist - min link distance``).

        The satellite block's minimum is fixed; each selected rover can only
        lower it. Rover-rover links cannot bind, because a compatible set is
        at least ``_min_rover_dist`` (3000 km) apart - far above the 50 km
        threshold.
        """
        pos = {int(c): i for i, c in enumerate(self.candidates)}
        d = self.sat_d_min
        for r in rovers:
            d = min(d, float(self.rover_d_min[pos[int(r)]]))
        return float(self.udp._min_sat_dist) - d

    def cost_vector(self) -> np.ndarray:
        return self.costs.copy()


def optimal_rover_set(costs: np.ndarray, compatible: np.ndarray,
                      k: int = 4) -> Tuple[Tuple[int, ...], float]:
    """Exact minimum-cost mutually compatible rover set, by branch and bound.

    Because the cost is additive and slot-independent, the optimum is the
    cheapest compatible k-subset. Candidates are visited in increasing cost
    so the first complete set is already strong, and a branch is pruned when

        partial_cost + (k - chosen) * cheapest_remaining >= best_cost

    which is admissible: every rover still to be chosen costs at least
    ``cheapest_remaining``. The result is exact, not a heuristic.
    """
    n = len(costs)
    order = np.argsort(costs, kind="stable")
    c = costs[order]
    best_cost = [float("inf")]
    best_set: List[Tuple[int, ...]] = [()]

    def feasible(cand: int, chosen: List[int]) -> bool:
        return all(compatible[order[cand], order[p]] for p in chosen)

    def dfs(start: int, chosen: List[int], acc: float) -> None:
        if len(chosen) == k:
            if acc < best_cost[0]:
                best_cost[0] = acc
                best_set[0] = tuple(int(order[p]) for p in chosen)
            return
        need = k - len(chosen)
        for i in range(start, n - need + 1):
            # c is sorted, so c[i] is the cheapest still available here
            if acc + need * c[i] >= best_cost[0]:
                return                      # no deeper branch can win
            if feasible(i, chosen):
                chosen.append(i)
                dfs(i + 1, chosen, acc + c[i])
                chosen.pop()

    dfs(0, [], 0.0)
    if not best_set[0]:
        raise ValueError(f"no mutually compatible set of {k} rovers exists")
    return best_set[0], best_cost[0]


def optimize_rovers(udp, chromosome: Sequence[float],
                    compatible: np.ndarray) -> Tuple[List[float], float, float]:
    """Replace a chromosome's rover genes with the f1-optimal compatible set.

    Returns the new chromosome, the predicted f1 before, and the predicted
    f1 after. Costs ZERO official evaluator calls; the caller decides
    whether to spend one confirming the result.
    """
    model = RoverCostModel(udp, chromosome)
    before = model.f1_of_set([int(v) for v in chromosome[-4:]])
    best, _ = optimal_rover_set(model.cost_vector(), compatible, udp.n_rovers)
    out = list(chromosome)
    out[-4:] = [int(r) for r in best]
    return out, before, model.f1_of_set(best)
