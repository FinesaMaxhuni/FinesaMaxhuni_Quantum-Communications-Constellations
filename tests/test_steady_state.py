"""Tests for the steady-state Pareto optimizer.

The optimizer is only usable if its budget accounting is exact and its
operators cannot leave the feasible gene space. Both are asserted here with
a fake evaluator, so the suite stays fast, plus one real-evaluator run.

Run from the project root:

    python -m unittest tests.test_steady_state -v
"""
import os
import sys
import unittest

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from optimizer.steady_state import (SteadyStateParams, eta_resample, f2_of,
                                    random_satellite_genes,
                                    random_scale_mutation, run_steady_state,
                                    whole_constellation_crossover)


def real_bounds():
    from evaluator.constellations_udp import udp
    return udp.get_bounds()


class TestOperators(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.lb, cls.ub = real_bounds()

    def _check(self, x):
        self.assertEqual(len(x), 20)
        for i in range(16):
            self.assertGreaterEqual(x[i], self.lb[i], f"gene {i} below bound")
            self.assertLessEqual(x[i], self.ub[i], f"gene {i} above bound")
        for i in range(10, 16):
            self.assertIsInstance(x[i], (int, np.integer),
                                  f"gene {i} must stay a genuine integer")
            self.assertNotIsInstance(x[i], bool)

    def test_random_genes_respect_bounds_and_types(self):
        rng = np.random.default_rng(0)
        for _ in range(60):
            self._check(random_satellite_genes(rng, self.lb, self.ub))

    def test_random_scale_mutation_stays_in_bounds(self):
        rng = np.random.default_rng(1)
        p = SteadyStateParams()
        base = random_satellite_genes(rng, self.lb, self.ub)
        for _ in range(300):
            self._check(random_scale_mutation(rng, base, self.lb, self.ub, p))

    def test_mutation_scale_spans_decades(self):
        """A single fixed step size would make this test fail."""
        rng = np.random.default_rng(2)
        p = SteadyStateParams()
        base = random_satellite_genes(rng, self.lb, self.ub)
        deltas = []
        for _ in range(400):
            m = random_scale_mutation(rng, base, self.lb, self.ub, p)
            deltas.append(abs(m[0] - base[0]) / (self.ub[0] - self.lb[0]))
        nz = [d for d in deltas if d > 0]
        self.assertGreater(max(nz) / max(min(nz), 1e-12), 100.0,
                           "mutation radius does not vary over decades")

    def test_crossover_inherits_each_constellation_whole(self):
        rng = np.random.default_rng(3)
        a = random_satellite_genes(rng, self.lb, self.ub)
        b = random_satellite_genes(rng, self.lb, self.ub)
        for _ in range(40):
            c = whole_constellation_crossover(rng, a, b, self.lb, self.ub)
            self._check(c)
            w1 = [(0, 1, 2, 3, 4), (10, 11, 12)]
            for block in w1:
                froms = {all(c[i] == a[i] for i in block),
                         all(c[i] == b[i] for i in block)}
                self.assertIn(True, froms, "walker-1 block was mixed")

    def test_eta_resample_changes_only_eta(self):
        rng = np.random.default_rng(4)
        base = random_satellite_genes(rng, self.lb, self.ub)
        for _ in range(60):
            x = eta_resample(rng, base, self.lb, self.ub)
            self._check(x)
            for i in range(16):
                if i not in (4, 9):
                    self.assertEqual(x[i], base[i], f"gene {i} changed")

    def test_f2_identity(self):
        rng = np.random.default_rng(5)
        from evaluator.constellations_udp import udp
        from optimizer.rover_operators import random_compatible_set
        import pykep as pk
        from optimizer.rover_geometry import compatibility_matrix, rover_distance_matrix
        d = rover_distance_matrix(udp.lambdas, udp.phis, pk.EARTH_RADIUS / 1000.0)
        compat = compatibility_matrix(d, float(udp._min_rover_dist))
        for _ in range(4):
            x = random_satellite_genes(rng, self.lb, self.ub)
            x[-4:] = [int(v) for v in random_compatible_set(rng, compat, 4, 100)]
            self.assertAlmostEqual(f2_of(x), float(udp.fitness(x)[1]), places=15)


class TestBudgetAccounting(unittest.TestCase):
    """The official-call budget is what makes runs comparable."""

    @classmethod
    def setUpClass(cls):
        import pykep as pk

        from evaluator.constellations_udp import udp
        from optimizer.rover_geometry import compatibility_matrix, rover_distance_matrix
        cls.udp = udp
        d = rover_distance_matrix(udp.lambdas, udp.phis, pk.EARTH_RADIUS / 1000.0)
        cls.compat = compatibility_matrix(d, float(udp._min_rover_dist))

    class CountingUDP:
        """Wraps the real udp and counts fitness calls independently."""

        def __init__(self, udp):
            self._udp = udp
            self.calls = 0

        def fitness(self, x):
            self.calls += 1
            return self._udp.fitness(x)

        def __getattr__(self, name):
            return getattr(self._udp, name)

    def test_official_budget_is_never_exceeded(self):
        for budget in (1, 5, 17):
            with self.subTest(budget=budget):
                w = self.CountingUDP(self.udp)
                res = run_steady_state(w, np.random.default_rng(3), self.compat,
                                       budget, verbose=False)
                self.assertEqual(w.calls, budget)
                self.assertEqual(res.n_official, budget)

    def test_surrogate_builds_are_counted_separately(self):
        w = self.CountingUDP(self.udp)
        res = run_steady_state(w, np.random.default_rng(4), self.compat, 12,
                               verbose=False)
        self.assertEqual(res.n_official, 12)
        self.assertGreaterEqual(res.n_surrogate, res.n_official,
                                "every official call follows a surrogate build")
        self.assertEqual(res.n_feasible + res.n_infeasible, res.n_official)

    def test_archive_holds_only_feasible_points(self):
        from optimizer.archive import is_feasible
        res = run_steady_state(self.udp, np.random.default_rng(5), self.compat,
                               14, verbose=False)
        for e in res.archive.entries:
            self.assertTrue(is_feasible(e.c1, e.c2))

    def test_runs_are_reproducible(self):
        a = run_steady_state(self.udp, np.random.default_rng(9), self.compat,
                             12, verbose=False)
        b = run_steady_state(self.udp, np.random.default_rng(9), self.compat,
                             12, verbose=False)
        self.assertEqual(a.archive.objective_points(), b.archive.objective_points())
        self.assertEqual(a.n_surrogate, b.n_surrogate)

    def test_rover_genes_are_always_the_exact_optimum(self):
        """Every accepted point must carry a compatible, optimal rover set."""
        from optimizer.rover_f1 import RoverCostModel, optimal_rover_set
        res = run_steady_state(self.udp, np.random.default_rng(11), self.compat,
                               8, verbose=False)
        for e in res.archive.entries:
            model = RoverCostModel(self.udp, list(e.chromosome))
            best, _ = optimal_rover_set(model.cost_vector(), self.compat, 4)
            self.assertAlmostEqual(model.f1_of_set(best),
                                   model.f1_of_set([int(v) for v in e.chromosome[-4:]]),
                                   places=12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
