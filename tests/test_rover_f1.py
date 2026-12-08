"""Correctness tests for the exact rover-f1 optimizer.

Two things must hold for this module to be usable:

1. ``optimal_rover_set`` must return the true minimum, not a good guess.
   Tested against exhaustive enumeration on randomized small instances.
2. ``RoverCostModel`` must predict the official f1 exactly. Tested against
   ``udp.fitness`` on real solutions and on random rover sets.

Run from the project root:

    python -m unittest tests.test_rover_f1 -v
"""
import itertools
import os
import sys
import unittest

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from optimizer.rover_f1 import optimal_rover_set


def brute_force(costs, compat, k):
    """Exhaustive minimum-cost compatible k-subset."""
    best, best_set = float("inf"), None
    for comb in itertools.combinations(range(len(costs)), k):
        if any(not compat[a, b] for a, b in itertools.combinations(comb, 2)):
            continue
        c = float(sum(costs[i] for i in comb))
        if c < best:
            best, best_set = c, comb
    return best_set, best


def random_compat(rng, n, p):
    m = rng.random((n, n)) < p
    m = np.triu(m, 1)
    m = m | m.T
    np.fill_diagonal(m, False)
    return m


class TestBranchAndBoundIsExact(unittest.TestCase):
    def test_matches_exhaustive_search_over_many_random_instances(self):
        rng = np.random.default_rng(12345)
        checked = 0
        for trial in range(300):
            n = int(rng.integers(5, 14))
            k = int(rng.integers(2, 5))
            if k > n:
                continue
            costs = rng.random(n) * 100.0
            compat = random_compat(rng, n, float(rng.uniform(0.45, 1.0)))
            ref_set, ref_cost = brute_force(costs, compat, k)
            if ref_set is None:
                with self.assertRaises(ValueError):
                    optimal_rover_set(costs, compat, k)
                continue
            got_set, got_cost = optimal_rover_set(costs, compat, k)
            checked += 1
            self.assertAlmostEqual(got_cost, ref_cost, places=12,
                                   msg=f"trial {trial}: n={n} k={k}")
            self.assertTrue(all(compat[a, b] for a, b
                                in itertools.combinations(got_set, 2)))
            self.assertEqual(len(set(got_set)), k)
        self.assertGreater(checked, 200, "too few solvable instances exercised")

    def test_handles_ties_without_losing_optimality(self):
        costs = np.ones(8)
        compat = np.ones((8, 8), dtype=bool)
        np.fill_diagonal(compat, False)
        got, cost = optimal_rover_set(costs, compat, 4)
        self.assertAlmostEqual(cost, 4.0)
        self.assertEqual(len(set(got)), 4)

    def test_raises_when_no_compatible_set_exists(self):
        costs = np.arange(6, dtype=float)
        compat = np.zeros((6, 6), dtype=bool)
        with self.assertRaises(ValueError):
            optimal_rover_set(costs, compat, 4)

    def test_picks_the_cheap_set_over_the_cheapest_individuals(self):
        """The three cheapest rovers may be mutually incompatible."""
        costs = np.array([1.0, 1.0, 1.0, 5.0, 5.0, 5.0])
        compat = np.zeros((6, 6), dtype=bool)
        for a, b in itertools.combinations([0, 3, 4, 5], 2):
            compat[a, b] = compat[b, a] = True
        got, cost = optimal_rover_set(costs, compat, 4)
        self.assertEqual(set(got), {0, 3, 4, 5})
        self.assertAlmostEqual(cost, 16.0)


class TestAgainstOfficialEvaluator(unittest.TestCase):
    """The expensive, decisive test: do we reproduce udp.fitness exactly?"""

    @classmethod
    def setUpClass(cls):
        import pykep as pk

        from evaluator.constellations_udp import udp
        from optimizer.rover_geometry import compatibility_matrix, rover_distance_matrix
        cls.udp = udp
        d = rover_distance_matrix(udp.lambdas, udp.phis, pk.EARTH_RADIUS / 1000.0)
        cls.compat = compatibility_matrix(d, float(udp._min_rover_dist))
        cls.lb, cls.ub = udp.get_bounds()

    def _random_chromosome(self, rng):
        from optimizer.rover_operators import random_compatible_set
        x = [float(rng.uniform(self.lb[i], self.ub[i])) for i in range(10)]
        x += [int(rng.integers(int(self.lb[i]), int(self.ub[i]) + 1))
              for i in range(10, 16)]
        x += [int(v) for v in random_compatible_set(rng, self.compat, 4, 100)]
        return x

    def test_predicted_f1_equals_official_f1(self):
        from optimizer.rover_f1 import RoverCostModel
        rng = np.random.default_rng(4)
        worst = 0.0
        for _ in range(6):
            x = self._random_chromosome(rng)
            model = RoverCostModel(self.udp, x)
            official = float(self.udp.fitness(x)[0])
            predicted = model.f1_of_set([int(v) for v in x[-4:]])
            worst = max(worst, abs(official - predicted))
        self.assertLess(worst, 1e-9, f"max deviation {worst:.3e}")

    def test_prediction_holds_for_rover_sets_the_model_did_not_see(self):
        """Separability: swapping rovers must not need a rebuild."""
        from optimizer.rover_f1 import RoverCostModel
        from optimizer.rover_operators import random_compatible_set
        rng = np.random.default_rng(5)
        x = self._random_chromosome(rng)
        model = RoverCostModel(self.udp, x)
        worst = 0.0
        for _ in range(8):
            rov = [int(v) for v in random_compatible_set(rng, self.compat, 4, 100)]
            cand = list(x)
            cand[-4:] = rov
            worst = max(worst, abs(float(self.udp.fitness(cand)[0])
                                   - model.f1_of_set(rov)))
        self.assertLess(worst, 1e-9, f"max deviation {worst:.3e}")

    def test_rover_positions_match_the_evaluator(self):
        from optimizer.rover_f1 import RoverCostModel
        rng = np.random.default_rng(6)
        x = self._random_chromosome(rng)
        model = RoverCostModel(self.udp, x)
        self.assertEqual(model.validate_positions([int(v) for v in x[-4:]]), 0.0)

    def test_optimum_is_feasible_and_no_worse_than_the_original(self):
        from optimizer.rover_f1 import optimize_rovers
        from optimizer.archive import is_feasible
        rng = np.random.default_rng(8)
        for _ in range(3):
            x = self._random_chromosome(rng)
            out, before, after = optimize_rovers(self.udp, x, self.compat)
            self.assertLessEqual(after, before + 1e-12,
                                 "the optimum cannot be worse than the input")
            o = self.udp.fitness(out)
            self.assertLess(abs(float(o[0]) - after), 1e-9)
            self.assertTrue(o[2] <= 0.0, "a compatible set must satisfy c1")
            self.assertAlmostEqual(float(o[1]), float(self.udp.fitness(x)[1]),
                                   places=12, msg="f2 must not change")


if __name__ == "__main__":
    unittest.main(verbosity=2)
