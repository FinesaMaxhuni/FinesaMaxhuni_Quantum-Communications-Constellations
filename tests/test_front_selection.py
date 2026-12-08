"""The DP + Convex Hull Trick selector must equal exhaustive search."""
import os
import sys
import unittest

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from optimizer.front_selection import (hypervolume_of, select_max_hv,
                                       select_max_hv_bruteforce)
from utils import metrics


class TestSelector(unittest.TestCase):
    def random_front(self, rng, n):
        f1 = np.sort(rng.uniform(0.7, 1.19, n))
        f2 = np.sort(rng.uniform(0.01, 1.39, n))[::-1]
        return list(zip(f1.tolist(), f2.tolist()))

    def test_hypervolume_matches_the_official_metric(self):
        rng = np.random.default_rng(0)
        for _ in range(40):
            pts = self.random_front(rng, int(rng.integers(1, 12)))
            self.assertAlmostEqual(hypervolume_of(pts),
                                   metrics.hypervolume(pts), places=12)

    def test_dp_equals_bruteforce_on_random_instances(self):
        rng = np.random.default_rng(1)
        checked = 0
        for _ in range(150):
            n = int(rng.integers(3, 11))
            k = int(rng.integers(1, n + 1))
            pts = self.random_front(rng, n)
            _, ref = select_max_hv_bruteforce(pts, k)
            _, got = select_max_hv(pts, k)
            self.assertAlmostEqual(got, ref, places=10,
                                   msg=f"n={n} k={k}")
            checked += 1
        self.assertGreater(checked, 100)

    def test_selection_is_valid_and_achieves_the_reported_value(self):
        rng = np.random.default_rng(2)
        for _ in range(40):
            n = int(rng.integers(4, 14))
            k = int(rng.integers(1, n))
            pts = self.random_front(rng, n)
            from optimizer.front_selection import _prepare
            front = _prepare(pts)
            idx, val = select_max_hv(pts, k)
            self.assertLessEqual(len(idx), k)
            self.assertEqual(len(set(idx)), len(idx))
            self.assertAlmostEqual(hypervolume_of([front[i] for i in idx]),
                                   val, places=10)

    def test_whole_front_returned_when_it_fits(self):
        rng = np.random.default_rng(3)
        pts = self.random_front(rng, 5)
        idx, val = select_max_hv(pts, 100)
        self.assertEqual(len(idx), 5)
        self.assertAlmostEqual(val, metrics.hypervolume(pts), places=12)

    def test_non_scoring_points_are_discarded(self):
        pts = [(0.8, 0.5), (1.5, 0.2), (0.9, 1.6)]
        idx, val = select_max_hv(pts, 3)
        self.assertEqual(len(idx), 1)
        self.assertAlmostEqual(val, metrics.hypervolume(pts), places=12)

    def test_handles_an_empty_and_a_single_point_front(self):
        self.assertEqual(select_max_hv([], 4), ([], 0.0))
        idx, val = select_max_hv([(0.9, 0.9)], 4)
        self.assertEqual(idx, [0])
        self.assertAlmostEqual(val, (1.2-0.9)*(1.4-0.9), places=12)


if __name__ == "__main__":
    unittest.main(verbosity=2)
