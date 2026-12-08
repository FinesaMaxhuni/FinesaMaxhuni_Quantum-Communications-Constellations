"""Unit tests for optimizer/rover_geometry.py.

The bulk of these tests use a tiny synthetic rover table whose unit vectors
and great-circle distances are hand-computable. One class at the bottom
DOES initialize the official evaluator, to validate the 100x100 matrix
against `udp.get_rover_constraint` itself - the correctness claim this
whole module rests on. Run from the project root:

    python -m unittest tests.test_rover_geometry -v
"""
import math
import os
import sys
import unittest

import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from optimizer.rover_geometry import (
    compatibility_matrix,
    compatibility_summary,
    is_compatible_set,
    min_pairwise_distance,
    rover_constraint_value,
    rover_distance_matrix,
    rover_unit_vectors,
)

# Synthetic table chosen so every unit vector lands on an axis under the
# evaluator's constraint convention (x=sin(l)cos(p), y=cos(l)cos(p), z=sin(p)):
#   A: l=0,    p=0     -> ( 0,  1, 0)
#   B: l=pi/2, p=0     -> ( 1,  0, 0)
#   C: l=0,    p=pi/2  -> ( 0,  0, 1)
#   D: l=0,    p=pi    -> ( 0, -1, 0)      (antipodal to A)
LAM = [0.0, math.pi / 2, 0.0, 0.0]
PHI = [0.0, 0.0, math.pi / 2, math.pi]
RADIUS = 1000.0
QUARTER = RADIUS * math.pi / 2      # ~1570.796
HALF = RADIUS * math.pi             # ~3141.593


class TestUnitVectors(unittest.TestCase):
    def test_matches_the_constraint_convention_exactly(self):
        pos = rover_unit_vectors(LAM, PHI)
        expected = np.array([[0.0, 1.0, 0.0], [1.0, 0.0, 0.0],
                             [0.0, 0.0, 1.0], [0.0, -1.0, 0.0]])
        np.testing.assert_allclose(pos, expected, atol=1e-15)

    def test_vectors_are_unit_length(self):
        pos = rover_unit_vectors(LAM, PHI)
        np.testing.assert_allclose(np.linalg.norm(pos, axis=1), 1.0, atol=1e-15)

    def test_z_comes_from_phi_not_lambda(self):
        # The defining property of the evaluator's constraint convention.
        pos = rover_unit_vectors([0.0], [math.pi / 2])
        self.assertAlmostEqual(pos[0, 2], 1.0)
        pos = rover_unit_vectors([math.pi / 2], [0.0])
        self.assertAlmostEqual(pos[0, 2], 0.0)

    def test_rejects_mismatched_lengths(self):
        with self.assertRaises(ValueError):
            rover_unit_vectors([0.0, 1.0], [0.0])

    def test_rejects_empty(self):
        with self.assertRaises(ValueError):
            rover_unit_vectors([], [])

    def test_rejects_non_finite(self):
        with self.assertRaises(ValueError):
            rover_unit_vectors([float("nan")], [0.0])
        with self.assertRaises(ValueError):
            rover_unit_vectors([0.0], [float("inf")])

    def test_rejects_bool_and_string(self):
        with self.assertRaises(TypeError):
            rover_unit_vectors([True], [0.0])
        with self.assertRaises(TypeError):
            rover_unit_vectors("00", [0.0, 0.0])


class TestDistanceMatrix(unittest.TestCase):
    def setUp(self):
        self.D = rover_distance_matrix(LAM, PHI, RADIUS)

    def test_shape(self):
        self.assertEqual(self.D.shape, (4, 4))

    def test_symmetric_to_the_bit(self):
        self.assertTrue(np.array_equal(self.D, self.D.T))

    def test_zero_diagonal_exactly(self):
        np.testing.assert_array_equal(np.diag(self.D), np.zeros(4))

    def test_all_finite_and_non_negative(self):
        self.assertTrue(np.all(np.isfinite(self.D)))
        self.assertTrue(np.all(self.D >= 0.0))

    def test_hand_computed_distances(self):
        self.assertAlmostEqual(self.D[0, 1], QUARTER, places=9)   # A-B orthogonal
        self.assertAlmostEqual(self.D[0, 2], QUARTER, places=9)   # A-C orthogonal
        self.assertAlmostEqual(self.D[1, 2], QUARTER, places=9)   # B-C orthogonal
        self.assertAlmostEqual(self.D[0, 3], HALF, places=9)      # A-D antipodal
        self.assertAlmostEqual(self.D[1, 3], QUARTER, places=9)
        self.assertAlmostEqual(self.D[2, 3], QUARTER, places=9)

    def test_antipodal_distance_is_half_circumference(self):
        self.assertAlmostEqual(self.D[0, 3], RADIUS * math.pi, places=9)

    def test_radius_scales_linearly(self):
        D2 = rover_distance_matrix(LAM, PHI, 2 * RADIUS)
        np.testing.assert_allclose(D2, 2 * self.D, rtol=1e-12)

    def test_rejects_invalid_radius(self):
        for bad in (0.0, -5.0, float("nan")):
            with self.assertRaises(ValueError):
                rover_distance_matrix(LAM, PHI, bad)
        with self.assertRaises(TypeError):
            rover_distance_matrix(LAM, PHI, True)


class TestMinPairwiseAndConstraint(unittest.TestCase):
    def setUp(self):
        self.D = rover_distance_matrix(LAM, PHI, RADIUS)

    def test_min_over_all_pairs(self):
        self.assertAlmostEqual(min_pairwise_distance(self.D, [0, 1, 2, 3]), QUARTER, places=9)

    def test_antipodal_pair_alone(self):
        self.assertAlmostEqual(min_pairwise_distance(self.D, [0, 3]), HALF, places=9)

    def test_repeated_index_gives_zero(self):
        # Matches the evaluator: two coincident rovers have zero separation.
        self.assertEqual(min_pairwise_distance(self.D, [0, 0, 1, 2]), 0.0)
        self.assertEqual(min_pairwise_distance(self.D, [2, 2]), 0.0)

    def test_constraint_sign_convention(self):
        # c1 = threshold - min_d; negative/zero means satisfied.
        self.assertLess(rover_constraint_value(self.D, [0, 3], 1000.0), 0.0)
        self.assertGreater(rover_constraint_value(self.D, [0, 1], 2000.0), 0.0)
        self.assertAlmostEqual(
            rover_constraint_value(self.D, [0, 3], HALF), 0.0, places=9
        )

    def test_repeated_index_always_violates(self):
        self.assertAlmostEqual(
            rover_constraint_value(self.D, [1, 1, 2, 3], 3000.0), 3000.0, places=9
        )

    def test_requires_at_least_two_indices(self):
        with self.assertRaises(ValueError):
            min_pairwise_distance(self.D, [0])

    def test_rejects_out_of_range_index(self):
        with self.assertRaises(ValueError):
            min_pairwise_distance(self.D, [0, 9])

    def test_rejects_bool_and_float_indices(self):
        with self.assertRaises(TypeError):
            min_pairwise_distance(self.D, [True, 1])
        with self.assertRaises(TypeError):
            min_pairwise_distance(self.D, [0.0, 1])

    def test_does_not_modify_the_matrix(self):
        before = self.D.copy()
        min_pairwise_distance(self.D, [0, 0, 1, 2])
        np.testing.assert_array_equal(self.D, before)


class TestCompatibility(unittest.TestCase):
    def setUp(self):
        self.D = rover_distance_matrix(LAM, PHI, RADIUS)

    def test_diagonal_is_false_so_duplicates_are_impossible(self):
        C = compatibility_matrix(self.D, 1000.0)
        self.assertTrue(np.all(~np.diag(C)))

    def test_threshold_below_all_pairs_makes_everything_compatible(self):
        C = compatibility_matrix(self.D, 1000.0)
        off = C[~np.eye(4, dtype=bool)]
        self.assertTrue(np.all(off))

    def test_threshold_between_values_separates_correctly(self):
        # Only the antipodal pair A-D exceeds 2000.
        C = compatibility_matrix(self.D, 2000.0)
        self.assertTrue(C[0, 3] and C[3, 0])
        self.assertFalse(C[0, 1])
        self.assertFalse(C[1, 2])
        self.assertEqual(int(C.sum() // 2), 1)

    def test_is_compatible_set_true_and_false_cases(self):
        C = compatibility_matrix(self.D, 1000.0)
        self.assertTrue(is_compatible_set(C, [0, 1, 2, 3]))
        C2 = compatibility_matrix(self.D, 2000.0)
        self.assertFalse(is_compatible_set(C2, [0, 1, 2, 3]))
        self.assertTrue(is_compatible_set(C2, [0, 3]))

    def test_is_compatible_set_rejects_duplicates(self):
        C = compatibility_matrix(self.D, 1000.0)
        self.assertFalse(is_compatible_set(C, [1, 1]))
        self.assertFalse(is_compatible_set(C, [0, 1, 2, 2]))

    def test_compatibility_agrees_with_the_constraint_value(self):
        C = compatibility_matrix(self.D, 2000.0)
        for a in range(4):
            for b in range(4):
                for c in range(4):
                    idx = [a, b, c]
                    self.assertEqual(
                        is_compatible_set(C, idx),
                        rover_constraint_value(self.D, idx, 2000.0) <= 0.0,
                    )

    def test_summary_fields(self):
        s = compatibility_summary(compatibility_matrix(self.D, 2000.0))
        self.assertEqual(s["n_rovers"], 4)
        self.assertEqual(s["n_total_pairs"], 6)
        self.assertEqual(s["n_compatible_pairs"], 1)
        self.assertEqual(s["n_isolated"], 2)

    def test_rejects_invalid_threshold(self):
        with self.assertRaises(ValueError):
            compatibility_matrix(self.D, 0.0)


class TestAgainstOfficialEvaluator(unittest.TestCase):
    """Validates the real 100x100 matrix against udp.get_rover_constraint.

    This is the correctness claim the rover-aware operators depend on.
    Constructing the evaluator is expensive, so it is done once.
    """

    @classmethod
    def setUpClass(cls):
        import pykep as pk

        from evaluator.constellations_udp import udp

        cls.udp = udp
        cls.radius = pk.EARTH_RADIUS / 1000.0
        cls.D = rover_distance_matrix(udp.lambdas, udp.phis, cls.radius)
        cls.C = compatibility_matrix(cls.D, udp._min_rover_dist)

    def test_matrix_shape_matches_the_rover_table(self):
        self.assertEqual(self.D.shape, (100, 100))
        self.assertEqual(self.udp.rovers_db.shape, (100, 2))

    def test_symmetric_zero_diagonal_finite(self):
        self.assertTrue(np.array_equal(self.D, self.D.T))
        np.testing.assert_array_equal(np.diag(self.D), np.zeros(100))
        self.assertTrue(np.all(np.isfinite(self.D)))

    def test_min_distance_matches_evaluator_for_distinct_indices(self):
        rng = np.random.default_rng(11)
        worst = 0.0
        for _ in range(200):
            idx = [int(v) for v in rng.choice(100, size=4, replace=False)]
            _, min_d = self.udp.get_rover_constraint(
                self.udp.lambdas[idx], self.udp.phis[idx]
            )
            worst = max(worst, abs(min_pairwise_distance(self.D, idx) - min_d))
        # Distinct indices agree to ~1e-11 km; the only source is one BLAS
        # product versus the evaluator's per-pair np.dot.
        self.assertLess(worst, 1e-6)

    def test_constraint_value_matches_evaluator(self):
        rng = np.random.default_rng(12)
        worst = 0.0
        for _ in range(200):
            idx = [int(v) for v in rng.integers(0, 100, 4)]
            c1, _ = self.udp.get_rover_constraint(
                self.udp.lambdas[idx], self.udp.phis[idx]
            )
            mine = rover_constraint_value(self.D, idx, self.udp._min_rover_dist)
            worst = max(worst, abs(mine - c1))
        # Includes duplicates, where the evaluator returns ~1.3e-4 km rather
        # than exactly 0 for a self-distance (u.u differs from 1 by 2e-16).
        self.assertLess(worst, 1e-3)

    def test_feasibility_verdicts_agree_exactly(self):
        rng = np.random.default_rng(13)
        for _ in range(400):
            idx = [int(v) for v in rng.integers(0, 100, 4)]
            c1, _ = self.udp.get_rover_constraint(
                self.udp.lambdas[idx], self.udp.phis[idx]
            )
            self.assertEqual(is_compatible_set(self.C, idx), c1 <= 0.0)

    def test_duplicate_indices_are_always_infeasible(self):
        rng = np.random.default_rng(14)
        for _ in range(100):
            a, b = int(rng.integers(0, 100)), int(rng.integers(0, 100))
            idx = [a, a, b, int(rng.integers(0, 100))]
            c1, _ = self.udp.get_rover_constraint(
                self.udp.lambdas[idx], self.udp.phis[idx]
            )
            self.assertGreater(c1, 0.0)
            self.assertFalse(is_compatible_set(self.C, idx))

    def test_threshold_margin_is_far_larger_than_numerical_error(self):
        off = self.D[~np.eye(100, dtype=bool)]
        closest = float(np.min(np.abs(off - self.udp._min_rover_dist)))
        # No pair sits anywhere near the threshold, so no verdict can flip.
        self.assertGreater(closest, 1.0)

    def test_compatibility_graph_has_no_isolated_rover(self):
        s = compatibility_summary(self.C)
        self.assertEqual(s["n_isolated"], 0)
        self.assertGreater(s["degree_min"], 0)


if __name__ == "__main__":
    unittest.main()
