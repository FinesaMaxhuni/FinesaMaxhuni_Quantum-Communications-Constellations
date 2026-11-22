"""Unit tests for utils/metrics.py.

Most tests use synthetic (f1, f2) points and never import the official
evaluator. The single exception is the explicit agreement test, which
imports evaluator.constellations_udp directly to cross-check our wrapper
against the real combine_scores() function - this is expected and
acceptable (existing tests, e.g. tests/test_initialization.py, already do
the same to obtain the real bounds).

Run from the project root, with the spoc2-constellations conda
environment's Library\\bin on PATH (see docs/ENVIRONMENT_SETUP.md):

    python -m unittest tests.test_metrics -v
"""
import math
import os
import sys
import unittest

import numpy as np

# Ensure the project root (parent of this tests/ folder) is on sys.path,
# regardless of how this script is invoked.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from utils.metrics import hypervolume, official_hypervolume_score


class TestEmptyInput(unittest.TestCase):
    def test_official_score_empty_is_zero(self):
        self.assertEqual(official_hypervolume_score([]), 0.0)

    def test_hypervolume_empty_is_zero(self):
        self.assertEqual(hypervolume([]), 0.0)


class TestSingleAndMultiplePoints(unittest.TestCase):
    def test_one_valid_point(self):
        score = official_hypervolume_score([(0.5, 0.5)])
        hv = hypervolume([(0.5, 0.5)])
        self.assertLess(score, 0.0)
        self.assertGreater(hv, 0.0)
        self.assertAlmostEqual(hv, -score / 10000.0, places=9)

    def test_multiple_non_dominated_points_cover_more_than_either_alone(self):
        hv_a = hypervolume([(0.5, 1.0)])
        hv_b = hypervolume([(1.0, 0.5)])
        hv_both = hypervolume([(0.5, 1.0), (1.0, 0.5)])
        self.assertGreater(hv_both, hv_a)
        self.assertGreater(hv_both, hv_b)
        # Sub-additive: the union is never larger than the sum of parts.
        self.assertLessEqual(hv_both, hv_a + hv_b + 1e-9)

    def test_dominated_point_does_not_change_hypervolume(self):
        # (0.5, 0.5) dominates (1.0, 1.0): adding the dominated point must
        # not change the hypervolume at all.
        hv_single = hypervolume([(0.5, 0.5)])
        hv_with_dominated = hypervolume([(0.5, 0.5), (1.0, 1.0)])
        self.assertAlmostEqual(hv_single, hv_with_dominated, places=9)

    def test_duplicate_points_do_not_change_hypervolume(self):
        hv_single = hypervolume([(0.5, 0.5)])
        hv_duplicated = hypervolume([(0.5, 0.5), (0.5, 0.5)])
        self.assertAlmostEqual(hv_single, hv_duplicated, places=9)

    def test_points_outside_reference_point_give_zero_official_score(self):
        self.assertEqual(official_hypervolume_score([(2.0, 2.0)]), 0.0)
        self.assertEqual(hypervolume([(2.0, 2.0)]), 0.0)
        # Objective values resembling the real example chromosome's actual
        # (f1, f2) from the Task 1 evaluator run - also outside the
        # reference point, by design of the official competition scoring.
        self.assertEqual(official_hypervolume_score([(8.3579, 0.014)]), 0.0)

    def test_mixed_inside_and_outside_reference_point(self):
        # Only the dominating point should contribute; the non-dominating
        # one must be silently excluded, not raise and not contribute.
        hv_inside_only = hypervolume([(0.5, 0.5)])
        hv_mixed = hypervolume([(0.5, 0.5), (5.0, 5.0)])
        self.assertAlmostEqual(hv_inside_only, hv_mixed, places=9)


class TestInvalidDimensions(unittest.TestCase):
    def test_one_coordinate_point_raises_value_error(self):
        with self.assertRaises(ValueError):
            official_hypervolume_score([(0.5,)])

    def test_three_coordinate_point_raises_value_error(self):
        with self.assertRaises(ValueError):
            official_hypervolume_score([(0.5, 0.5, -1.0)])

    def test_scalar_instead_of_point_raises_type_error(self):
        with self.assertRaises(TypeError):
            official_hypervolume_score([0.5, (0.5, 0.5)])

    def test_none_instead_of_point_raises_type_error(self):
        with self.assertRaises(TypeError):
            official_hypervolume_score([None])

    def test_string_instead_of_point_raises_type_error(self):
        # A 2-character string has __len__() == 2 but is not a meaningful
        # (f1, f2) pair and must still be rejected.
        with self.assertRaises(TypeError):
            official_hypervolume_score(["ab"])


class TestNonFiniteCoordinates(unittest.TestCase):
    def test_nan_f1_raises_value_error(self):
        with self.assertRaises(ValueError):
            official_hypervolume_score([(math.nan, 0.5)])

    def test_nan_f2_raises_value_error(self):
        with self.assertRaises(ValueError):
            official_hypervolume_score([(0.5, math.nan)])

    def test_positive_infinity_raises_value_error(self):
        with self.assertRaises(ValueError):
            official_hypervolume_score([(math.inf, 0.5)])

    def test_negative_infinity_raises_value_error(self):
        with self.assertRaises(ValueError):
            official_hypervolume_score([(0.5, -math.inf)])


class TestBooleanCoordinates(unittest.TestCase):
    def test_boolean_f1_raises_type_error(self):
        with self.assertRaises(TypeError):
            official_hypervolume_score([(True, 0.5)])

    def test_boolean_f2_raises_type_error(self):
        with self.assertRaises(TypeError):
            official_hypervolume_score([(0.5, False)])


class TestNumpyNumericCoordinates(unittest.TestCase):
    def test_numpy_float_coordinates_are_accepted(self):
        score = official_hypervolume_score([(np.float64(0.5), np.float64(0.5))])
        self.assertLess(score, 0.0)

    def test_numpy_integer_coordinates_are_accepted(self):
        # Degenerate but valid: integral coordinates still inside the
        # reference point.
        score = official_hypervolume_score([(np.int64(1), np.int64(1))])
        self.assertLess(score, 0.0)


class TestGeneratorInput(unittest.TestCase):
    def test_generator_as_outer_iterable_is_accepted(self):
        list_result = official_hypervolume_score([(0.5, 0.5)])
        generator_result = official_hypervolume_score((p for p in [(0.5, 0.5)]))
        self.assertEqual(list_result, generator_result)

    def test_generator_with_multiple_points(self):
        points = [(0.5, 1.0), (1.0, 0.5)]
        list_result = hypervolume(list(points))
        generator_result = hypervolume(p for p in points)
        self.assertAlmostEqual(list_result, generator_result, places=9)


class TestAgreementWithOfficialEvaluator(unittest.TestCase):
    """The one place in this file that imports the real evaluator, to
    cross-check our wrapper against the actual official implementation,
    not against our own understanding of it."""

    @classmethod
    def setUpClass(cls):
        from evaluator.constellations_udp import combine_scores

        cls.combine_scores = staticmethod(combine_scores)

    def test_agreement_on_several_synthetic_point_sets(self):
        point_sets = [
            [],
            [(0.5, 0.5)],
            [(0.5, 1.0), (1.0, 0.5)],
            [(0.5, 0.5), (1.0, 1.0)],  # includes a dominated point
            [(2.0, 2.0)],  # outside the reference point
            [(0.5, 0.5), (0.5, 0.5)],  # duplicate
        ]
        for points in point_sets:
            expected = self.combine_scores(list(points))
            actual = official_hypervolume_score(points)
            self.assertEqual(
                actual,
                expected,
                msg=f"disagreement for points={points!r}",
            )


class TestHypervolumeOfficialScoreRelationship(unittest.TestCase):
    def test_relationship_holds_for_several_point_sets(self):
        point_sets = [
            [],
            [(0.5, 0.5)],
            [(0.5, 1.0), (1.0, 0.5)],
            [(2.0, 2.0)],
        ]
        for points in point_sets:
            score = official_hypervolume_score(points)
            hv = hypervolume(points)
            self.assertEqual(hv, -score / 10000.0, msg=f"points={points!r}")


if __name__ == "__main__":
    unittest.main()
