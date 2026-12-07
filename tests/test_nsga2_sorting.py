"""Unit tests for optimizer/nsga2_sorting.py.

All test data is synthetic/hand-built (f1, f2, c1, c2) tuples - the
official evaluator is never imported or instantiated here. Run from the
project root:

    python -m unittest tests.test_nsga2_sorting -v
"""
import copy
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

from optimizer.archive import dominates
from optimizer.nsga2_sorting import (
    constraint_dominates,
    constraint_violation,
    crowding_distance,
    fast_non_dominated_sort,
)

ROVER_T = 3000.0
SAT_T = 50.0


class TestConstraintViolation(unittest.TestCase):
    def test_feasible_candidate_has_zero_violation(self):
        self.assertEqual(constraint_violation(-100.0, -5.0, ROVER_T, SAT_T), 0.0)
        self.assertEqual(constraint_violation(0.0, 0.0, ROVER_T, SAT_T), 0.0)

    def test_matches_hand_computed_formula(self):
        # c1=1500 (half the rover threshold), c2=25 (half the sat threshold)
        cv = constraint_violation(1500.0, 25.0, ROVER_T, SAT_T)
        self.assertAlmostEqual(cv, 0.5 + 0.5)

    def test_only_positive_part_counts(self):
        cv = constraint_violation(1500.0, -25.0, ROVER_T, SAT_T)
        self.assertAlmostEqual(cv, 0.5)

    def test_rejects_non_numeric(self):
        with self.assertRaises(TypeError):
            constraint_violation("bad", 0.0, ROVER_T, SAT_T)

    def test_rejects_bool(self):
        with self.assertRaises(TypeError):
            constraint_violation(True, 0.0, ROVER_T, SAT_T)

    def test_rejects_non_finite_constraint(self):
        with self.assertRaises(ValueError):
            constraint_violation(float("nan"), 0.0, ROVER_T, SAT_T)
        with self.assertRaises(ValueError):
            constraint_violation(0.0, float("inf"), ROVER_T, SAT_T)

    def test_rejects_non_positive_threshold(self):
        with self.assertRaises(ValueError):
            constraint_violation(1.0, 1.0, 0.0, SAT_T)
        with self.assertRaises(ValueError):
            constraint_violation(1.0, 1.0, ROVER_T, -50.0)

    def test_rejects_non_finite_threshold(self):
        with self.assertRaises(ValueError):
            constraint_violation(1.0, 1.0, float("nan"), SAT_T)
        with self.assertRaises(ValueError):
            constraint_violation(1.0, 1.0, ROVER_T, float("inf"))

    def test_rejects_non_numeric_threshold(self):
        with self.assertRaises(TypeError):
            constraint_violation(1.0, 1.0, "3000", SAT_T)


class TestConstraintDominates(unittest.TestCase):
    """Covers all 5 cases from docs/NSGA2_DESIGN.md Section 4.2."""

    def test_feasible_vs_feasible_matches_archive_dominates(self):
        a = (1.0, 2.0, -10.0, -10.0)
        b = (2.0, 3.0, -1.0, -1.0)
        self.assertEqual(
            constraint_dominates(a, b, ROVER_T, SAT_T),
            dominates((a[0], a[1]), (b[0], b[1])),
        )
        self.assertTrue(constraint_dominates(a, b, ROVER_T, SAT_T))
        self.assertFalse(constraint_dominates(b, a, ROVER_T, SAT_T))

    def test_feasible_vs_feasible_tradeoff_neither_dominates(self):
        a = (1.0, 5.0, -1.0, -1.0)
        b = (5.0, 1.0, -1.0, -1.0)
        self.assertFalse(constraint_dominates(a, b, ROVER_T, SAT_T))
        self.assertFalse(constraint_dominates(b, a, ROVER_T, SAT_T))

    def test_feasible_vs_feasible_identical_objectives_neither_dominates(self):
        a = (1.0, 2.0, -1.0, -1.0)
        b = (1.0, 2.0, -5.0, -5.0)
        self.assertFalse(constraint_dominates(a, b, ROVER_T, SAT_T))
        self.assertFalse(constraint_dominates(b, a, ROVER_T, SAT_T))

    def test_feasible_always_dominates_infeasible_regardless_of_objectives(self):
        # feasible candidate has much worse objective values, still wins.
        feasible = (1000.0, 1000.0, -0.001, -0.001)
        infeasible = (0.001, 0.001, 0.001, -1.0)
        self.assertTrue(constraint_dominates(feasible, infeasible, ROVER_T, SAT_T))
        self.assertFalse(constraint_dominates(infeasible, feasible, ROVER_T, SAT_T))

    def test_infeasible_compared_by_normalized_cv_only(self):
        # a: c1-violation normalizes to 1500/3000=0.5
        a = (0.0, 0.0, 1500.0, -100.0)
        # b: c2-violation normalizes to 40/50=0.8 (worse CV than a)
        b = (0.0, 0.0, -100.0, 40.0)
        self.assertTrue(constraint_dominates(a, b, ROVER_T, SAT_T))
        self.assertFalse(constraint_dominates(b, a, ROVER_T, SAT_T))

    def test_infeasible_objectives_never_consulted(self):
        # a has far better objectives but far worse CV than b.
        a = (-1000.0, -1000.0, 3000.0, -100.0)  # CV = 1.0
        b = (1000.0, 1000.0, 300.0, -100.0)      # CV = 0.1
        self.assertFalse(constraint_dominates(a, b, ROVER_T, SAT_T))
        self.assertTrue(constraint_dominates(b, a, ROVER_T, SAT_T))

    def test_infeasible_equal_cv_neither_dominates(self):
        # Both have CV = 1500/3000 = 0.5, via different constraints/objectives.
        a = (0.0, 0.0, 1500.0, -100.0)
        b = (5.0, 5.0, -100.0, 25.0)  # 25/50 = 0.5
        self.assertAlmostEqual(
            constraint_violation(a[2], a[3], ROVER_T, SAT_T),
            constraint_violation(b[2], b[3], ROVER_T, SAT_T),
        )
        self.assertFalse(constraint_dominates(a, b, ROVER_T, SAT_T))
        self.assertFalse(constraint_dominates(b, a, ROVER_T, SAT_T))

    def test_rejects_malformed_candidate_length(self):
        with self.assertRaises(ValueError):
            constraint_dominates((1.0, 2.0, 3.0), (1.0, 2.0, 3.0, 4.0), ROVER_T, SAT_T)

    def test_rejects_non_sequence_candidate(self):
        with self.assertRaises(TypeError):
            constraint_dominates(42, (1.0, 2.0, 3.0, 4.0), ROVER_T, SAT_T)

    def test_rejects_non_finite_candidate_value(self):
        with self.assertRaises(ValueError):
            constraint_dominates(
                (float("nan"), 2.0, -1.0, -1.0), (1.0, 2.0, -1.0, -1.0), ROVER_T, SAT_T
            )

    def test_rejects_invalid_thresholds(self):
        a = (1.0, 2.0, -1.0, -1.0)
        b = (2.0, 3.0, -1.0, -1.0)
        with self.assertRaises(ValueError):
            constraint_dominates(a, b, 0.0, SAT_T)
        with self.assertRaises(ValueError):
            constraint_dominates(a, b, ROVER_T, float("nan"))
        with self.assertRaises(TypeError):
            constraint_dominates(a, b, True, SAT_T)


class TestFastNonDominatedSort(unittest.TestCase):
    def test_rejects_empty_population(self):
        with self.assertRaises(ValueError):
            fast_non_dominated_sort([], ROVER_T, SAT_T)

    def test_all_feasible_mutually_non_dominated_single_front(self):
        population = [
            (1.0, 5.0, -1.0, -1.0),
            (2.0, 4.0, -1.0, -1.0),
            (3.0, 3.0, -1.0, -1.0),
            (4.0, 2.0, -1.0, -1.0),
            (5.0, 1.0, -1.0, -1.0),
        ]
        fronts = fast_non_dominated_sort(population, ROVER_T, SAT_T)
        self.assertEqual(len(fronts), 1)
        self.assertEqual(sorted(fronts[0]), list(range(5)))

    def test_known_three_front_structure(self):
        # Three "shells" built by adding a constant offset to a base
        # trade-off pair's coordinates: shell k+1's points are each
        # dominated by at least one shell-k point, while points within the
        # same shell are mutually non-dominated (hand-verified below).
        population = [
            (0.0, 2.0, -1.0, -1.0),   # 0: front 0
            (2.0, 0.0, -1.0, -1.0),   # 1: front 0
            (3.0, 5.0, -1.0, -1.0),   # 2: front 1 (dominated by 0)
            (5.0, 3.0, -1.0, -1.0),   # 3: front 1 (dominated by 1)
            (4.0, 4.0, -1.0, -1.0),   # 4: front 1 (dominated by 0 and 1)
            (6.0, 8.0, -1.0, -1.0),   # 5: front 2 (dominated by 0,1 and 2)
            (8.0, 6.0, -1.0, -1.0),   # 6: front 2 (dominated by 0,1 and 3)
        ]
        fronts = fast_non_dominated_sort(population, ROVER_T, SAT_T)
        self.assertEqual(len(fronts), 3)
        self.assertEqual(sorted(fronts[0]), [0, 1])
        self.assertEqual(sorted(fronts[1]), [2, 3, 4])
        self.assertEqual(sorted(fronts[2]), [5, 6])

    def test_feasible_individuals_always_precede_infeasible(self):
        population = [
            (10.0, 10.0, -1.0, -1.0),    # feasible, poor objectives
            (0.0, 0.0, 100.0, -1.0),     # infeasible, great objectives
            (5.0, 5.0, -1.0, -1.0),      # feasible
        ]
        fronts = fast_non_dominated_sort(population, ROVER_T, SAT_T)
        feasible_front_indices = {0, 2}
        # Every feasible individual must appear strictly before the
        # infeasible one across fronts.
        rank_of = {}
        for rank, front in enumerate(fronts):
            for idx in front:
                rank_of[idx] = rank
        for idx in feasible_front_indices:
            self.assertLess(rank_of[idx], rank_of[1])

    def test_all_infeasible_population_ranked_purely_by_cv(self):
        # CV: 0.9, 0.6, 0.3 - worst to best.
        population = [
            (0.0, 0.0, 2700.0, -1.0),   # CV = 0.9
            (0.0, 0.0, 1800.0, -1.0),   # CV = 0.6
            (0.0, 0.0, 900.0, -1.0),    # CV = 0.3
        ]
        fronts = fast_non_dominated_sort(population, ROVER_T, SAT_T)
        # Strict total order by CV -> one individual per front, best first.
        self.assertEqual(fronts, [[2], [1], [0]])

    def test_every_individual_appears_exactly_once(self):
        rng = np.random.default_rng(0)
        population = [
            (
                float(rng.uniform(-10, 10)),
                float(rng.uniform(-10, 10)),
                float(rng.uniform(-500, 500)),
                float(rng.uniform(-50, 50)),
            )
            for _ in range(40)
        ]
        fronts = fast_non_dominated_sort(population, ROVER_T, SAT_T)
        all_indices = [idx for front in fronts for idx in front]
        self.assertEqual(sorted(all_indices), list(range(40)))

    def test_input_population_is_not_modified(self):
        population = [
            (1.0, 5.0, -1.0, -1.0),
            (2.0, 4.0, -1.0, -1.0),
            (0.0, 0.0, 100.0, -1.0),
        ]
        snapshot = copy.deepcopy(population)
        fast_non_dominated_sort(population, ROVER_T, SAT_T)
        self.assertEqual(population, snapshot)

    def test_rejects_non_finite_candidate(self):
        population = [
            (1.0, 5.0, -1.0, -1.0),
            (float("inf"), 4.0, -1.0, -1.0),
        ]
        with self.assertRaises(ValueError):
            fast_non_dominated_sort(population, ROVER_T, SAT_T)

    def test_rejects_invalid_thresholds(self):
        population = [(1.0, 5.0, -1.0, -1.0), (2.0, 4.0, -1.0, -1.0)]
        with self.assertRaises(ValueError):
            fast_non_dominated_sort(population, -ROVER_T, SAT_T)

    def test_deterministic_across_repeated_calls(self):
        rng = np.random.default_rng(42)
        population = [
            (
                float(rng.uniform(-10, 10)),
                float(rng.uniform(-10, 10)),
                float(rng.uniform(-500, 500)),
                float(rng.uniform(-50, 50)),
            )
            for _ in range(25)
        ]
        first = fast_non_dominated_sort(population, ROVER_T, SAT_T)
        second = fast_non_dominated_sort(population, ROVER_T, SAT_T)
        self.assertEqual(first, second)


class TestCrowdingDistance(unittest.TestCase):
    def test_single_individual_front_is_infinite(self):
        population = [(1.0, 2.0, -1.0, -1.0)]
        distances = crowding_distance(population, [0])
        self.assertEqual(distances, {0: math.inf})

    def test_two_individual_front_both_infinite(self):
        population = [(1.0, 5.0, -1.0, -1.0), (5.0, 1.0, -1.0, -1.0)]
        distances = crowding_distance(population, [0, 1])
        self.assertEqual(distances, {0: math.inf, 1: math.inf})

    def test_known_four_point_front_exact_values(self):
        # f1 ascending, f2 descending (a clean anti-correlated front).
        population = [
            (0.0, 3.0, -1.0, -1.0),  # idx 0: boundary (min f1, max f2)
            (1.0, 2.0, -1.0, -1.0),  # idx 1
            (2.0, 1.0, -1.0, -1.0),  # idx 2
            (3.0, 0.0, -1.0, -1.0),  # idx 3: boundary (max f1, min f2)
        ]
        distances = crowding_distance(population, [0, 1, 2, 3])
        self.assertEqual(distances[0], math.inf)
        self.assertEqual(distances[3], math.inf)
        # f1 range = 3, f2 range = 3.
        # idx 1: f1 contrib (2-0)/3 + f2 contrib (1-3)/3*-1... use abs formula
        expected_1 = (2.0 - 0.0) / 3.0 + abs(1.0 - 3.0) / 3.0
        expected_2 = (3.0 - 1.0) / 3.0 + abs(0.0 - 2.0) / 3.0
        self.assertAlmostEqual(distances[1], expected_1)
        self.assertAlmostEqual(distances[2], expected_2)

    def test_degenerate_front_constant_objective_no_nan(self):
        # f1 identical across the whole front -> that objective contributes 0.
        population = [
            (5.0, 0.0, -1.0, -1.0),
            (5.0, 1.0, -1.0, -1.0),
            (5.0, 2.0, -1.0, -1.0),
        ]
        distances = crowding_distance(population, [0, 1, 2])
        for value in distances.values():
            self.assertFalse(math.isnan(value))
        # f2 boundaries still infinite.
        self.assertEqual(distances[0], math.inf)
        self.assertEqual(distances[2], math.inf)
        # Interior point's distance comes from f2 alone (f1 contributes 0).
        self.assertAlmostEqual(distances[1], (2.0 - 0.0) / 2.0)

    def test_fully_degenerate_front_all_identical_objectives(self):
        # Both objectives are constant across the whole front: neither has
        # a genuine boundary, so nothing should be infinite - every
        # individual gets exactly 0.0 (docs/NSGA2_DESIGN.md Section 5.2 /
        # the Issue 1 fix: a degenerate objective must never produce an
        # infinite boundary distance based on an arbitrary tie-break order).
        population = [
            (5.0, 5.0, -1.0, -1.0),
            (5.0, 5.0, -1.0, -1.0),
            (5.0, 5.0, -1.0, -1.0),
        ]
        distances = crowding_distance(population, [0, 1, 2])
        self.assertEqual(distances, {0: 0.0, 1: 0.0, 2: 0.0})

    def test_degenerate_objective_boundaries_not_tiebreak_artifact(self):
        # f1 is constant (degenerate) across all 4 individuals; f2 varies
        # and its genuine min/max do NOT coincide with the first/last
        # population index. Before the Issue 1 fix, the degenerate f1
        # objective's index-tie-break ordering ([0,1,2,3]) would have
        # wrongly assigned infinite distance to indices 0 and 3 (the
        # first/last by *index*, not by any real extreme value). The fix
        # must assign infinite distance only to the genuine f2 extremes
        # (indices 1 and 2 here), never to 0 and 3.
        population = [
            (7.0, 3.0, -1.0, -1.0),  # idx 0: f2 interior
            (7.0, 1.0, -1.0, -1.0),  # idx 1: f2 minimum -> genuine boundary
            (7.0, 4.0, -1.0, -1.0),  # idx 2: f2 maximum -> genuine boundary
            (7.0, 2.0, -1.0, -1.0),  # idx 3: f2 interior
        ]
        distances = crowding_distance(population, [0, 1, 2, 3])
        self.assertEqual(distances[1], math.inf)
        self.assertEqual(distances[2], math.inf)
        self.assertNotEqual(distances[0], math.inf)
        self.assertNotEqual(distances[3], math.inf)
        # f2 range = 3; f1 contributes 0 everywhere (degenerate).
        self.assertAlmostEqual(distances[3], (3.0 - 1.0) / 3.0)
        self.assertAlmostEqual(distances[0], (4.0 - 2.0) / 3.0)

    def test_single_individual_front_with_valid_objectives(self):
        # Explicit coverage (Issue 2): a valid size-1 front still returns
        # infinite distance once its objectives pass validation.
        population = [(1.0, 2.0, -1.0, -1.0)]
        distances = crowding_distance(population, [0])
        self.assertEqual(distances, {0: math.inf})

    def test_two_individual_front_with_valid_objectives(self):
        # Explicit coverage (Issue 2): a valid size-2 front still returns
        # infinite distances for both members once objectives pass
        # validation.
        population = [(1.0, 5.0, -1.0, -1.0), (5.0, 1.0, -1.0, -1.0)]
        distances = crowding_distance(population, [0, 1])
        self.assertEqual(distances, {0: math.inf, 1: math.inf})

    def test_single_individual_front_rejects_nan_objective(self):
        # Issue 2: objectives must be validated even for a size-1 front,
        # before the early return that would otherwise silently hand back
        # float('inf') for a NaN objective.
        population = [(float("nan"), 2.0, -1.0, -1.0)]
        with self.assertRaises(ValueError):
            crowding_distance(population, [0])

    def test_two_individual_front_rejects_infinite_objective(self):
        # Issue 2: same requirement for a size-2 front.
        population = [(1.0, 5.0, -1.0, -1.0), (float("inf"), 1.0, -1.0, -1.0)]
        with self.assertRaises(ValueError):
            crowding_distance(population, [0, 1])

    def test_rejects_empty_indices(self):
        with self.assertRaises(ValueError):
            crowding_distance([(1.0, 2.0, -1.0, -1.0)], [])

    def test_rejects_duplicate_indices(self):
        population = [(1.0, 2.0, -1.0, -1.0), (2.0, 3.0, -1.0, -1.0)]
        with self.assertRaises(ValueError):
            crowding_distance(population, [0, 0])

    def test_rejects_out_of_range_index(self):
        population = [(1.0, 2.0, -1.0, -1.0)]
        with self.assertRaises(ValueError):
            crowding_distance(population, [5])

    def test_rejects_bool_index(self):
        population = [(1.0, 2.0, -1.0, -1.0), (2.0, 3.0, -1.0, -1.0)]
        with self.assertRaises(TypeError):
            crowding_distance(population, [True])

    def test_rejects_non_finite_objective(self):
        population = [
            (1.0, 2.0, -1.0, -1.0),
            (float("nan"), 3.0, -1.0, -1.0),
            (3.0, 1.0, -1.0, -1.0),
        ]
        with self.assertRaises(ValueError):
            crowding_distance(population, [0, 1, 2])

    def test_deterministic_across_repeated_calls(self):
        rng = np.random.default_rng(7)
        population = [
            (float(rng.uniform(-10, 10)), float(rng.uniform(-10, 10)), -1.0, -1.0)
            for _ in range(15)
        ]
        indices = list(range(15))
        first = crowding_distance(population, indices)
        second = crowding_distance(population, indices)
        self.assertEqual(first, second)

    def test_input_population_is_not_modified(self):
        population = [
            (1.0, 2.0, -1.0, -1.0),
            (2.0, 3.0, -1.0, -1.0),
            (3.0, 1.0, -1.0, -1.0),
        ]
        snapshot = copy.deepcopy(population)
        crowding_distance(population, [0, 1, 2])
        self.assertEqual(population, snapshot)


class TestEdgeCaseChromosomeIndependence(unittest.TestCase):
    """These functions must not require, or be affected by, chromosomes -
    only (f1, f2, c1, c2) tuples. No evaluator import anywhere in this
    module.

    A static source check is used (rather than inspecting ``sys.modules``)
    because other test files in this project's suite do legitimately
    import the real evaluator for their own smoke tests; checking the
    shared process-wide module cache would make this test's outcome depend
    on test execution order instead of on this module's own source.
    """

    def test_source_has_no_evaluator_import(self):
        import inspect
        import re

        import optimizer.nsga2_sorting as mod

        source = inspect.getsource(mod)
        # Match actual import statements only (not mentions of the module
        # inside docstrings/comments, which this file legitimately has).
        self.assertIsNone(re.search(r"^\s*(import|from)\s+evaluator\b", source, re.MULTILINE))


if __name__ == "__main__":
    unittest.main()
