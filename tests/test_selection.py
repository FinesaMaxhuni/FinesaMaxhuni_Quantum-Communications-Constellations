"""Unit tests for optimizer/selection.py.

All test data is synthetic/hand-built (f1, f2, c1, c2) tuples and
hand-built rank/distance arrays - the official evaluator is never imported
or instantiated here. Run from the project root:

    python -m unittest tests.test_selection -v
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

from optimizer.nsga2_sorting import crowding_distance, fast_non_dominated_sort
from optimizer.selection import (
    assign_ranks_and_crowding,
    binary_tournament_selection,
    environmental_selection,
)

ROVER_T = 3000.0
SAT_T = 50.0

# Three "shells" of mutually non-dominated feasible individuals; each shell
# is dominated by the one before it. Hand-verified front structure:
#   front 0 = {0, 1}, front 1 = {2, 3, 4}, front 2 = {5, 6}
# (identical construction to tests/test_nsga2_sorting.py's known-structure
# population, reused here so the two modules are exercised consistently.)
SHELLS = [
    (0.0, 2.0, -1.0, -1.0),   # 0: front 0
    (2.0, 0.0, -1.0, -1.0),   # 1: front 0
    (3.0, 5.0, -1.0, -1.0),   # 2: front 1
    (5.0, 3.0, -1.0, -1.0),   # 3: front 1
    (4.0, 4.0, -1.0, -1.0),   # 4: front 1 (the only interior point anywhere)
    (6.0, 8.0, -1.0, -1.0),   # 5: front 2
    (8.0, 6.0, -1.0, -1.0),   # 6: front 2
]


# ---------------------------------------------------------------------------
# assign_ranks_and_crowding
# ---------------------------------------------------------------------------


class TestAssignRanksAndCrowding(unittest.TestCase):
    def test_known_three_front_ranks(self):
        ranks, _ = assign_ranks_and_crowding(SHELLS, ROVER_T, SAT_T)
        self.assertEqual(ranks, [0, 0, 1, 1, 1, 2, 2])

    def test_known_three_front_distances(self):
        _, distances = assign_ranks_and_crowding(SHELLS, ROVER_T, SAT_T)
        # Fronts of size 2 give both members an infinite distance; the
        # 3-member front 1 has exactly one interior point (index 4).
        self.assertEqual(distances[0], math.inf)
        self.assertEqual(distances[1], math.inf)
        self.assertEqual(distances[2], math.inf)
        self.assertEqual(distances[3], math.inf)
        self.assertAlmostEqual(distances[4], 2.0)
        self.assertEqual(distances[5], math.inf)
        self.assertEqual(distances[6], math.inf)

    def test_distances_agree_with_direct_per_front_call(self):
        # The function must be pure composition of the sorting module, not
        # a parallel reimplementation: compare side by side.
        ranks, distances = assign_ranks_and_crowding(SHELLS, ROVER_T, SAT_T)
        fronts = fast_non_dominated_sort(SHELLS, ROVER_T, SAT_T)
        for rank, front in enumerate(fronts):
            expected = crowding_distance(SHELLS, front)
            for index in front:
                self.assertEqual(ranks[index], rank)
                self.assertEqual(distances[index], expected[index])

    def test_feasible_individuals_rank_before_infeasible(self):
        population = [
            (10.0, 10.0, -1.0, -1.0),   # feasible, poor objectives
            (0.0, 0.0, 100.0, -1.0),    # infeasible, excellent objectives
            (5.0, 5.0, -1.0, -1.0),     # feasible
        ]
        ranks, _ = assign_ranks_and_crowding(population, ROVER_T, SAT_T)
        self.assertLess(ranks[0], ranks[1])
        self.assertLess(ranks[2], ranks[1])

    def test_single_individual_population(self):
        ranks, distances = assign_ranks_and_crowding(
            [(1.0, 2.0, -1.0, -1.0)], ROVER_T, SAT_T
        )
        self.assertEqual(ranks, [0])
        self.assertEqual(distances, [math.inf])

    def test_all_identical_objectives_single_front_zero_distances(self):
        population = [(5.0, 5.0, -1.0, -1.0)] * 3
        ranks, distances = assign_ranks_and_crowding(population, ROVER_T, SAT_T)
        self.assertEqual(ranks, [0, 0, 0])
        # Both objectives are degenerate across the front, so neither has a
        # meaningful boundary and every distance is exactly 0.0.
        self.assertEqual(distances, [0.0, 0.0, 0.0])

    def test_every_index_receives_a_rank_and_distance(self):
        rng = np.random.default_rng(0)
        population = [
            (
                float(rng.uniform(-5, 5)),
                float(rng.uniform(-5, 5)),
                float(rng.uniform(-200, 200)),
                float(rng.uniform(-30, 30)),
            )
            for _ in range(30)
        ]
        ranks, distances = assign_ranks_and_crowding(population, ROVER_T, SAT_T)
        self.assertEqual(len(ranks), 30)
        self.assertEqual(len(distances), 30)
        self.assertTrue(all(isinstance(r, int) for r in ranks))
        self.assertTrue(all(not math.isnan(d) for d in distances))

    def test_input_population_not_modified(self):
        snapshot = copy.deepcopy(SHELLS)
        assign_ranks_and_crowding(SHELLS, ROVER_T, SAT_T)
        self.assertEqual(SHELLS, snapshot)

    def test_deterministic_across_repeated_calls(self):
        self.assertEqual(
            assign_ranks_and_crowding(SHELLS, ROVER_T, SAT_T),
            assign_ranks_and_crowding(SHELLS, ROVER_T, SAT_T),
        )

    def test_rejects_empty_population(self):
        with self.assertRaises(ValueError):
            assign_ranks_and_crowding([], ROVER_T, SAT_T)

    def test_rejects_non_finite_objective(self):
        with self.assertRaises(ValueError):
            assign_ranks_and_crowding(
                [(float("nan"), 1.0, -1.0, -1.0)], ROVER_T, SAT_T
            )

    def test_rejects_invalid_threshold(self):
        with self.assertRaises(ValueError):
            assign_ranks_and_crowding(SHELLS, 0.0, SAT_T)


# ---------------------------------------------------------------------------
# binary_tournament_selection
# ---------------------------------------------------------------------------


class TestBinaryTournamentSelection(unittest.TestCase):
    def test_returns_requested_number_of_indices_in_range(self):
        rng = np.random.default_rng(0)
        selected = binary_tournament_selection(rng, [0, 1, 1], [1.0, 1.0, 1.0], 20)
        self.assertEqual(len(selected), 20)
        self.assertTrue(all(0 <= i < 3 for i in selected))
        self.assertTrue(all(isinstance(i, int) for i in selected))

    def test_lower_rank_wins(self):
        # With 2 individuals sampled with replacement, the worse-ranked one
        # can only win when it is drawn twice (probability 1/4), so the
        # better-ranked index must dominate the counts by a wide margin.
        rng = np.random.default_rng(42)
        selected = binary_tournament_selection(rng, [0, 1], [1.0, 1.0], 1000)
        count_better = selected.count(0)
        count_worse = selected.count(1)
        self.assertEqual(count_better + count_worse, 1000)
        self.assertGreater(count_better, count_worse)
        self.assertGreater(count_better, 600)   # expected ~750
        self.assertLess(count_worse, 400)       # expected ~250

    def test_higher_crowding_distance_wins_on_equal_rank(self):
        rng = np.random.default_rng(42)
        selected = binary_tournament_selection(rng, [0, 0], [5.0, 1.0], 1000)
        self.assertGreater(selected.count(0), 600)
        self.assertLess(selected.count(1), 400)

    def test_infinite_distance_beats_finite_on_equal_rank(self):
        rng = np.random.default_rng(7)
        selected = binary_tournament_selection(
            rng, [0, 0], [math.inf, 3.0], 1000
        )
        self.assertGreater(selected.count(0), 600)

    def test_full_tie_uses_random_tie_break(self):
        # Equal rank AND equal distance: the winner must come from the rng,
        # so both indices appear and the split is roughly even.
        rng = np.random.default_rng(42)
        selected = binary_tournament_selection(rng, [0, 0], [1.0, 1.0], 1000)
        self.assertGreater(selected.count(0), 0)
        self.assertGreater(selected.count(1), 0)
        self.assertGreater(selected.count(0), 400)
        self.assertLess(selected.count(0), 600)

    def test_full_tie_on_infinite_distances_still_resolves(self):
        rng = np.random.default_rng(1)
        selected = binary_tournament_selection(
            rng, [0, 0], [math.inf, math.inf], 500
        )
        self.assertEqual(len(selected), 500)
        self.assertGreater(selected.count(0), 0)
        self.assertGreater(selected.count(1), 0)

    def test_rank_dominates_crowding_distance(self):
        # A worse rank must lose even with a hugely better crowding
        # distance - rank is the primary key.
        rng = np.random.default_rng(3)
        selected = binary_tournament_selection(
            rng, [0, 1], [0.0, math.inf], 1000
        )
        self.assertGreater(selected.count(0), 600)

    def test_single_individual_population(self):
        rng = np.random.default_rng(0)
        self.assertEqual(
            binary_tournament_selection(rng, [0], [math.inf], 5), [0, 0, 0, 0, 0]
        )

    def test_n_select_may_exceed_population_size(self):
        rng = np.random.default_rng(0)
        selected = binary_tournament_selection(rng, [0, 0], [1.0, 1.0], 50)
        self.assertEqual(len(selected), 50)

    def test_reproducible_with_same_seed(self):
        a = binary_tournament_selection(
            np.random.default_rng(99), [0, 1, 1, 2], [1.0, 2.0, 3.0, 4.0], 100
        )
        b = binary_tournament_selection(
            np.random.default_rng(99), [0, 1, 1, 2], [1.0, 2.0, 3.0, 4.0], 100
        )
        self.assertEqual(a, b)

    def test_different_seeds_diverge(self):
        a = binary_tournament_selection(
            np.random.default_rng(1), [0, 0, 0, 0], [1.0, 1.0, 1.0, 1.0], 100
        )
        b = binary_tournament_selection(
            np.random.default_rng(2), [0, 0, 0, 0], [1.0, 1.0, 1.0, 1.0], 100
        )
        self.assertNotEqual(a, b)

    def test_accepts_infinite_distances(self):
        rng = np.random.default_rng(0)
        selected = binary_tournament_selection(
            rng, [0, 0], [math.inf, math.inf], 10
        )
        self.assertEqual(len(selected), 10)

    def test_rejects_invalid_rng(self):
        with self.assertRaises(TypeError):
            binary_tournament_selection(None, [0, 1], [1.0, 1.0], 5)
        with self.assertRaises(TypeError):
            binary_tournament_selection(
                np.random.RandomState(0), [0, 1], [1.0, 1.0], 5
            )

    def test_rejects_mismatched_array_lengths(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            binary_tournament_selection(rng, [0, 1], [1.0], 5)

    def test_rejects_empty_arrays(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            binary_tournament_selection(rng, [], [], 5)

    def test_rejects_non_sequence_arrays(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(TypeError):
            binary_tournament_selection(rng, "01", [1.0, 1.0], 5)

    def test_rejects_bool_rank(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(TypeError):
            binary_tournament_selection(rng, [True, 1], [1.0, 1.0], 5)

    def test_rejects_float_rank(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(TypeError):
            binary_tournament_selection(rng, [0.5, 1], [1.0, 1.0], 5)

    def test_rejects_negative_rank(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            binary_tournament_selection(rng, [-1, 1], [1.0, 1.0], 5)

    def test_rejects_nan_distance(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            binary_tournament_selection(rng, [0, 0], [float("nan"), 1.0], 5)

    def test_rejects_negative_infinite_distance(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            binary_tournament_selection(rng, [0, 0], [-math.inf, 1.0], 5)

    def test_rejects_bool_distance(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(TypeError):
            binary_tournament_selection(rng, [0, 0], [True, 1.0], 5)

    def test_rejects_invalid_n_select(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            binary_tournament_selection(rng, [0, 0], [1.0, 1.0], 0)
        with self.assertRaises(ValueError):
            binary_tournament_selection(rng, [0, 0], [1.0, 1.0], -3)
        with self.assertRaises(TypeError):
            binary_tournament_selection(rng, [0, 0], [1.0, 1.0], 2.5)
        with self.assertRaises(TypeError):
            binary_tournament_selection(rng, [0, 0], [1.0, 1.0], True)


# ---------------------------------------------------------------------------
# environmental_selection
# ---------------------------------------------------------------------------


class TestEnvironmentalSelection(unittest.TestCase):
    def test_selects_exactly_one_whole_front(self):
        selected = environmental_selection(SHELLS, 2, ROVER_T, SAT_T)
        self.assertEqual(sorted(selected), [0, 1])

    def test_selects_exactly_two_whole_fronts(self):
        selected = environmental_selection(SHELLS, 5, ROVER_T, SAT_T)
        self.assertEqual(sorted(selected), [0, 1, 2, 3, 4])

    def test_partial_front_truncation_prefers_highest_crowding_distance(self):
        # front 0 = {0, 1} fills 2 slots; the 3rd must come from front 1,
        # whose distances are inf (index 2), inf (index 3) and 2.0
        # (index 4). The interior point 4 must therefore NOT be chosen, and
        # the inf-vs-inf tie is broken deterministically by lowest index.
        selected = environmental_selection(SHELLS, 3, ROVER_T, SAT_T)
        self.assertEqual(len(selected), 3)
        self.assertEqual(sorted(selected), [0, 1, 2])
        self.assertNotIn(4, selected)

    def test_partial_front_truncation_to_four(self):
        selected = environmental_selection(SHELLS, 4, ROVER_T, SAT_T)
        self.assertEqual(sorted(selected), [0, 1, 2, 3])
        self.assertNotIn(4, selected)

    def test_exact_population_size_for_every_requested_size(self):
        for n_select in range(1, len(SHELLS) + 1):
            selected = environmental_selection(SHELLS, n_select, ROVER_T, SAT_T)
            self.assertEqual(len(selected), n_select)
            self.assertEqual(len(set(selected)), n_select)  # no duplicates
            self.assertTrue(all(0 <= i < len(SHELLS) for i in selected))

    def test_selecting_whole_population_returns_every_index(self):
        selected = environmental_selection(SHELLS, len(SHELLS), ROVER_T, SAT_T)
        self.assertEqual(sorted(selected), list(range(len(SHELLS))))

    def test_fronts_are_returned_in_rank_order(self):
        selected = environmental_selection(SHELLS, 5, ROVER_T, SAT_T)
        # Front 0's members must appear before front 1's members.
        self.assertEqual(sorted(selected[:2]), [0, 1])

    def test_elitism_all_parents_survive_when_they_dominate_offspring(self):
        parents = [
            (0.0, 2.0, -1.0, -1.0),
            (2.0, 0.0, -1.0, -1.0),
            (1.0, 1.0, -1.0, -1.0),
        ]
        offspring = [
            (5.0, 7.0, -1.0, -1.0),
            (7.0, 5.0, -1.0, -1.0),
            (6.0, 6.0, -1.0, -1.0),
        ]
        combined = parents + offspring
        selected = environmental_selection(combined, 3, ROVER_T, SAT_T)
        self.assertEqual(sorted(selected), [0, 1, 2])

    def test_feasible_individuals_survive_over_infeasible(self):
        population = [
            (10.0, 10.0, -1.0, -1.0),   # feasible, poor objectives
            (0.0, 0.0, 100.0, -1.0),    # infeasible, excellent objectives
            (9.0, 9.0, -1.0, -1.0),     # feasible
            (0.0, 0.0, -1.0, 40.0),     # infeasible
        ]
        selected = environmental_selection(population, 2, ROVER_T, SAT_T)
        self.assertEqual(sorted(selected), [0, 2])

    def test_all_infeasible_population_selects_lowest_constraint_violation(self):
        population = [
            (0.0, 0.0, 2700.0, -1.0),   # CV = 0.9
            (0.0, 0.0, 1800.0, -1.0),   # CV = 0.6
            (0.0, 0.0, 900.0, -1.0),    # CV = 0.3  <- best
        ]
        self.assertEqual(environmental_selection(population, 1, ROVER_T, SAT_T), [2])

    def test_input_population_not_modified(self):
        snapshot = copy.deepcopy(SHELLS)
        environmental_selection(SHELLS, 3, ROVER_T, SAT_T)
        self.assertEqual(SHELLS, snapshot)

    def test_deterministic_across_repeated_calls(self):
        first = environmental_selection(SHELLS, 3, ROVER_T, SAT_T)
        second = environmental_selection(SHELLS, 3, ROVER_T, SAT_T)
        self.assertEqual(first, second)

    def test_works_on_a_larger_mixed_population(self):
        rng = np.random.default_rng(5)
        population = [
            (
                float(rng.uniform(0, 10)),
                float(rng.uniform(0, 10)),
                float(rng.uniform(-500, 500)),
                float(rng.uniform(-50, 50)),
            )
            for _ in range(60)
        ]
        selected = environmental_selection(population, 30, ROVER_T, SAT_T)
        self.assertEqual(len(selected), 30)
        self.assertEqual(len(set(selected)), 30)

    def test_rejects_n_select_above_population_size(self):
        with self.assertRaises(ValueError):
            environmental_selection(SHELLS, len(SHELLS) + 1, ROVER_T, SAT_T)

    def test_rejects_invalid_n_select(self):
        with self.assertRaises(ValueError):
            environmental_selection(SHELLS, 0, ROVER_T, SAT_T)
        with self.assertRaises(ValueError):
            environmental_selection(SHELLS, -2, ROVER_T, SAT_T)
        with self.assertRaises(TypeError):
            environmental_selection(SHELLS, 2.0, ROVER_T, SAT_T)
        with self.assertRaises(TypeError):
            environmental_selection(SHELLS, True, ROVER_T, SAT_T)

    def test_rejects_empty_population(self):
        with self.assertRaises(ValueError):
            environmental_selection([], 1, ROVER_T, SAT_T)

    def test_rejects_malformed_population(self):
        with self.assertRaises(ValueError):
            environmental_selection(
                [(1.0, 2.0, -1.0, -1.0), (float("inf"), 2.0, -1.0, -1.0)],
                1, ROVER_T, SAT_T,
            )

    def test_rejects_invalid_thresholds(self):
        with self.assertRaises(ValueError):
            environmental_selection(SHELLS, 2, -ROVER_T, SAT_T)


class TestNoEvaluatorImport(unittest.TestCase):
    """optimizer/selection.py must never import the official evaluator.

    A static source check is used (rather than inspecting ``sys.modules``)
    because other test files in this project's suite do legitimately import
    the real evaluator for their own smoke tests.
    """

    def test_source_has_no_evaluator_import(self):
        import inspect
        import re

        import optimizer.selection as mod

        source = inspect.getsource(mod)
        self.assertIsNone(
            re.search(r"^\s*(import|from)\s+evaluator\b", source, re.MULTILINE)
        )


if __name__ == "__main__":
    unittest.main()
