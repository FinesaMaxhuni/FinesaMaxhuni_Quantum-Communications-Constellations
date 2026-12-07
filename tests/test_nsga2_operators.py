"""Unit tests for optimizer/nsga2_operators.py.

All test data is synthetic/hand-built bounds and chromosomes - the official
evaluator is never imported or instantiated here. Run from the project
root:

    python -m unittest tests.test_nsga2_operators -v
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

from optimizer.nsga2_operators import (
    crossover,
    integer_reset_mutation,
    mutate,
    polynomial_mutation,
    sbx_crossover,
    uniform_integer_crossover,
)

# Small synthetic continuous bounds (2 genes), used across the pure SBX /
# polynomial-mutation tests.
CONT_LB = [0.0, -5.0]
CONT_UB = [10.0, 5.0]

# Small synthetic mixed bounds (2 continuous + 2 integer genes), used for
# the chromosome-level crossover()/mutate() tests.
MIXED_LB = [0.0, -5.0, 0, 0]
MIXED_UB = [10.0, 5.0, 3, 3]
MIXED_N_INT = 2


# ---------------------------------------------------------------------------
# SBX crossover (continuous genes)
# ---------------------------------------------------------------------------


class TestSBXCrossover(unittest.TestCase):
    def test_equal_parents_returns_exact_values(self):
        rng = np.random.default_rng(0)
        parent = [3.0, -1.0]
        child_a, child_b = sbx_crossover(rng, parent, parent, CONT_LB, CONT_UB, 15.0)
        self.assertEqual(child_a, parent)
        self.assertEqual(child_b, parent)

    def test_children_within_bounds_many_trials(self):
        rng = np.random.default_rng(1)
        for _ in range(500):
            a = [rng.uniform(lo, hi) for lo, hi in zip(CONT_LB, CONT_UB)]
            b = [rng.uniform(lo, hi) for lo, hi in zip(CONT_LB, CONT_UB)]
            child_a, child_b = sbx_crossover(rng, a, b, CONT_LB, CONT_UB, 15.0)
            for child in (child_a, child_b):
                for i, value in enumerate(child):
                    self.assertTrue(math.isfinite(value))
                    self.assertGreaterEqual(value, CONT_LB[i])
                    self.assertLessEqual(value, CONT_UB[i])

    def test_parents_at_lower_and_upper_bounds(self):
        rng = np.random.default_rng(2)
        parent_a = [CONT_LB[0], CONT_UB[1]]
        parent_b = [CONT_UB[0], CONT_LB[1]]
        for _ in range(100):
            child_a, child_b = sbx_crossover(rng, parent_a, parent_b, CONT_LB, CONT_UB, 15.0)
            for child in (child_a, child_b):
                for i, value in enumerate(child):
                    self.assertTrue(math.isfinite(value))
                    self.assertGreaterEqual(value, CONT_LB[i])
                    self.assertLessEqual(value, CONT_UB[i])

    def test_fixed_width_bound_no_division_by_zero(self):
        rng = np.random.default_rng(3)
        lb, ub = [5.0], [5.0]
        child_a, child_b = sbx_crossover(rng, [5.0], [5.0], lb, ub, 15.0)
        self.assertEqual(child_a, [5.0])
        self.assertEqual(child_b, [5.0])

    def test_reproducibility_with_same_seed(self):
        a = [1.0, -2.0]
        b = [8.0, 4.0]
        rng_a = np.random.default_rng(42)
        rng_b = np.random.default_rng(42)
        child_a1, child_b1 = sbx_crossover(rng_a, a, b, CONT_LB, CONT_UB, 15.0)
        child_a2, child_b2 = sbx_crossover(rng_b, a, b, CONT_LB, CONT_UB, 15.0)
        self.assertEqual(child_a1, child_a2)
        self.assertEqual(child_b1, child_b2)

    def test_different_seeds_produce_different_children(self):
        a = [1.0, -2.0]
        b = [8.0, 4.0]
        rng_a = np.random.default_rng(1)
        rng_b = np.random.default_rng(2)
        child_a1, _ = sbx_crossover(rng_a, a, b, CONT_LB, CONT_UB, 15.0)
        child_a2, _ = sbx_crossover(rng_b, a, b, CONT_LB, CONT_UB, 15.0)
        self.assertNotEqual(child_a1, child_a2)

    def test_parents_not_modified(self):
        a = [1.0, -2.0]
        b = [8.0, 4.0]
        a_snapshot, b_snapshot = list(a), list(b)
        rng = np.random.default_rng(5)
        sbx_crossover(rng, a, b, CONT_LB, CONT_UB, 15.0)
        self.assertEqual(a, a_snapshot)
        self.assertEqual(b, b_snapshot)

    def test_children_are_python_floats(self):
        rng = np.random.default_rng(6)
        child_a, child_b = sbx_crossover(rng, [1.0, -2.0], [8.0, 4.0], CONT_LB, CONT_UB, 15.0)
        for child in (child_a, child_b):
            for value in child:
                self.assertIsInstance(value, float)

    def test_rejects_mismatched_bounds_length(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            sbx_crossover(rng, [1.0, 2.0], [1.0, 2.0], [0.0], [1.0, 2.0], 15.0)

    def test_rejects_lower_bound_above_upper_bound(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            sbx_crossover(rng, [0.5, 0.0], [0.5, 0.0], [0.0, 5.0], [1.0, 1.0], 15.0)

    def test_rejects_non_finite_bounds(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            sbx_crossover(rng, [0.5], [0.5], [float("nan")], [1.0], 15.0)

    def test_rejects_malformed_parent_length(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            sbx_crossover(rng, [1.0], [1.0, 2.0], CONT_LB, CONT_UB, 15.0)

    def test_rejects_non_finite_parent_value(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            sbx_crossover(rng, [float("inf"), 0.0], [1.0, 0.0], CONT_LB, CONT_UB, 15.0)

    def test_rejects_bool_parent_value(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(TypeError):
            sbx_crossover(rng, [True, 0.0], [1.0, 0.0], CONT_LB, CONT_UB, 15.0)

    def test_rejects_non_list_tuple_parent(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(TypeError):
            sbx_crossover(rng, "bad", [1.0, 0.0], CONT_LB, CONT_UB, 15.0)

    def test_rejects_invalid_eta_c(self):
        rng = np.random.default_rng(0)
        for bad_eta in (0.0, -1.0, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                sbx_crossover(rng, [1.0, 0.0], [2.0, 1.0], CONT_LB, CONT_UB, bad_eta)
        with self.assertRaises(TypeError):
            sbx_crossover(rng, [1.0, 0.0], [2.0, 1.0], CONT_LB, CONT_UB, "15")
        with self.assertRaises(TypeError):
            sbx_crossover(rng, [1.0, 0.0], [2.0, 1.0], CONT_LB, CONT_UB, True)

    def test_rejects_invalid_rng(self):
        with self.assertRaises(TypeError):
            sbx_crossover(None, [1.0, 0.0], [2.0, 1.0], CONT_LB, CONT_UB, 15.0)
        with self.assertRaises(TypeError):
            sbx_crossover(np.random.RandomState(0), [1.0, 0.0], [2.0, 1.0], CONT_LB, CONT_UB, 15.0)

    def test_rejects_first_parent_below_lower_bound(self):
        rng = np.random.default_rng(0)
        # CONT_LB[0] == 0.0; -0.5 is below it.
        with self.assertRaises(ValueError):
            sbx_crossover(rng, [-0.5, 0.0], [1.0, 0.0], CONT_LB, CONT_UB, 15.0)

    def test_rejects_second_parent_above_upper_bound(self):
        rng = np.random.default_rng(0)
        # CONT_UB[0] == 10.0; 10.5 is above it.
        with self.assertRaises(ValueError):
            sbx_crossover(rng, [1.0, 0.0], [10.5, 0.0], CONT_LB, CONT_UB, 15.0)

    def test_invalid_input_does_not_consume_rng_state(self):
        rng = np.random.default_rng(123)
        with self.assertRaises(ValueError):
            sbx_crossover(rng, [-0.5, 0.0], [1.0, 0.0], CONT_LB, CONT_UB, 15.0)
        # No draw should have happened before the ValueError: the next draw
        # from this rng must match the very first draw of a fresh,
        # identically-seeded Generator.
        rng_fresh = np.random.default_rng(123)
        self.assertEqual(rng.random(), rng_fresh.random())


# ---------------------------------------------------------------------------
# Uniform integer crossover
# ---------------------------------------------------------------------------


class TestUniformIntegerCrossover(unittest.TestCase):
    def test_always_swap_exchanges_values(self):
        rng = np.random.default_rng(0)
        a, b = [1, 2, 3], [9, 8, 7]
        child_a, child_b = uniform_integer_crossover(rng, a, b, p_swap=1.0)
        self.assertEqual(child_a, b)
        self.assertEqual(child_b, a)

    def test_never_swap_keeps_values(self):
        rng = np.random.default_rng(0)
        a, b = [1, 2, 3], [9, 8, 7]
        child_a, child_b = uniform_integer_crossover(rng, a, b, p_swap=0.0)
        self.assertEqual(child_a, a)
        self.assertEqual(child_b, b)

    def test_children_are_python_ints_never_bool(self):
        rng = np.random.default_rng(0)
        child_a, child_b = uniform_integer_crossover(rng, [1, 2], [3, 4], p_swap=0.5)
        for child in (child_a, child_b):
            for value in child:
                self.assertIsInstance(value, int)
                self.assertNotIsInstance(value, bool)

    def test_each_gene_is_one_parents_value_and_children_are_complementary(self):
        rng = np.random.default_rng(7)
        a = list(range(0, 100, 2))
        b = list(range(1, 101, 2))
        for _ in range(50):
            child_a, child_b = uniform_integer_crossover(rng, a, b, p_swap=0.5)
            for i in range(len(a)):
                self.assertIn(child_a[i], (a[i], b[i]))
                # The two children must be complementary at every gene.
                self.assertEqual({child_a[i], child_b[i]}, {a[i], b[i]})

    def test_reproducibility_with_same_seed(self):
        a, b = [1, 2, 3, 4], [5, 6, 7, 8]
        rng_a = np.random.default_rng(42)
        rng_b = np.random.default_rng(42)
        result_a = uniform_integer_crossover(rng_a, a, b)
        result_b = uniform_integer_crossover(rng_b, a, b)
        self.assertEqual(result_a, result_b)

    def test_parents_not_modified(self):
        a, b = [1, 2, 3], [9, 8, 7]
        a_snapshot, b_snapshot = list(a), list(b)
        rng = np.random.default_rng(0)
        uniform_integer_crossover(rng, a, b, p_swap=0.5)
        self.assertEqual(a, a_snapshot)
        self.assertEqual(b, b_snapshot)

    def test_empty_chromosome_allowed(self):
        rng = np.random.default_rng(0)
        child_a, child_b = uniform_integer_crossover(rng, [], [])
        self.assertEqual(child_a, [])
        self.assertEqual(child_b, [])

    def test_rejects_mismatched_length(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            uniform_integer_crossover(rng, [1, 2], [1, 2, 3])

    def test_rejects_non_integer_values(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(TypeError):
            uniform_integer_crossover(rng, [1.5, 2], [1, 2])

    def test_rejects_bool_values(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(TypeError):
            uniform_integer_crossover(rng, [True, 2], [1, 2])

    def test_rejects_invalid_p_swap(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            uniform_integer_crossover(rng, [1, 2], [3, 4], p_swap=1.5)
        with self.assertRaises(ValueError):
            uniform_integer_crossover(rng, [1, 2], [3, 4], p_swap=-0.1)

    def test_rejects_invalid_rng(self):
        with self.assertRaises(TypeError):
            uniform_integer_crossover(None, [1, 2], [3, 4])


# ---------------------------------------------------------------------------
# Polynomial mutation (continuous genes)
# ---------------------------------------------------------------------------


class TestPolynomialMutation(unittest.TestCase):
    def test_probability_zero_leaves_chromosome_unchanged(self):
        rng = np.random.default_rng(0)
        original = [3.0, -1.0]
        mutated = polynomial_mutation(rng, original, CONT_LB, CONT_UB, 20.0, 0.0)
        self.assertEqual(mutated, original)

    def test_probability_one_within_bounds_and_finite(self):
        rng = np.random.default_rng(1)
        for _ in range(500):
            original = [rng.uniform(lo, hi) for lo, hi in zip(CONT_LB, CONT_UB)]
            mutated = polynomial_mutation(rng, original, CONT_LB, CONT_UB, 20.0, 1.0)
            for i, value in enumerate(mutated):
                self.assertTrue(math.isfinite(value))
                self.assertGreaterEqual(value, CONT_LB[i])
                self.assertLessEqual(value, CONT_UB[i])

    def test_fixed_width_bound_unchanged_no_division_by_zero(self):
        rng = np.random.default_rng(2)
        mutated = polynomial_mutation(rng, [5.0], [5.0], [5.0], 20.0, 1.0)
        self.assertEqual(mutated, [5.0])

    def test_reproducibility_with_same_seed(self):
        original = [3.0, -1.0]
        rng_a = np.random.default_rng(42)
        rng_b = np.random.default_rng(42)
        mutated_a = polynomial_mutation(rng_a, original, CONT_LB, CONT_UB, 20.0, 0.5)
        mutated_b = polynomial_mutation(rng_b, original, CONT_LB, CONT_UB, 20.0, 0.5)
        self.assertEqual(mutated_a, mutated_b)

    def test_original_not_modified(self):
        original = [3.0, -1.0]
        snapshot = list(original)
        rng = np.random.default_rng(3)
        polynomial_mutation(rng, original, CONT_LB, CONT_UB, 20.0, 1.0)
        self.assertEqual(original, snapshot)

    def test_returns_python_floats(self):
        rng = np.random.default_rng(4)
        mutated = polynomial_mutation(rng, [3.0, -1.0], CONT_LB, CONT_UB, 20.0, 1.0)
        for value in mutated:
            self.assertIsInstance(value, float)

    def test_rejects_invalid_probability(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            polynomial_mutation(rng, [3.0, -1.0], CONT_LB, CONT_UB, 20.0, 1.5)
        with self.assertRaises(ValueError):
            polynomial_mutation(rng, [3.0, -1.0], CONT_LB, CONT_UB, 20.0, -0.1)

    def test_rejects_invalid_eta_m(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            polynomial_mutation(rng, [3.0, -1.0], CONT_LB, CONT_UB, 0.0, 0.5)
        with self.assertRaises(TypeError):
            polynomial_mutation(rng, [3.0, -1.0], CONT_LB, CONT_UB, True, 0.5)

    def test_rejects_malformed_chromosome(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            polynomial_mutation(rng, [3.0], CONT_LB, CONT_UB, 20.0, 0.5)

    def test_rejects_non_finite_value(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            polynomial_mutation(rng, [float("nan"), -1.0], CONT_LB, CONT_UB, 20.0, 0.5)

    def test_rejects_invalid_bounds(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            polynomial_mutation(rng, [3.0, -1.0], [0.0, 5.0], [1.0, 1.0], 20.0, 0.5)

    def test_rejects_invalid_rng(self):
        with self.assertRaises(TypeError):
            polynomial_mutation(None, [3.0, -1.0], CONT_LB, CONT_UB, 20.0, 0.5)

    def test_rejects_out_of_bounds_input_even_with_zero_probability(self):
        # CONT_UB[0] == 10.0; 11.0 is above it. p_mutation=0.0 must not
        # bypass this check - validation is unconditional.
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            polynomial_mutation(rng, [11.0, 0.0], CONT_LB, CONT_UB, 20.0, 0.0)

    def test_invalid_input_does_not_consume_rng_state(self):
        rng = np.random.default_rng(99)
        with self.assertRaises(ValueError):
            polynomial_mutation(rng, [11.0, 0.0], CONT_LB, CONT_UB, 20.0, 0.0)
        rng_fresh = np.random.default_rng(99)
        self.assertEqual(rng.random(), rng_fresh.random())


# ---------------------------------------------------------------------------
# Integer reset mutation
# ---------------------------------------------------------------------------


class TestIntegerResetMutation(unittest.TestCase):
    def test_probability_zero_leaves_chromosome_unchanged(self):
        rng = np.random.default_rng(0)
        original = [1, 2, 3]
        mutated = integer_reset_mutation(rng, original, [0, 0, 0], [5, 5, 5], 0.0)
        self.assertEqual(mutated, original)

    def test_probability_one_uses_inclusive_resampling(self):
        # Deterministic replay, mirroring tests/test_initialization.py's
        # own technique: with p_mutation=1.0, every gene is selected (one
        # rng.random() draw, always < 1.0) and then resampled via exactly
        # one inclusive rng.integers(low, high + 1) call, in gene order.
        lb, ub = [0, 10, -5], [5, 10, 5]
        seed = 11
        rng_impl = np.random.default_rng(seed)
        mutated = integer_reset_mutation(rng_impl, [1, 10, 0], lb, ub, 1.0)

        rng_ref = np.random.default_rng(seed)
        expected = []
        for lo, hi in zip(lb, ub):
            rng_ref.random()  # selection draw (always "selected" at p=1.0)
            expected.append(int(rng_ref.integers(lo, hi + 1)))

        self.assertEqual(mutated, expected)

    def test_within_inclusive_bounds_many_trials(self):
        rng = np.random.default_rng(1)
        lb, ub = [0, -3], [9, 3]
        for _ in range(500):
            original = [int(rng.integers(lo, hi + 1)) for lo, hi in zip(lb, ub)]
            mutated = integer_reset_mutation(rng, original, lb, ub, 1.0)
            for i, value in enumerate(mutated):
                self.assertIsInstance(value, int)
                self.assertGreaterEqual(value, lb[i])
                self.assertLessEqual(value, ub[i])

    def test_endpoint_values_reachable(self):
        # Statistical reachability check (same style as
        # tests/test_initialization.py's rover-duplicate/bounds tests):
        # over enough trials with a fixed seed, both inclusive endpoints
        # of a small range must appear.
        rng = np.random.default_rng(2)
        seen = set()
        for _ in range(200):
            mutated = integer_reset_mutation(rng, [0], [0], [1], 1.0)
            seen.add(mutated[0])
        self.assertEqual(seen, {0, 1})

    def test_fixed_width_bound_supported(self):
        rng = np.random.default_rng(3)
        mutated = integer_reset_mutation(rng, [7], [7], [7], 1.0)
        self.assertEqual(mutated, [7])

    def test_reproducibility_with_same_seed(self):
        original = [1, 2, 3]
        rng_a = np.random.default_rng(42)
        rng_b = np.random.default_rng(42)
        mutated_a = integer_reset_mutation(rng_a, original, [0, 0, 0], [5, 5, 5], 0.5)
        mutated_b = integer_reset_mutation(rng_b, original, [0, 0, 0], [5, 5, 5], 0.5)
        self.assertEqual(mutated_a, mutated_b)

    def test_original_not_modified(self):
        original = [1, 2, 3]
        snapshot = list(original)
        rng = np.random.default_rng(4)
        integer_reset_mutation(rng, original, [0, 0, 0], [5, 5, 5], 1.0)
        self.assertEqual(original, snapshot)

    def test_returns_python_ints_never_bool(self):
        rng = np.random.default_rng(5)
        mutated = integer_reset_mutation(rng, [1, 2], [0, 0], [5, 5], 1.0)
        for value in mutated:
            self.assertIsInstance(value, int)
            self.assertNotIsInstance(value, bool)

    def test_rejects_invalid_probability(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            integer_reset_mutation(rng, [1, 2], [0, 0], [5, 5], 1.5)

    def test_rejects_non_integral_bounds(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            integer_reset_mutation(rng, [1, 2], [0.0, 0.5], [5.0, 3.0], 0.5)

    def test_rejects_malformed_chromosome(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            integer_reset_mutation(rng, [1], [0, 0], [5, 5], 0.5)

    def test_rejects_non_integer_value_does_not_silently_round(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(TypeError):
            integer_reset_mutation(rng, [1.5, 2], [0, 0], [5, 5], 0.5)

    def test_rejects_invalid_rng(self):
        with self.assertRaises(TypeError):
            integer_reset_mutation(None, [1, 2], [0, 0], [5, 5], 0.5)

    def test_rejects_out_of_bounds_input_even_with_zero_probability(self):
        # ub[0] == 5; 99 is far above it. p_mutation=0.0 must not bypass
        # this check - validation is unconditional.
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            integer_reset_mutation(rng, [99, 2], [0, 0], [5, 5], 0.0)

    def test_invalid_input_does_not_consume_rng_state(self):
        rng = np.random.default_rng(77)
        with self.assertRaises(ValueError):
            integer_reset_mutation(rng, [99, 2], [0, 0], [5, 5], 0.0)
        rng_fresh = np.random.default_rng(77)
        self.assertEqual(rng.random(), rng_fresh.random())


# ---------------------------------------------------------------------------
# Chromosome-level crossover()
# ---------------------------------------------------------------------------


class TestCrossoverTopLevel(unittest.TestCase):
    def test_chromosome_lengths_and_types(self):
        rng = np.random.default_rng(0)
        parent_a = [1.0, -1.0, 2, 3]
        parent_b = [9.0, 4.0, 0, 1]
        child_a, child_b = crossover(rng, parent_a, parent_b, MIXED_LB, MIXED_UB, MIXED_N_INT)
        for child in (child_a, child_b):
            self.assertEqual(len(child), 4)
            self.assertIsInstance(child[0], float)
            self.assertIsInstance(child[1], float)
            self.assertIsInstance(child[2], int)
            self.assertIsInstance(child[3], int)
            self.assertNotIsInstance(child[2], bool)
            self.assertNotIsInstance(child[3], bool)

    def test_genes_within_bounds_many_trials(self):
        rng = np.random.default_rng(1)
        for _ in range(300):
            parent_a = [rng.uniform(0, 10), rng.uniform(-5, 5), int(rng.integers(0, 4)), int(rng.integers(0, 4))]
            parent_b = [rng.uniform(0, 10), rng.uniform(-5, 5), int(rng.integers(0, 4)), int(rng.integers(0, 4))]
            child_a, child_b = crossover(rng, parent_a, parent_b, MIXED_LB, MIXED_UB, MIXED_N_INT)
            for child in (child_a, child_b):
                for i, value in enumerate(child):
                    self.assertGreaterEqual(value, MIXED_LB[i])
                    self.assertLessEqual(value, MIXED_UB[i])

    def test_p_crossover_zero_continuous_genes_copied_unchanged(self):
        rng = np.random.default_rng(2)
        parent_a = [1.0, -1.0, 2, 3]
        parent_b = [9.0, 4.0, 0, 1]
        child_a, child_b = crossover(
            rng, parent_a, parent_b, MIXED_LB, MIXED_UB, MIXED_N_INT, p_crossover=0.0
        )
        self.assertEqual(child_a[:2], parent_a[:2])
        self.assertEqual(child_b[:2], parent_b[:2])
        # Integer genes are still uniform-crossed regardless of p_crossover.
        for i in (2, 3):
            self.assertEqual({child_a[i], child_b[i]}, {parent_a[i], parent_b[i]})

    def test_reproducibility_with_same_seed(self):
        parent_a = [1.0, -1.0, 2, 3]
        parent_b = [9.0, 4.0, 0, 1]
        rng_a = np.random.default_rng(42)
        rng_b = np.random.default_rng(42)
        result_a = crossover(rng_a, parent_a, parent_b, MIXED_LB, MIXED_UB, MIXED_N_INT)
        result_b = crossover(rng_b, parent_a, parent_b, MIXED_LB, MIXED_UB, MIXED_N_INT)
        self.assertEqual(result_a, result_b)

    def test_parents_not_modified(self):
        parent_a = [1.0, -1.0, 2, 3]
        parent_b = [9.0, 4.0, 0, 1]
        a_snapshot, b_snapshot = list(parent_a), list(parent_b)
        rng = np.random.default_rng(3)
        crossover(rng, parent_a, parent_b, MIXED_LB, MIXED_UB, MIXED_N_INT)
        self.assertEqual(parent_a, a_snapshot)
        self.assertEqual(parent_b, b_snapshot)

    def test_all_continuous_chromosome(self):
        rng = np.random.default_rng(4)
        child_a, child_b = crossover(rng, [1.0, 2.0], [3.0, 4.0], [0.0, 0.0], [5.0, 5.0], 0)
        self.assertEqual(len(child_a), 2)
        self.assertEqual(len(child_b), 2)

    def test_all_integer_chromosome(self):
        rng = np.random.default_rng(5)
        child_a, child_b = crossover(rng, [1, 2], [3, 4], [0, 0], [5, 5], 2)
        self.assertEqual(len(child_a), 2)
        self.assertIsInstance(child_a[0], int)
        self.assertIsInstance(child_a[1], int)

    def test_rejects_malformed_chromosome_length(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            crossover(rng, [1.0, -1.0, 2], [9.0, 4.0, 0, 1], MIXED_LB, MIXED_UB, MIXED_N_INT)

    def test_rejects_invalid_bounds(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            crossover(rng, [1.0, -1.0, 2, 3], [9.0, 4.0, 0, 1], [0.0, -5.0, 0], MIXED_UB, MIXED_N_INT)

    def test_rejects_invalid_eta_c(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            crossover(
                rng, [1.0, -1.0, 2, 3], [9.0, 4.0, 0, 1], MIXED_LB, MIXED_UB, MIXED_N_INT, eta_c=-5.0
            )

    def test_rejects_invalid_rng(self):
        with self.assertRaises(TypeError):
            crossover(None, [1.0, -1.0, 2, 3], [9.0, 4.0, 0, 1], MIXED_LB, MIXED_UB, MIXED_N_INT)

    def test_rejects_float_integer_gene_in_parent(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(TypeError):
            crossover(rng, [1.0, -1.0, 2.5, 3], [9.0, 4.0, 0, 1], MIXED_LB, MIXED_UB, MIXED_N_INT)

    def test_rejects_out_of_bounds_continuous_gene(self):
        # MIXED_UB[0] == 10.0; 11.0 is above it.
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            crossover(rng, [11.0, -1.0, 2, 3], [9.0, 4.0, 0, 1], MIXED_LB, MIXED_UB, MIXED_N_INT)

    def test_rejects_out_of_bounds_integer_gene(self):
        # MIXED_UB[2] == 3; 9 is far above it.
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            crossover(rng, [1.0, -1.0, 9, 3], [9.0, 4.0, 0, 1], MIXED_LB, MIXED_UB, MIXED_N_INT)

    def test_rejects_out_of_bounds_gene_even_with_p_crossover_zero(self):
        # p_crossover=0.0 gates continuous SBX only - bound validation of
        # ALL genes (continuous and integer, both parents) must still be
        # unconditional and happen before that gate is even evaluated.
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            crossover(
                rng, [11.0, -1.0, 2, 3], [9.0, 4.0, 0, 1], MIXED_LB, MIXED_UB, MIXED_N_INT,
                p_crossover=0.0,
            )
        with self.assertRaises(ValueError):
            crossover(
                rng, [1.0, -1.0, 9, 3], [9.0, 4.0, 0, 1], MIXED_LB, MIXED_UB, MIXED_N_INT,
                p_crossover=0.0,
            )

    def test_invalid_input_does_not_consume_rng_state(self):
        rng = np.random.default_rng(55)
        with self.assertRaises(ValueError):
            crossover(rng, [11.0, -1.0, 2, 3], [9.0, 4.0, 0, 1], MIXED_LB, MIXED_UB, MIXED_N_INT)
        rng_fresh = np.random.default_rng(55)
        self.assertEqual(rng.random(), rng_fresh.random())


# ---------------------------------------------------------------------------
# Chromosome-level mutate()
# ---------------------------------------------------------------------------


class TestMutateTopLevel(unittest.TestCase):
    def test_chromosome_lengths_and_types(self):
        rng = np.random.default_rng(0)
        mutated = mutate(rng, [1.0, -1.0, 2, 3], MIXED_LB, MIXED_UB, MIXED_N_INT)
        self.assertEqual(len(mutated), 4)
        self.assertIsInstance(mutated[0], float)
        self.assertIsInstance(mutated[1], float)
        self.assertIsInstance(mutated[2], int)
        self.assertIsInstance(mutated[3], int)
        self.assertNotIsInstance(mutated[2], bool)
        self.assertNotIsInstance(mutated[3], bool)

    def test_probability_zero_leaves_chromosome_unchanged(self):
        rng = np.random.default_rng(1)
        original = [1.0, -1.0, 2, 3]
        mutated = mutate(
            rng, original, MIXED_LB, MIXED_UB, MIXED_N_INT,
            p_mutation_cont=0.0, p_mutation_int=0.0,
        )
        self.assertEqual(mutated, original)

    def test_probability_one_within_bounds(self):
        rng = np.random.default_rng(2)
        for _ in range(300):
            original = [rng.uniform(0, 10), rng.uniform(-5, 5), int(rng.integers(0, 4)), int(rng.integers(0, 4))]
            mutated = mutate(
                rng, original, MIXED_LB, MIXED_UB, MIXED_N_INT,
                p_mutation_cont=1.0, p_mutation_int=1.0,
            )
            for i, value in enumerate(mutated):
                self.assertGreaterEqual(value, MIXED_LB[i])
                self.assertLessEqual(value, MIXED_UB[i])

    def test_reproducibility_with_same_seed(self):
        original = [1.0, -1.0, 2, 3]
        rng_a = np.random.default_rng(42)
        rng_b = np.random.default_rng(42)
        mutated_a = mutate(rng_a, original, MIXED_LB, MIXED_UB, MIXED_N_INT)
        mutated_b = mutate(rng_b, original, MIXED_LB, MIXED_UB, MIXED_N_INT)
        self.assertEqual(mutated_a, mutated_b)

    def test_original_not_modified(self):
        original = [1.0, -1.0, 2, 3]
        snapshot = list(original)
        rng = np.random.default_rng(3)
        mutate(rng, original, MIXED_LB, MIXED_UB, MIXED_N_INT, p_mutation_cont=1.0, p_mutation_int=1.0)
        self.assertEqual(original, snapshot)

    def test_all_continuous_chromosome(self):
        rng = np.random.default_rng(4)
        mutated = mutate(rng, [1.0, 2.0], [0.0, 0.0], [5.0, 5.0], 0)
        self.assertEqual(len(mutated), 2)

    def test_all_integer_chromosome(self):
        rng = np.random.default_rng(5)
        mutated = mutate(rng, [1, 2], [0, 0], [5, 5], 2)
        self.assertEqual(len(mutated), 2)
        self.assertIsInstance(mutated[0], int)
        self.assertIsInstance(mutated[1], int)

    def test_fixed_width_genes_in_mixed_chromosome(self):
        rng = np.random.default_rng(6)
        lb = [5.0, 7]
        ub = [5.0, 7]
        mutated = mutate(rng, [5.0, 7], lb, ub, 1, p_mutation_cont=1.0, p_mutation_int=1.0)
        self.assertEqual(mutated, [5.0, 7])

    def test_rejects_malformed_chromosome_length(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            mutate(rng, [1.0, -1.0, 2], MIXED_LB, MIXED_UB, MIXED_N_INT)

    def test_rejects_invalid_probability(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            mutate(rng, [1.0, -1.0, 2, 3], MIXED_LB, MIXED_UB, MIXED_N_INT, p_mutation_cont=2.0)

    def test_rejects_invalid_eta_m(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            mutate(rng, [1.0, -1.0, 2, 3], MIXED_LB, MIXED_UB, MIXED_N_INT, eta_m=0.0)

    def test_rejects_invalid_rng(self):
        with self.assertRaises(TypeError):
            mutate(None, [1.0, -1.0, 2, 3], MIXED_LB, MIXED_UB, MIXED_N_INT)

    def test_rejects_float_integer_gene(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(TypeError):
            mutate(rng, [1.0, -1.0, 2.5, 3], MIXED_LB, MIXED_UB, MIXED_N_INT)

    def test_rejects_out_of_bounds_continuous_gene(self):
        # MIXED_UB[0] == 10.0; 11.0 is above it.
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            mutate(rng, [11.0, -1.0, 2, 3], MIXED_LB, MIXED_UB, MIXED_N_INT)

    def test_rejects_out_of_bounds_integer_gene(self):
        # MIXED_UB[2] == 3; 9 is far above it.
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            mutate(rng, [1.0, -1.0, 9, 3], MIXED_LB, MIXED_UB, MIXED_N_INT)

    def test_rejects_out_of_bounds_gene_even_with_zero_probabilities(self):
        # Both mutation probabilities at 0.0 must not bypass bound
        # validation - it is unconditional.
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            mutate(
                rng, [11.0, -1.0, 2, 3], MIXED_LB, MIXED_UB, MIXED_N_INT,
                p_mutation_cont=0.0, p_mutation_int=0.0,
            )
        with self.assertRaises(ValueError):
            mutate(
                rng, [1.0, -1.0, 9, 3], MIXED_LB, MIXED_UB, MIXED_N_INT,
                p_mutation_cont=0.0, p_mutation_int=0.0,
            )

    def test_invalid_input_does_not_consume_rng_state(self):
        rng = np.random.default_rng(66)
        with self.assertRaises(ValueError):
            mutate(
                rng, [1.0, -1.0, 9, 3], MIXED_LB, MIXED_UB, MIXED_N_INT,
                p_mutation_cont=1.0, p_mutation_int=1.0,
            )
        rng_fresh = np.random.default_rng(66)
        self.assertEqual(rng.random(), rng_fresh.random())


class TestBoundsArrayValidation(unittest.TestCase):
    """Focused tests for the bounds-array validation shared by every
    operator in this module (reached here through the public
    ``sbx_crossover``/``crossover`` entry points, consistent with this
    test file's style of not importing private helpers directly)."""

    def test_rejects_boolean_lower_bound(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(TypeError):
            sbx_crossover(rng, [0.5, 0.0], [0.5, 0.0], [True, -5.0], CONT_UB, 15.0)

    def test_rejects_boolean_upper_bound(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(TypeError):
            sbx_crossover(rng, [0.5, 0.0], [0.5, 0.0], CONT_LB, [True, 5.0], 15.0)

    def test_rejects_numpy_boolean_bounds(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(TypeError):
            sbx_crossover(
                rng, [0.5, 0.0], [0.5, 0.0], np.array([True, False]), CONT_UB, 15.0
            )

    def test_rejects_numeric_string_bounds(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(TypeError):
            sbx_crossover(rng, [0.5, 0.0], [0.5, 0.0], ["0.0", "-5.0"], CONT_UB, 15.0)

    def test_rejects_boolean_bounds_in_mixed_crossover(self):
        rng = np.random.default_rng(0)
        bad_lb = [0.0, -5.0, True, 0]
        with self.assertRaises(TypeError):
            crossover(rng, [1.0, -1.0, 2, 3], [9.0, 4.0, 0, 1], bad_lb, MIXED_UB, MIXED_N_INT)

    def test_accepts_numpy_integer_bounds(self):
        rng = np.random.default_rng(0)
        lb = np.array([0, 0], dtype=np.int64)
        ub = np.array([5, 5], dtype=np.int64)
        child_a, child_b = uniform_integer_crossover(rng, [1, 2], [3, 4])
        self.assertEqual(len(child_a), 2)
        # Also exercise the shared bounds validator with numpy integer
        # bounds via integer_reset_mutation.
        mutated = integer_reset_mutation(rng, [1, 2], lb, ub, 0.5)
        self.assertEqual(len(mutated), 2)

    def test_accepts_numpy_floating_bounds(self):
        rng = np.random.default_rng(0)
        lb = np.array([0.0, -5.0])
        ub = np.array([10.0, 5.0])
        child_a, child_b = sbx_crossover(rng, [1.0, 0.0], [8.0, 4.0], lb, ub, 15.0)
        self.assertEqual(len(child_a), 2)


class TestEdgeCaseNoEvaluatorImport(unittest.TestCase):
    """This module must never import or instantiate the official evaluator.

    A static source check is used (rather than inspecting ``sys.modules``)
    because other test files in this project's suite do legitimately
    import the real evaluator for their own smoke tests; checking the
    shared process-wide module cache would make this test's outcome depend
    on test execution order instead of on this module's own source.
    """

    def test_source_has_no_evaluator_import(self):
        import inspect
        import re

        import optimizer.nsga2_operators as mod

        source = inspect.getsource(mod)
        self.assertIsNone(re.search(r"^\s*(import|from)\s+evaluator\b", source, re.MULTILINE))


if __name__ == "__main__":
    unittest.main()
