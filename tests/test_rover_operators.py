"""Unit tests for optimizer/rover_operators.py.

Entirely synthetic: the operators consume a boolean compatibility matrix,
so no rover table and no evaluator are needed. Run from the project root:

    python -m unittest tests.test_rover_operators -v
"""
import os
import sys
import unittest

import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from optimizer.rover_geometry import is_compatible_set
from optimizer.rover_operators import (
    random_compatible_set,
    repair_rover_indices,
    rover_aware_mutation,
)


def full_compat(n):
    """Everything compatible with everything except itself."""
    c = np.ones((n, n), dtype=bool)
    np.fill_diagonal(c, False)
    return c


def two_cliques():
    """6 rovers in two disjoint compatible triangles {0,1,2} and {3,4,5}.

    No 4-set is compatible, so repair to k=4 must fail cleanly.
    """
    c = np.zeros((6, 6), dtype=bool)
    for grp in ([0, 1, 2], [3, 4, 5]):
        for a in grp:
            for b in grp:
                if a != b:
                    c[a, b] = True
    return c


def ring_compat(n):
    """Neighbours on a ring are INCOMPATIBLE; everything else is fine."""
    c = np.ones((n, n), dtype=bool)
    np.fill_diagonal(c, False)
    for i in range(n):
        c[i, (i + 1) % n] = False
        c[(i + 1) % n, i] = False
    return c


class TestRandomCompatibleSet(unittest.TestCase):
    def test_returns_k_mutually_compatible_genuine_ints(self):
        rng = np.random.default_rng(0)
        out = random_compatible_set(rng, full_compat(20), 4)
        self.assertEqual(len(out), 4)
        self.assertTrue(is_compatible_set(full_compat(20), out))
        for v in out:
            self.assertIsInstance(v, int)
            self.assertNotIsInstance(v, bool)

    def test_never_repeats_an_index(self):
        rng = np.random.default_rng(1)
        for _ in range(300):
            out = random_compatible_set(rng, ring_compat(12), 4)
            self.assertIsNotNone(out)
            self.assertEqual(len(set(out)), 4)

    def test_respects_bounds(self):
        rng = np.random.default_rng(2)
        for _ in range(200):
            out = random_compatible_set(rng, ring_compat(10), 3)
            self.assertTrue(all(0 <= v < 10 for v in out))

    def test_returns_none_when_no_valid_set_exists(self):
        rng = np.random.default_rng(3)
        self.assertIsNone(random_compatible_set(rng, two_cliques(), 4))

    def test_covers_many_distinct_sets_preserving_diversity(self):
        rng = np.random.default_rng(4)
        seen = {tuple(sorted(random_compatible_set(rng, full_compat(30), 4)))
                for _ in range(400)}
        self.assertGreater(len(seen), 300)

    def test_reproducible_with_same_seed(self):
        a = random_compatible_set(np.random.default_rng(99), ring_compat(15), 4)
        b = random_compatible_set(np.random.default_rng(99), ring_compat(15), 4)
        self.assertEqual(a, b)

    def test_rejects_invalid_arguments(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(TypeError):
            random_compatible_set(None, full_compat(10), 4)
        with self.assertRaises(ValueError):
            random_compatible_set(rng, full_compat(10), 0)
        with self.assertRaises(TypeError):
            random_compatible_set(rng, full_compat(10), True)
        with self.assertRaises(ValueError):
            random_compatible_set(rng, full_compat(3), 5)
        with self.assertRaises(TypeError):
            random_compatible_set(rng, np.ones((4, 4)), 2)   # not boolean


class TestRepairRoverIndices(unittest.TestCase):
    def test_already_compatible_set_is_returned_unchanged(self):
        c = ring_compat(10)
        idx = [0, 2, 4, 6]
        self.assertTrue(is_compatible_set(c, idx))
        out = repair_rover_indices(np.random.default_rng(0), idx, c)
        self.assertEqual(out, idx)

    def test_already_compatible_set_consumes_no_randomness(self):
        c = ring_compat(10)
        rng = np.random.default_rng(5)
        repair_rover_indices(rng, [0, 2, 4, 6], c)
        fresh = np.random.default_rng(5)
        self.assertEqual(rng.random(), fresh.random())

    def test_repairs_a_duplicate_set(self):
        c = full_compat(20)
        rng = np.random.default_rng(6)
        out = repair_rover_indices(rng, [7, 7, 7, 7], c)
        self.assertEqual(len(out), 4)
        self.assertEqual(len(set(out)), 4)
        self.assertTrue(is_compatible_set(c, out))

    def test_repairs_an_incompatible_set(self):
        c = ring_compat(12)
        rng = np.random.default_rng(7)
        for _ in range(300):
            start = [int(v) for v in rng.integers(0, 12, 4)]
            out = repair_rover_indices(rng, start, c)
            self.assertIsNotNone(out)
            self.assertTrue(is_compatible_set(c, out))

    def test_output_length_and_types_preserved(self):
        c = full_compat(20)
        out = repair_rover_indices(np.random.default_rng(8), [1, 1, 2, 3], c)
        self.assertEqual(len(out), 4)
        for v in out:
            self.assertIsInstance(v, int)
            self.assertNotIsInstance(v, bool)
            self.assertTrue(0 <= v < 20)

    def test_input_is_never_modified(self):
        c = full_compat(20)
        idx = [5, 5, 5, 5]
        snapshot = list(idx)
        repair_rover_indices(np.random.default_rng(9), idx, c)
        self.assertEqual(idx, snapshot)

    def test_keeps_as_many_original_genes_as_possible(self):
        # Three of these are mutually compatible on a ring; only the
        # duplicate must be replaced.
        c = ring_compat(12)
        rng = np.random.default_rng(10)
        kept_counts = []
        for _ in range(200):
            start = [0, 3, 6, 6]
            out = repair_rover_indices(rng, start, c)
            kept_counts.append(len(set(out) & {0, 3, 6}))
        self.assertGreaterEqual(min(kept_counts), 3)

    def test_returns_none_when_repair_is_impossible(self):
        rng = np.random.default_rng(11)
        self.assertIsNone(repair_rover_indices(rng, [0, 1, 2, 3], two_cliques()))

    def test_reproducible_with_same_seed(self):
        c = ring_compat(15)
        a = repair_rover_indices(np.random.default_rng(42), [1, 1, 2, 2], c)
        b = repair_rover_indices(np.random.default_rng(42), [1, 1, 2, 2], c)
        self.assertEqual(a, b)

    def test_different_seeds_explore_different_repairs(self):
        c = full_compat(40)
        outs = {tuple(repair_rover_indices(np.random.default_rng(s), [0, 0, 0, 0], c))
                for s in range(60)}
        self.assertGreater(len(outs), 20)

    def test_rejects_invalid_arguments(self):
        c = full_compat(10)
        rng = np.random.default_rng(0)
        with self.assertRaises(TypeError):
            repair_rover_indices(None, [0, 1], c)
        with self.assertRaises(ValueError):
            repair_rover_indices(rng, [0, 99], c)
        with self.assertRaises(TypeError):
            repair_rover_indices(rng, [True, 1], c)
        with self.assertRaises(ValueError):
            repair_rover_indices(rng, [], c)


class TestRoverAwareMutation(unittest.TestCase):
    def test_probability_zero_leaves_indices_unchanged(self):
        c = full_compat(20)
        idx = [1, 5, 9, 13]
        out = rover_aware_mutation(np.random.default_rng(0), idx, c, 0.0)
        self.assertEqual(out, idx)

    def test_probability_one_preserves_compatibility(self):
        c = ring_compat(16)
        rng = np.random.default_rng(1)
        idx = [0, 2, 4, 6]
        for _ in range(300):
            idx = rover_aware_mutation(rng, idx, c, 1.0)
            self.assertTrue(is_compatible_set(c, idx))
            self.assertEqual(len(set(idx)), 4)

    def test_never_produces_duplicates_or_out_of_range(self):
        c = ring_compat(14)
        rng = np.random.default_rng(2)
        idx = [0, 3, 6, 9]
        for _ in range(300):
            idx = rover_aware_mutation(rng, idx, c, 0.5)
            self.assertEqual(len(set(idx)), 4)
            self.assertTrue(all(0 <= v < 14 for v in idx))

    def test_returns_genuine_ints(self):
        c = full_compat(20)
        out = rover_aware_mutation(np.random.default_rng(3), [1, 2, 3, 4], c, 1.0)
        for v in out:
            self.assertIsInstance(v, int)
            self.assertNotIsInstance(v, bool)

    def test_input_is_never_modified(self):
        c = full_compat(20)
        idx = [1, 2, 3, 4]
        snapshot = list(idx)
        rover_aware_mutation(np.random.default_rng(4), idx, c, 1.0)
        self.assertEqual(idx, snapshot)

    def test_actually_changes_genes_at_probability_one(self):
        c = full_compat(30)
        rng = np.random.default_rng(5)
        changed = 0
        for _ in range(100):
            out = rover_aware_mutation(rng, [0, 1, 2, 3], c, 1.0)
            changed += sum(1 for a, b in zip([0, 1, 2, 3], out) if a != b)
        self.assertGreater(changed, 300)   # ~4 per call expected

    def test_leaves_gene_unchanged_when_no_valid_replacement_exists(self):
        # In two_cliques, {0,1,2} is a maximal clique: no rover outside it
        # is compatible with all of 1 and 2, so gene 0 cannot move.
        c = two_cliques()
        out = rover_aware_mutation(np.random.default_rng(6), [0, 1, 2], c, 1.0)
        self.assertEqual(out, [0, 1, 2])

    def test_reproducible_with_same_seed(self):
        c = ring_compat(15)
        a = rover_aware_mutation(np.random.default_rng(7), [0, 3, 6, 9], c, 0.5)
        b = rover_aware_mutation(np.random.default_rng(7), [0, 3, 6, 9], c, 0.5)
        self.assertEqual(a, b)

    def test_rejects_invalid_arguments(self):
        c = full_compat(10)
        rng = np.random.default_rng(0)
        with self.assertRaises(TypeError):
            rover_aware_mutation(None, [0, 2], c, 0.5)
        with self.assertRaises(ValueError):
            rover_aware_mutation(rng, [0, 2], c, 1.5)
        with self.assertRaises(TypeError):
            rover_aware_mutation(rng, [0, 2], c, True)
        with self.assertRaises(ValueError):
            rover_aware_mutation(rng, [0, 77], c, 0.5)


class TestComparisonWithUniformResampling(unittest.TestCase):
    """The quantitative claim motivating the whole module: uniform integer
    resampling produces incompatible rover sets at a high rate, while the
    compatibility-aware operators never do."""

    def test_rover_aware_operators_beat_uniform_resampling(self):
        c = ring_compat(20)       # ~10% of pairs incompatible
        rng = np.random.default_rng(0)
        uniform_bad = sum(
            0 if is_compatible_set(c, [int(v) for v in rng.integers(0, 20, 4)]) else 1
            for _ in range(2000)
        )
        aware_bad = 0
        for _ in range(2000):
            out = random_compatible_set(rng, c, 4)
            if out is None or not is_compatible_set(c, out):
                aware_bad += 1
        self.assertGreater(uniform_bad, 0)
        self.assertEqual(aware_bad, 0)


if __name__ == "__main__":
    unittest.main()
