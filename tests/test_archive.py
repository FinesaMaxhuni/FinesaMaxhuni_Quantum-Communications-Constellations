"""Unit tests for optimizer/archive.py.

All test data is synthetic/hand-picked - the official evaluator is never
imported or instantiated here. Run from the project root:

    python -m unittest tests.test_archive -v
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

from optimizer.archive import ArchiveEntry, ParetoArchive, dominates, is_feasible


class TestDominates(unittest.TestCase):
    """Pure dominance-function tests (2-objective minimization)."""

    def test_strict_dominance_in_both_objectives(self):
        self.assertTrue(dominates((1.0, 1.0), (2.0, 2.0)))
        self.assertFalse(dominates((2.0, 2.0), (1.0, 1.0)))

    def test_tied_first_strict_second(self):
        self.assertTrue(dominates((1.0, 1.0), (1.0, 2.0)))
        self.assertFalse(dominates((1.0, 2.0), (1.0, 1.0)))

    def test_tied_second_strict_first(self):
        self.assertTrue(dominates((1.0, 1.0), (2.0, 1.0)))
        self.assertFalse(dominates((2.0, 1.0), (1.0, 1.0)))

    def test_equal_points_do_not_dominate_each_other(self):
        self.assertFalse(dominates((1.0, 1.0), (1.0, 1.0)))

    def test_tradeoff_points_do_not_dominate_each_other(self):
        self.assertFalse(dominates((1.0, 5.0), (5.0, 1.0)))
        self.assertFalse(dominates((5.0, 1.0), (1.0, 5.0)))


class TestIsFeasible(unittest.TestCase):
    def test_both_non_positive_is_feasible(self):
        self.assertTrue(is_feasible(0.0, 0.0))
        self.assertTrue(is_feasible(-1.0, -5.0))

    def test_either_constraint_positive_is_infeasible(self):
        self.assertFalse(is_feasible(0.1, -1.0))
        self.assertFalse(is_feasible(-1.0, 0.1))
        self.assertFalse(is_feasible(0.1, 0.1))


class TestEmptyArchive(unittest.TestCase):
    def test_empty_archive_state(self):
        archive = ParetoArchive()
        self.assertEqual(len(archive), 0)
        self.assertEqual(archive.entries, ())
        self.assertEqual(archive.objective_points(), [])


class TestFeasibilityHandling(unittest.TestCase):
    def test_feasible_candidate_accepted(self):
        archive = ParetoArchive()
        accepted = archive.try_insert([1, 2, 3], f1=1.0, f2=1.0, c1=0.0, c2=-1.0)
        self.assertTrue(accepted)
        self.assertEqual(len(archive), 1)

    def test_infeasible_on_c1_rejected(self):
        archive = ParetoArchive()
        # A pre-existing feasible entry makes the "archive unchanged"
        # check below non-trivial (not just empty-before, empty-after).
        self.assertTrue(archive.try_insert([0], 9.0, 9.0, -1.0, -1.0))
        entries_before = archive.entries

        accepted = archive.try_insert([1], f1=1.0, f2=1.0, c1=0.1, c2=-1.0)

        self.assertFalse(accepted)
        self.assertEqual(len(archive), 1)
        self.assertEqual(archive.entries, entries_before)

    def test_infeasible_on_c2_rejected(self):
        archive = ParetoArchive()
        self.assertTrue(archive.try_insert([0], 9.0, 9.0, -1.0, -1.0))
        entries_before = archive.entries

        accepted = archive.try_insert([1], f1=1.0, f2=1.0, c1=-1.0, c2=0.1)

        self.assertFalse(accepted)
        self.assertEqual(len(archive), 1)
        self.assertEqual(archive.entries, entries_before)

    def test_infeasible_on_both_constraints_rejected(self):
        archive = ParetoArchive()
        accepted = archive.try_insert([1], f1=1.0, f2=1.0, c1=0.1, c2=0.1)
        self.assertFalse(accepted)
        self.assertEqual(len(archive), 0)


class TestArchiveDominanceBehavior(unittest.TestCase):
    def test_dominated_candidate_rejected_and_archive_unchanged(self):
        archive = ParetoArchive()
        self.assertTrue(archive.try_insert([1], 1.0, 1.0, -1.0, -1.0))
        entries_before = archive.entries

        accepted = archive.try_insert([2], 2.0, 2.0, -1.0, -1.0)

        self.assertFalse(accepted)
        self.assertEqual(archive.entries, entries_before)
        self.assertEqual(len(archive), 1)

    def test_existing_dominated_entries_are_removed(self):
        archive = ParetoArchive()
        self.assertTrue(archive.try_insert([2], 2.0, 2.0, -1.0, -1.0))
        self.assertEqual(len(archive), 1)

        accepted = archive.try_insert([1], 1.0, 1.0, -1.0, -1.0)

        self.assertTrue(accepted)
        self.assertEqual(len(archive), 1)
        self.assertEqual(archive.entries[0].objectives, (1.0, 1.0))
        self.assertEqual(archive.entries[0].chromosome, (1,))

    def test_tradeoff_solutions_both_retained(self):
        archive = ParetoArchive()
        self.assertTrue(archive.try_insert([1], 1.0, 5.0, -1.0, -1.0))
        self.assertTrue(archive.try_insert([2], 5.0, 1.0, -1.0, -1.0))
        self.assertEqual(len(archive), 2)
        self.assertEqual(set(archive.objective_points()), {(1.0, 5.0), (5.0, 1.0)})

    def test_equal_first_objective_different_second_objective(self):
        # (1, 3) dominates (1, 5): tied f1, strictly better f2.
        archive = ParetoArchive()
        self.assertTrue(archive.try_insert([1], 1.0, 5.0, -1.0, -1.0))
        accepted = archive.try_insert([2], 1.0, 3.0, -1.0, -1.0)
        self.assertTrue(accepted)
        self.assertEqual(len(archive), 1)
        self.assertEqual(archive.entries[0].objectives, (1.0, 3.0))

        # Reverse order: inserting the worse one afterwards must be rejected.
        archive2 = ParetoArchive()
        self.assertTrue(archive2.try_insert([1], 1.0, 3.0, -1.0, -1.0))
        accepted2 = archive2.try_insert([2], 1.0, 5.0, -1.0, -1.0)
        self.assertFalse(accepted2)
        self.assertEqual(len(archive2), 1)
        self.assertEqual(archive2.entries[0].objectives, (1.0, 3.0))


class TestDuplicateObjectivePairs(unittest.TestCase):
    def test_exact_duplicate_objective_pair_rejected(self):
        archive = ParetoArchive()
        self.assertTrue(archive.try_insert([1, 1], 1.0, 1.0, -1.0, -1.0))
        entries_before = archive.entries

        accepted = archive.try_insert([9, 9], 1.0, 1.0, -1.0, -1.0)

        self.assertFalse(accepted)
        self.assertEqual(len(archive), 1)
        self.assertEqual(archive.entries, entries_before)

    def test_first_inserted_chromosome_preserved(self):
        archive = ParetoArchive()
        archive.try_insert([1, 1], 1.0, 1.0, -1.0, -1.0)
        archive.try_insert([9, 9], 1.0, 1.0, -1.0, -1.0)
        self.assertEqual(archive.entries[0].chromosome, (1, 1))


class TestNonFiniteRejection(unittest.TestCase):
    def test_nan_objective_raises_value_error(self):
        archive = ParetoArchive()
        with self.assertRaises(ValueError):
            archive.try_insert([1], math.nan, 1.0, -1.0, -1.0)
        self.assertEqual(len(archive), 0)

    def test_inf_objective_raises_value_error(self):
        archive = ParetoArchive()
        with self.assertRaises(ValueError):
            archive.try_insert([1], 1.0, math.inf, -1.0, -1.0)
        with self.assertRaises(ValueError):
            archive.try_insert([1], 1.0, -math.inf, -1.0, -1.0)
        self.assertEqual(len(archive), 0)

    def test_nan_constraint_raises_value_error(self):
        archive = ParetoArchive()
        with self.assertRaises(ValueError):
            archive.try_insert([1], 1.0, 1.0, math.nan, -1.0)
        with self.assertRaises(ValueError):
            archive.try_insert([1], 1.0, 1.0, -1.0, math.nan)
        self.assertEqual(len(archive), 0)

    def test_inf_constraint_raises_value_error(self):
        archive = ParetoArchive()
        with self.assertRaises(ValueError):
            archive.try_insert([1], 1.0, 1.0, math.inf, -1.0)
        self.assertEqual(len(archive), 0)

    def test_archive_unchanged_after_non_finite_rejection_with_prior_entry(self):
        archive = ParetoArchive()
        archive.try_insert([1], 1.0, 1.0, -1.0, -1.0)
        entries_before = archive.entries
        with self.assertRaises(ValueError):
            archive.try_insert([2], math.nan, 2.0, -1.0, -1.0)
        self.assertEqual(archive.entries, entries_before)

    def test_archive_unchanged_after_non_finite_constraint_rejection_with_prior_entry(self):
        archive = ParetoArchive()
        archive.try_insert([1], 1.0, 1.0, -1.0, -1.0)
        entries_before = archive.entries
        with self.assertRaises(ValueError):
            archive.try_insert([2], 2.0, 2.0, math.nan, -1.0)
        with self.assertRaises(ValueError):
            archive.try_insert([2], 2.0, 2.0, -1.0, math.inf)
        self.assertEqual(archive.entries, entries_before)


class TestInvalidInputs(unittest.TestCase):
    def test_non_iterable_chromosome_raises_type_error(self):
        archive = ParetoArchive()
        with self.assertRaises(TypeError):
            archive.try_insert(42, 1.0, 1.0, -1.0, -1.0)
        with self.assertRaises(TypeError):
            archive.try_insert(None, 1.0, 1.0, -1.0, -1.0)

    def test_string_chromosome_raises_type_error(self):
        archive = ParetoArchive()
        with self.assertRaises(TypeError):
            archive.try_insert("12345", 1.0, 1.0, -1.0, -1.0)

    def test_bytes_chromosome_raises_type_error(self):
        archive = ParetoArchive()
        with self.assertRaises(TypeError):
            archive.try_insert(b"12345", 1.0, 1.0, -1.0, -1.0)

    def test_set_chromosome_raises_type_error(self):
        # Sets are unordered: even though {1, 2, 3} contains valid numeric
        # genes, a chromosome has a fixed variable order, so this must be
        # rejected rather than silently coerced into some arbitrary order.
        archive = ParetoArchive()
        with self.assertRaises(TypeError):
            archive.try_insert({1, 2, 3}, 1.0, 1.0, -1.0, -1.0)

    def test_frozenset_chromosome_raises_type_error(self):
        archive = ParetoArchive()
        with self.assertRaises(TypeError):
            archive.try_insert(frozenset({1, 2, 3}), 1.0, 1.0, -1.0, -1.0)

    def test_dict_chromosome_raises_type_error(self):
        archive = ParetoArchive()
        with self.assertRaises(TypeError):
            archive.try_insert({0: 1, 1: 2, 2: 3}, 1.0, 1.0, -1.0, -1.0)

    def test_generator_chromosome_raises_type_error(self):
        # A generator is an arbitrary, one-shot iterable, not a stable
        # ordered sequence, and must be rejected even though list(...) of
        # it would otherwise be a valid chromosome.
        archive = ParetoArchive()
        with self.assertRaises(TypeError):
            archive.try_insert((x for x in [1, 2, 3]), 1.0, 1.0, -1.0, -1.0)

    def test_numpy_array_chromosome_raises_type_error(self):
        # Only list/tuple are accepted per the chromosome-type restriction;
        # a numpy array, while ordered, is deliberately not on the
        # accepted list.
        archive = ParetoArchive()
        with self.assertRaises(TypeError):
            archive.try_insert(np.array([1, 2, 3]), 1.0, 1.0, -1.0, -1.0)

    def test_range_chromosome_raises_type_error(self):
        archive = ParetoArchive()
        with self.assertRaises(TypeError):
            archive.try_insert(range(1, 4), 1.0, 1.0, -1.0, -1.0)

    def test_list_and_tuple_chromosomes_are_both_accepted(self):
        archive_list = ParetoArchive()
        self.assertTrue(archive_list.try_insert([1, 2, 3], 1.0, 1.0, -1.0, -1.0))
        archive_tuple = ParetoArchive()
        self.assertTrue(archive_tuple.try_insert((1, 2, 3), 1.0, 1.0, -1.0, -1.0))

    def test_empty_chromosome_raises_value_error(self):
        archive = ParetoArchive()
        with self.assertRaises(ValueError):
            archive.try_insert([], 1.0, 1.0, -1.0, -1.0)

    def test_non_finite_gene_raises_value_error(self):
        archive = ParetoArchive()
        with self.assertRaises(ValueError):
            archive.try_insert([1, math.nan, 3], 1.0, 1.0, -1.0, -1.0)
        with self.assertRaises(ValueError):
            archive.try_insert([1, math.inf], 1.0, 1.0, -1.0, -1.0)

    def test_boolean_gene_raises_type_error(self):
        archive = ParetoArchive()
        with self.assertRaises(TypeError):
            archive.try_insert([1, True, 3], 1.0, 1.0, -1.0, -1.0)

    def test_non_numeric_gene_raises_type_error(self):
        archive = ParetoArchive()
        with self.assertRaises(TypeError):
            archive.try_insert([1, "x", 3], 1.0, 1.0, -1.0, -1.0)

    def test_boolean_objective_raises_type_error(self):
        archive = ParetoArchive()
        with self.assertRaises(TypeError):
            archive.try_insert([1], True, 1.0, -1.0, -1.0)
        with self.assertRaises(TypeError):
            archive.try_insert([1], 1.0, False, -1.0, -1.0)

    def test_boolean_constraint_raises_type_error(self):
        archive = ParetoArchive()
        with self.assertRaises(TypeError):
            archive.try_insert([1], 1.0, 1.0, True, -1.0)
        with self.assertRaises(TypeError):
            archive.try_insert([1], 1.0, 1.0, -1.0, False)

    def test_non_numeric_objective_raises_type_error(self):
        archive = ParetoArchive()
        with self.assertRaises(TypeError):
            archive.try_insert([1], "not a number", 1.0, -1.0, -1.0)

    def test_archive_unchanged_after_each_invalid_input(self):
        archive = ParetoArchive()
        archive.try_insert([1], 1.0, 1.0, -1.0, -1.0)
        entries_before = archive.entries

        invalid_calls = [
            dict(chromosome=[], f1=1.0, f2=1.0, c1=-1.0, c2=-1.0),
            dict(chromosome=[1, True], f1=1.0, f2=1.0, c1=-1.0, c2=-1.0),
            dict(chromosome=[1], f1=math.nan, f2=1.0, c1=-1.0, c2=-1.0),
            dict(chromosome=[1], f1=True, f2=1.0, c1=-1.0, c2=-1.0),
            dict(chromosome="abc", f1=1.0, f2=1.0, c1=-1.0, c2=-1.0),
            dict(chromosome={1, 2, 3}, f1=1.0, f2=1.0, c1=-1.0, c2=-1.0),
            dict(chromosome=(x for x in [1, 2, 3]), f1=1.0, f2=1.0, c1=-1.0, c2=-1.0),
        ]
        for kwargs in invalid_calls:
            with self.assertRaises((TypeError, ValueError)):
                archive.try_insert(**kwargs)
            self.assertEqual(archive.entries, entries_before)


class TestEntriesImmutability(unittest.TestCase):
    def test_entries_is_a_tuple(self):
        archive = ParetoArchive()
        archive.try_insert([1], 1.0, 1.0, -1.0, -1.0)
        self.assertIsInstance(archive.entries, tuple)

    def test_entries_cannot_be_item_assigned(self):
        archive = ParetoArchive()
        archive.try_insert([1], 1.0, 1.0, -1.0, -1.0)
        with self.assertRaises(TypeError):
            archive.entries[0] = "overwritten"

    def test_mutating_a_previously_returned_snapshot_does_not_affect_archive(self):
        archive = ParetoArchive()
        archive.try_insert([1], 1.0, 1.0, -1.0, -1.0)
        snapshot = archive.entries
        # (2.0, 0.5) is a trade-off against (1.0, 1.0) (neither dominates
        # the other), so this second insertion is accepted alongside the
        # first rather than replacing it.
        archive.try_insert([2], 2.0, 0.5, -1.0, -1.0)
        # snapshot was taken before the second insertion and must be
        # unaffected by it, since entries returns a fresh tuple each call.
        self.assertEqual(len(snapshot), 1)
        self.assertEqual(len(archive), 2)

    def test_chromosome_is_stored_as_tuple_not_original_list(self):
        archive = ParetoArchive()
        original = [1, 2, 3]
        archive.try_insert(original, 1.0, 1.0, -1.0, -1.0)
        stored = archive.entries[0].chromosome
        self.assertIsInstance(stored, tuple)
        original.append(999)
        self.assertEqual(stored, (1, 2, 3))


class TestObjectivePoints(unittest.TestCase):
    def test_objective_points_matches_inserted_entries(self):
        archive = ParetoArchive()
        archive.try_insert([1], 1.0, 5.0, -1.0, -1.0)
        archive.try_insert([2], 5.0, 1.0, -1.0, -1.0)
        self.assertEqual(archive.objective_points(), [(1.0, 5.0), (5.0, 1.0)])

    def test_objective_points_empty_when_archive_empty(self):
        archive = ParetoArchive()
        self.assertEqual(archive.objective_points(), [])


if __name__ == "__main__":
    unittest.main()
