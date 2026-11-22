"""Unit/integration tests for experiments/baseline.py.

Configuration-validation and archive-CSV-writing tests are synthetic and
never touch the official evaluator. The smoke test, reproducibility test,
and output-file integration tests use the real evaluator with small
evaluation budgets (<= ~40), never a large experiment. All file-output
tests write into tempfile.TemporaryDirectory() locations, never into the
real experiments/results/ or checkpoints/best_solutions/ folders.

Run from the project root, with the spoc2-constellations conda
environment's Library\\bin on PATH (see docs/ENVIRONMENT_SETUP.md):

    python -m unittest tests.test_baseline -v
"""
import csv
import glob
import os
import sys
import tempfile
import unittest

# Ensure the project root (parent of this tests/ folder) is on sys.path,
# regardless of how this script is invoked.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

import numpy as np

from experiments.baseline import (
    BaselineConfig,
    BaselineResult,
    _validate_fitness_result,
    _write_archive_csv,
    run_random_search,
)
from optimizer.archive import ArchiveEntry, dominates, is_feasible


class TestBaselineConfigValidation(unittest.TestCase):
    """Synthetic, no evaluator involved."""

    def test_valid_config_accepted(self):
        config = BaselineConfig(seed=0, n_evaluations=5)
        self.assertEqual(config.seed, 0)
        self.assertEqual(config.n_evaluations, 5)
        self.assertIsNone(config.output_dir)
        self.assertFalse(config.save_history)

    def test_bool_seed_rejected(self):
        with self.assertRaises(TypeError):
            BaselineConfig(seed=True, n_evaluations=5)

    def test_non_int_seed_rejected(self):
        with self.assertRaises(TypeError):
            BaselineConfig(seed=1.5, n_evaluations=5)

    def test_bool_n_evaluations_rejected(self):
        with self.assertRaises(TypeError):
            BaselineConfig(seed=0, n_evaluations=True)

    def test_non_int_n_evaluations_rejected(self):
        with self.assertRaises(TypeError):
            BaselineConfig(seed=0, n_evaluations=5.0)

    def test_non_positive_n_evaluations_rejected(self):
        with self.assertRaises(ValueError):
            BaselineConfig(seed=0, n_evaluations=0)
        with self.assertRaises(ValueError):
            BaselineConfig(seed=0, n_evaluations=-3)

    def test_non_bool_save_history_rejected(self):
        with self.assertRaises(TypeError):
            BaselineConfig(seed=0, n_evaluations=5, save_history="yes")

    def test_non_str_output_dir_rejected(self):
        with self.assertRaises(TypeError):
            BaselineConfig(seed=0, n_evaluations=5, output_dir=123)

    def test_output_dir_none_is_valid(self):
        config = BaselineConfig(seed=0, n_evaluations=5, output_dir=None)
        self.assertIsNone(config.output_dir)


class TestArchiveCsvWritingSynthetic(unittest.TestCase):
    """Direct tests of _write_archive_csv, including the empty-archive
    case, using hand-built ArchiveEntry instances - no evaluator, no
    reliance on random chance."""

    def test_empty_archive_writes_no_file(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "archive.csv")
            _write_archive_csv((), path)
            self.assertFalse(os.path.exists(path))

    def test_non_empty_archive_writes_expected_columns_and_rows(self):
        entries = (
            ArchiveEntry(chromosome=(1, 2, 3), f1=0.5, f2=1.0, c1=-1.0, c2=-2.0),
            ArchiveEntry(chromosome=(4, 5, 6), f1=1.0, f2=0.5, c1=-0.5, c2=-0.1),
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "archive.csv")
            _write_archive_csv(entries, path)
            self.assertTrue(os.path.exists(path))

            with open(path, newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))

            self.assertEqual(rows[0], ["x0", "x1", "x2", "f1", "f2", "c1", "c2"])
            self.assertEqual(len(rows), 3)  # header + 2 entries
            self.assertEqual(rows[1], ["1", "2", "3", "0.5", "1.0", "-1.0", "-2.0"])
            self.assertEqual(rows[2], ["4", "5", "6", "1.0", "0.5", "-0.5", "-0.1"])


class TestValidateFitnessResult(unittest.TestCase):
    """Direct, synthetic tests of _validate_fitness_result - no evaluator
    involved, exercising the strengthened dimensionality checks."""

    def test_valid_list_accepted(self):
        self.assertEqual(_validate_fitness_result([1.0, 2.0, -1.0, -2.0]), (1.0, 2.0, -1.0, -2.0))

    def test_valid_tuple_accepted(self):
        self.assertEqual(_validate_fitness_result((1.0, 2.0, -1.0, -2.0)), (1.0, 2.0, -1.0, -2.0))

    def test_valid_one_dimensional_array_accepted(self):
        result = _validate_fitness_result(np.array([1.0, 2.0, -1.0, -2.0]))
        self.assertEqual(result, (1.0, 2.0, -1.0, -2.0))

    def test_two_dimensional_array_rejected(self):
        # Shape (2, 2) also has 4 elements in total, but is not a valid
        # one-dimensional [f1, f2, c1, c2] result and must be rejected
        # explicitly rather than silently/incorrectly unpacked.
        with self.assertRaises(ValueError):
            _validate_fitness_result(np.array([[1.0, 2.0], [-1.0, -2.0]]))

    def test_malformed_array_shape_four_one_rejected(self):
        with self.assertRaises(ValueError):
            _validate_fitness_result(np.array([[1.0], [2.0], [-1.0], [-2.0]]))

    def test_zero_dimensional_array_rejected(self):
        with self.assertRaises(ValueError):
            _validate_fitness_result(np.array(1.0))

    def test_wrong_length_list_rejected(self):
        with self.assertRaises(ValueError):
            _validate_fitness_result([1.0, 2.0, -1.0])
        with self.assertRaises(ValueError):
            _validate_fitness_result([1.0, 2.0, -1.0, -2.0, 0.0])

    def test_wrong_length_one_dimensional_array_rejected(self):
        with self.assertRaises(ValueError):
            _validate_fitness_result(np.array([1.0, 2.0, -1.0]))

    def test_non_sequence_rejected(self):
        with self.assertRaises(ValueError):
            _validate_fitness_result(42)
        with self.assertRaises(ValueError):
            _validate_fitness_result(None)


class TestRandomSearchSmoke(unittest.TestCase):
    """Real-evaluator smoke test with a small budget, shared across
    several assertions to avoid redundant evaluator calls."""

    @classmethod
    def setUpClass(cls):
        cls.n_evaluations = 30
        cls.config = BaselineConfig(seed=42, n_evaluations=cls.n_evaluations)
        cls.result = run_random_search(cls.config)

    def test_result_is_a_baseline_result(self):
        self.assertIsInstance(self.result, BaselineResult)

    def test_n_evaluations_matches_config(self):
        self.assertEqual(self.result.n_evaluations, self.n_evaluations)

    def test_counts_invariant_holds(self):
        total = (
            self.result.n_feasible + self.result.n_infeasible + self.result.n_invalid
        )
        self.assertEqual(total, self.n_evaluations)

    def test_elapsed_seconds_is_positive(self):
        self.assertGreater(self.result.elapsed_seconds, 0.0)

    def test_archive_entries_are_feasible_and_non_dominated(self):
        entries = self.result.archive_entries
        self.assertEqual(len(entries), self.result.archive_size)
        for entry in entries:
            self.assertTrue(is_feasible(entry.c1, entry.c2))
        for i, a in enumerate(entries):
            for j, b in enumerate(entries):
                if i != j:
                    self.assertFalse(dominates(a.objectives, b.objectives))

    def test_min_f1_f2_consistent_with_archive(self):
        entries = self.result.archive_entries
        if len(entries) == 0:
            self.assertIsNone(self.result.min_f1)
            self.assertIsNone(self.result.min_f2)
        else:
            self.assertEqual(self.result.min_f1, min(e.f1 for e in entries))
            self.assertEqual(self.result.min_f2, min(e.f2 for e in entries))

    def test_official_score_matches_direct_combine_scores_call(self):
        # Genuinely independent check: recomputes the score by calling the
        # official evaluator's combine_scores() directly, bypassing
        # utils.metrics entirely (unlike comparing against the same
        # metrics wrapper functions run_random_search itself already
        # calls internally, which would only prove self-consistency, not
        # agreement with the actual official calculation).
        from evaluator.constellations_udp import combine_scores

        points = [(e.f1, e.f2) for e in self.result.archive_entries]
        expected_score = combine_scores(points)
        self.assertEqual(self.result.official_score, expected_score)

    def test_hypervolume_matches_official_score_relationship(self):
        # run_random_search derives positive_hv as -official_score/10000.0
        # directly (Module 3's documented relationship), rather than
        # calling metrics.hypervolume() a second time - this test is a
        # regression guard on that arithmetic, not an independent
        # cross-check (see the test above for that).
        self.assertEqual(
            self.result.hypervolume, -self.result.official_score / 10000.0
        )


class TestReproducibility(unittest.TestCase):
    def test_same_seed_produces_identical_deterministic_results(self):
        config = BaselineConfig(seed=7, n_evaluations=25)
        result_a = run_random_search(config)
        result_b = run_random_search(config)

        self.assertEqual(result_a.n_feasible, result_b.n_feasible)
        self.assertEqual(result_a.n_infeasible, result_b.n_infeasible)
        self.assertEqual(result_a.n_invalid, result_b.n_invalid)
        self.assertEqual(result_a.archive_size, result_b.archive_size)
        self.assertEqual(result_a.official_score, result_b.official_score)
        self.assertEqual(result_a.hypervolume, result_b.hypervolume)
        self.assertEqual(result_a.min_f1, result_b.min_f1)
        self.assertEqual(result_a.min_f2, result_b.min_f2)
        self.assertEqual(result_a.archive_entries, result_b.archive_entries)
        # elapsed_seconds and any timestamp-derived values are explicitly
        # NOT compared - runtime is not expected to be reproducible.


class TestOutputFilesWithHistory(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp_dir_ctx = tempfile.TemporaryDirectory()
        cls.tmp_dir = cls.tmp_dir_ctx.name
        cls.n_evaluations = 20
        cls.config = BaselineConfig(
            seed=1,
            n_evaluations=cls.n_evaluations,
            output_dir=cls.tmp_dir,
            save_history=True,
        )
        cls.result = run_random_search(cls.config)

    @classmethod
    def tearDownClass(cls):
        cls.tmp_dir_ctx.cleanup()

    def test_summary_csv_exists_with_header_and_one_row(self):
        summary_path = os.path.join(self.tmp_dir, "baseline_summary.csv")
        self.assertTrue(os.path.exists(summary_path))
        with open(summary_path, newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        self.assertEqual(
            rows[0],
            [
                "seed",
                "n_evaluations",
                "n_feasible",
                "n_infeasible",
                "n_invalid",
                "archive_size",
                "official_score",
                "hypervolume",
                "elapsed_seconds",
                "min_f1",
                "min_f2",
            ],
        )
        self.assertEqual(len(rows), 2)  # header + 1 run

    def test_history_csv_exists_with_expected_rows_and_columns(self):
        history_files = glob.glob(os.path.join(self.tmp_dir, "baseline_history_*.csv"))
        self.assertEqual(len(history_files), 1)
        with open(history_files[0], newline="", encoding="utf-8") as f:
            rows = list(csv.reader(f))
        self.assertEqual(
            rows[0],
            [
                "eval_index",
                "chromosome",
                "f1",
                "f2",
                "c1",
                "c2",
                "feasible",
                "inserted",
                "invalid",
            ],
        )
        self.assertEqual(len(rows) - 1, self.n_evaluations)

    def test_pareto_archive_csv_matches_documented_behavior(self):
        archive_files = glob.glob(os.path.join(self.tmp_dir, "baseline_archive_*.csv"))
        if self.result.archive_size == 0:
            # Documented behavior: no file written for an empty archive.
            self.assertEqual(len(archive_files), 0)
        else:
            self.assertEqual(len(archive_files), 1)
            with open(archive_files[0], newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            n_genes = len(self.result.archive_entries[0].chromosome)
            expected_header = [f"x{i}" for i in range(n_genes)] + ["f1", "f2", "c1", "c2"]
            self.assertEqual(rows[0], expected_header)
            self.assertEqual(len(rows) - 1, self.result.archive_size)


class TestOutputFilesWithoutHistory(unittest.TestCase):
    def test_no_history_file_created_when_disabled(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            config = BaselineConfig(
                seed=2, n_evaluations=15, output_dir=tmp_dir, save_history=False
            )
            run_random_search(config)
            history_files = glob.glob(os.path.join(tmp_dir, "baseline_history_*.csv"))
            self.assertEqual(len(history_files), 0)

    def test_summary_csv_append_across_two_runs(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            config_a = BaselineConfig(seed=10, n_evaluations=15, output_dir=tmp_dir)
            config_b = BaselineConfig(seed=11, n_evaluations=15, output_dir=tmp_dir)
            run_random_search(config_a)
            run_random_search(config_b)

            summary_path = os.path.join(tmp_dir, "baseline_summary.csv")
            summary_files = glob.glob(os.path.join(tmp_dir, "baseline_summary*.csv"))
            self.assertEqual(len(summary_files), 1)

            with open(summary_path, newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))
            self.assertEqual(len(rows), 3)  # header + 2 runs
            self.assertEqual(rows[1][0], "10")
            self.assertEqual(rows[2][0], "11")

    def test_output_dir_none_writes_no_files(self):
        # Import the evaluator (and so construct the udp singleton) while
        # still in the real project root, BEFORE changing the working
        # directory below - the evaluator's one-time construction reads
        # rovers.txt via a path relative to cwd, but udp.fitness() itself
        # does not re-read it afterwards, so it remains safe to call once
        # already constructed, regardless of the process's current cwd.
        from evaluator.constellations_udp import udp  # noqa: F401

        original_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp_dir:
            try:
                os.chdir(tmp_dir)
                config = BaselineConfig(seed=3, n_evaluations=10, output_dir=None)
                run_random_search(config)
                # output_dir=None must write nothing anywhere; the
                # current working directory is where any accidental
                # relative-path write would land, so checking it directly
                # (rather than an unrelated directory the function never
                # touches) makes this assertion meaningful.
                self.assertEqual(os.listdir(tmp_dir), [])
            finally:
                os.chdir(original_cwd)


if __name__ == "__main__":
    unittest.main()
