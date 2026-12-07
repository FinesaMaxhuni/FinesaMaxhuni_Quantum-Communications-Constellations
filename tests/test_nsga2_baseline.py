"""Tests for experiments/nsga2_baseline.py.

Configuration and CSV-writing tests are synthetic and cheap. The
integration tests at the bottom DO initialize the official evaluator and
run real NSGA-II optimizations, mirroring
tests/test_baseline.py::TestRandomSearchSmoke; they use deliberately tiny
budgets to keep the suite's runtime reasonable (each evaluator call costs
roughly one second).

All file writes go to tempfile.TemporaryDirectory() locations, never into
the real experiments/results/ folders. Run from the project root:

    python -m unittest tests.test_nsga2_baseline -v
"""
import ast
import csv
import glob
import math
import os
import sys
import tempfile
import unittest

import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from optimizer.archive import ArchiveEntry, dominates, is_feasible
from optimizer.nsga2 import NSGA2Params
from experiments.nsga2_baseline import (
    ALGORITHM_NAME,
    NSGA2Config,
    NSGA2RunResult,
    _write_archive_csv,
    _write_summary_csv,
    run_nsga2_baseline,
)


# ---------------------------------------------------------------------------
# Configuration validation (no evaluator needed)
# ---------------------------------------------------------------------------


class TestNSGA2ConfigValidation(unittest.TestCase):
    def test_defaults_are_the_approved_150_evaluation_tier(self):
        config = NSGA2Config(seed=0)
        self.assertEqual(config.max_evaluations, 150)
        self.assertEqual(config.population_size, 30)
        self.assertEqual(config.n_generations, 4)
        self.assertEqual(config.params().budget_for_full_run, 150)
        self.assertIsNone(config.output_dir)
        self.assertFalse(config.save_history)

    def test_params_returns_matching_nsga2_params(self):
        config = NSGA2Config(seed=1, population_size=8, n_generations=3, eta_c=11.0)
        params = config.params()
        self.assertIsInstance(params, NSGA2Params)
        self.assertEqual(params.population_size, 8)
        self.assertEqual(params.n_generations, 3)
        self.assertEqual(params.eta_c, 11.0)

    def test_rejects_bool_seed(self):
        with self.assertRaises(TypeError):
            NSGA2Config(seed=True)

    def test_rejects_float_seed(self):
        with self.assertRaises(TypeError):
            NSGA2Config(seed=1.5)

    def test_rejects_non_positive_max_evaluations(self):
        with self.assertRaises(ValueError):
            NSGA2Config(seed=0, max_evaluations=0)
        with self.assertRaises(ValueError):
            NSGA2Config(seed=0, max_evaluations=-10)

    def test_rejects_bool_max_evaluations(self):
        with self.assertRaises(TypeError):
            NSGA2Config(seed=0, max_evaluations=True)

    def test_rejects_non_bool_save_history(self):
        with self.assertRaises(TypeError):
            NSGA2Config(seed=0, save_history="yes")

    def test_rejects_non_str_output_dir(self):
        with self.assertRaises(TypeError):
            NSGA2Config(seed=0, output_dir=123)

    def test_algorithm_parameter_validation_is_delegated(self):
        # NSGA2Params owns the rules; the config must surface them at
        # construction time rather than at run time.
        with self.assertRaises(ValueError):
            NSGA2Config(seed=0, population_size=1)
        with self.assertRaises(ValueError):
            NSGA2Config(seed=0, n_generations=-1)
        with self.assertRaises(ValueError):
            NSGA2Config(seed=0, p_crossover=1.5)
        with self.assertRaises(ValueError):
            NSGA2Config(seed=0, eta_c=0.0)
        with self.assertRaises(ValueError):
            NSGA2Config(seed=0, p_mutation_int=-0.1)

    def test_is_frozen(self):
        config = NSGA2Config(seed=0)
        with self.assertRaises(Exception):
            config.seed = 5


# ---------------------------------------------------------------------------
# CSV writers (synthetic entries, no evaluator needed)
# ---------------------------------------------------------------------------


def _synthetic_result(**overrides) -> NSGA2RunResult:
    base = dict(
        seed=7,
        algorithm=ALGORITHM_NAME,
        population_size=30,
        n_generations=4,
        max_evaluations=150,
        n_evaluations=150,
        n_generations_completed=4,
        n_feasible=90,
        n_infeasible=60,
        n_invalid=0,
        feasibility_rate=0.6,
        archive_size=2,
        official_score=-5000.0,
        hypervolume=0.5,
        elapsed_seconds=12.5,
        min_f1=0.8,
        min_f2=0.05,
        p_crossover=0.9,
        eta_c=15.0,
        eta_m=20.0,
        p_mutation_cont=0.1,
        p_mutation_int=0.1,
        p_swap=0.5,
        archive_entries=(),
    )
    base.update(overrides)
    return NSGA2RunResult(**base)


class TestCsvWritingSynthetic(unittest.TestCase):
    def test_archive_csv_columns_and_rows(self):
        entries = (
            ArchiveEntry((0.5, 1, 2), 1.0, 2.0, -1.0, -2.0),
            ArchiveEntry((0.7, 3, 4), 2.0, 1.0, -3.0, -4.0),
        )
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "archive.csv")
            _write_archive_csv(entries, path)
            with open(path, newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))
        self.assertEqual(rows[0], ["x0", "x1", "x2", "f1", "f2", "c1", "c2"])
        self.assertEqual(len(rows), 3)
        self.assertEqual(rows[1], ["0.5", "1", "2", "1.0", "2.0", "-1.0", "-2.0"])

    def test_empty_archive_writes_no_file(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "archive.csv")
            _write_archive_csv((), path)
            self.assertFalse(os.path.exists(path))

    def test_summary_csv_writes_header_once_and_appends(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "nsga2_summary.csv")
            _write_summary_csv(_synthetic_result(seed=1), path)
            _write_summary_csv(_synthetic_result(seed=2), path)
            with open(path, newline="", encoding="utf-8") as f:
                rows = list(csv.reader(f))
        self.assertEqual(len(rows), 3)  # header + 2 data rows
        self.assertEqual(rows[0][0], "seed")
        self.assertIn("population_size", rows[0])
        self.assertIn("p_crossover", rows[0])
        self.assertIn("eta_m", rows[0])
        self.assertEqual(rows[1][0], "1")
        self.assertEqual(rows[2][0], "2")

    def test_summary_csv_records_every_algorithm_parameter(self):
        with tempfile.TemporaryDirectory() as tmp_dir:
            path = os.path.join(tmp_dir, "nsga2_summary.csv")
            _write_summary_csv(_synthetic_result(), path)
            with open(path, newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
        row = rows[0]
        for field in (
            "population_size", "n_generations", "max_evaluations",
            "n_evaluations", "n_generations_completed", "feasibility_rate",
            "p_crossover", "eta_c", "eta_m", "p_mutation_cont",
            "p_mutation_int", "p_swap", "elapsed_seconds",
        ):
            self.assertIn(field, row)
            self.assertNotEqual(row[field], "")
        self.assertEqual(row["algorithm"], ALGORITHM_NAME)


# ---------------------------------------------------------------------------
# Integration: real official evaluator (expensive - tiny budgets)
# ---------------------------------------------------------------------------


class TestNSGA2Integration(unittest.TestCase):
    """One real NSGA-II run, shared across many assertions.

    Budget: population 6 over 2 offspring generations = 18 evaluations
    (~18 s). Covers the integration checklist: the algorithm initializes,
    evaluates real chromosomes, generates valid offspring, completes at
    least one generation, respects the budget, returns a feasible
    non-dominated archive, and produces finite objective/constraint values.
    """

    @classmethod
    def setUpClass(cls):
        cls.tmp_dir_ctx = tempfile.TemporaryDirectory()
        cls.tmp_dir = cls.tmp_dir_ctx.name
        cls.config = NSGA2Config(
            seed=20261207,
            max_evaluations=18,
            population_size=6,
            n_generations=2,
            output_dir=cls.tmp_dir,
            save_history=True,
        )
        cls.result = run_nsga2_baseline(cls.config)

        from evaluator.constellations_udp import udp

        cls.lb, cls.ub = udp.get_bounds()
        cls.n_int = udp.get_nix()
        cls.n_vars = len(cls.lb)
        cls.n_cont = cls.n_vars - cls.n_int

    @classmethod
    def tearDownClass(cls):
        cls.tmp_dir_ctx.cleanup()

    def test_returns_an_nsga2_run_result(self):
        self.assertIsInstance(self.result, NSGA2RunResult)
        self.assertEqual(self.result.algorithm, ALGORITHM_NAME)

    def test_budget_is_respected_exactly(self):
        self.assertEqual(self.result.n_evaluations, 18)
        self.assertLessEqual(self.result.n_evaluations, self.config.max_evaluations)

    def test_at_least_one_generation_completed(self):
        self.assertGreaterEqual(self.result.n_generations_completed, 1)
        self.assertEqual(self.result.n_generations_completed, 2)

    def test_counters_sum_to_total_evaluations(self):
        self.assertEqual(
            self.result.n_feasible
            + self.result.n_infeasible
            + self.result.n_invalid,
            self.result.n_evaluations,
        )

    def test_feasibility_rate_matches_counters(self):
        self.assertAlmostEqual(
            self.result.feasibility_rate,
            self.result.n_feasible / self.result.n_evaluations,
        )

    def test_no_invalid_evaluations_on_the_real_evaluator(self):
        # Consistent with all 1,600 recorded Random Search evaluations.
        self.assertEqual(self.result.n_invalid, 0)

    def test_archive_entries_are_feasible_and_non_dominated(self):
        entries = self.result.archive_entries
        for entry in entries:
            self.assertTrue(is_feasible(entry.c1, entry.c2))
        for i, a in enumerate(entries):
            for j, b in enumerate(entries):
                if i != j:
                    self.assertFalse(dominates(a.objectives, b.objectives))

    def test_archive_objective_and_constraint_values_are_finite(self):
        for entry in self.result.archive_entries:
            for value in (entry.f1, entry.f2, entry.c1, entry.c2):
                self.assertTrue(math.isfinite(value))

    def test_archive_chromosomes_have_valid_mixed_structure(self):
        for entry in self.result.archive_entries:
            self.assertEqual(len(entry.chromosome), self.n_vars)
            for i, value in enumerate(entry.chromosome):
                self.assertGreaterEqual(value, self.lb[i])
                self.assertLessEqual(value, self.ub[i])
                if i >= self.n_cont:
                    self.assertIsInstance(value, int)
                    self.assertNotIsInstance(value, bool)

    def test_official_score_matches_a_direct_combine_scores_call(self):
        from evaluator.constellations_udp import combine_scores

        points = [list(e.objectives) for e in self.result.archive_entries]
        self.assertAlmostEqual(
            self.result.official_score, combine_scores(points), places=10
        )

    def test_hypervolume_matches_official_score_relationship(self):
        self.assertAlmostEqual(
            self.result.hypervolume,
            -self.result.official_score / 10000.0,
            places=12,
        )

    def test_archive_size_matches_entry_count(self):
        self.assertEqual(self.result.archive_size, len(self.result.archive_entries))

    def test_min_f1_f2_consistent_with_archive(self):
        entries = self.result.archive_entries
        if entries:
            self.assertAlmostEqual(
                self.result.min_f1, min(e.f1 for e in entries)
            )
            self.assertAlmostEqual(
                self.result.min_f2, min(e.f2 for e in entries)
            )
        else:
            self.assertIsNone(self.result.min_f1)
            self.assertIsNone(self.result.min_f2)

    def test_elapsed_seconds_is_positive(self):
        self.assertGreater(self.result.elapsed_seconds, 0.0)

    def test_summary_csv_written_with_one_row(self):
        path = os.path.join(self.tmp_dir, "nsga2_summary.csv")
        self.assertTrue(os.path.exists(path))
        with open(path, newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 1)
        self.assertEqual(int(rows[0]["seed"]), self.config.seed)
        self.assertEqual(int(rows[0]["n_evaluations"]), 18)
        self.assertEqual(rows[0]["algorithm"], ALGORITHM_NAME)

    def test_archive_csv_written(self):
        files = glob.glob(os.path.join(self.tmp_dir, "nsga2_archive_*.csv"))
        if self.result.archive_size > 0:
            self.assertEqual(len(files), 1)
            with open(files[0], newline="", encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            self.assertEqual(len(rows), self.result.archive_size)
        else:
            self.assertEqual(files, [])

    def test_history_csv_has_one_row_per_evaluation(self):
        files = glob.glob(os.path.join(self.tmp_dir, "nsga2_history_*.csv"))
        self.assertEqual(len(files), 1)
        with open(files[0], newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 18)
        self.assertEqual([int(r["eval_index"]) for r in rows], list(range(18)))

    def test_history_generation_labels_match_the_schedule(self):
        files = glob.glob(os.path.join(self.tmp_dir, "nsga2_history_*.csv"))
        with open(files[0], newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        generations = [int(r["generation"]) for r in rows]
        self.assertEqual(generations[:6], [0] * 6)
        self.assertEqual(sorted(set(generations)), [0, 1, 2])

    def test_every_evaluated_chromosome_in_history_is_valid(self):
        # Round-trips the written CSV, so this also checks that the stored
        # chromosomes keep their genuine int/float split.
        files = glob.glob(os.path.join(self.tmp_dir, "nsga2_history_*.csv"))
        with open(files[0], newline="", encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 18)
        for row in rows:
            chromosome = ast.literal_eval(row["chromosome"])
            self.assertEqual(len(chromosome), self.n_vars)
            for i, value in enumerate(chromosome):
                self.assertGreaterEqual(value, self.lb[i])
                self.assertLessEqual(value, self.ub[i])
                if i >= self.n_cont:
                    self.assertIsInstance(value, int)
                else:
                    self.assertIsInstance(value, float)

    def test_constraint_thresholds_came_from_the_evaluator(self):
        from evaluator.constellations_udp import udp

        # The run passed udp's own attributes through; confirm they are the
        # documented values rather than numbers hardcoded in our modules.
        self.assertEqual(udp._min_rover_dist, 3000)
        self.assertEqual(udp._min_sat_dist, 50)


class TestNSGA2OutputDirNone(unittest.TestCase):
    def test_output_dir_none_writes_no_files(self):
        # Import the evaluator first: the singleton is already constructed,
        # so chdir-ing afterwards cannot break its relative dataset path.
        from evaluator.constellations_udp import udp  # noqa: F401

        original_cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp_dir:
            try:
                os.chdir(tmp_dir)
                config = NSGA2Config(
                    seed=5, max_evaluations=6, population_size=3, n_generations=1
                )
                result = run_nsga2_baseline(config)
                self.assertEqual(result.n_evaluations, 6)
                self.assertEqual(os.listdir(tmp_dir), [])
            finally:
                os.chdir(original_cwd)


class TestNSGA2Reproducibility(unittest.TestCase):
    def test_same_seed_produces_identical_results(self):
        config = NSGA2Config(
            seed=4242, max_evaluations=8, population_size=4, n_generations=1
        )
        first = run_nsga2_baseline(config)
        second = run_nsga2_baseline(config)

        self.assertEqual(first.n_evaluations, second.n_evaluations)
        self.assertEqual(first.n_feasible, second.n_feasible)
        self.assertEqual(first.archive_size, second.archive_size)
        self.assertEqual(first.official_score, second.official_score)
        self.assertEqual(
            [e.chromosome for e in first.archive_entries],
            [e.chromosome for e in second.archive_entries],
        )
        self.assertEqual(
            [e.objectives for e in first.archive_entries],
            [e.objectives for e in second.archive_entries],
        )


if __name__ == "__main__":
    unittest.main()
