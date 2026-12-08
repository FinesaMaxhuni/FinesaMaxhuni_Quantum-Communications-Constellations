"""Tests for experiments/hybrid_baseline.py.

Config and CSV tests are synthetic and cheap. The integration class runs
all four ablation arms against the official evaluator at tiny budgets
(~1.3 s per evaluation), writing only to temporary directories.

    python -m unittest tests.test_hybrid_baseline -v
"""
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
from experiments.hybrid_baseline import (
    HybridConfig,
    HybridRunResult,
    _write_archive_csv,
    _write_summary_csv,
    run_hybrid_baseline,
    variant_name,
)


class TestVariantNaming(unittest.TestCase):
    def test_all_four_arms(self):
        self.assertEqual(variant_name(False, False), "nsga2_control")
        self.assertEqual(variant_name(True, False), "nsga2_rover")
        self.assertEqual(variant_name(False, True), "nsga2_ls")
        self.assertEqual(variant_name(True, True), "hybrid_full")

    def test_config_exposes_variant(self):
        self.assertEqual(HybridConfig(seed=0, rover_aware=True).variant, "nsga2_rover")
        self.assertEqual(
            HybridConfig(seed=0, rover_aware=False, local_search=False).variant,
            "nsga2_control",
        )


class TestConfigValidation(unittest.TestCase):
    def test_defaults_match_the_150_tier(self):
        c = HybridConfig(seed=0)
        self.assertEqual(c.max_evaluations, 150)
        self.assertEqual(c.population_size, 30)
        self.assertEqual(c.n_generations, 4)
        self.assertEqual(c.params().budget_for_full_run, 150)
        self.assertTrue(c.rover_aware)
        self.assertFalse(c.local_search)

    def test_rejects_bool_seed(self):
        with self.assertRaises(TypeError):
            HybridConfig(seed=True)

    def test_rejects_non_positive_budget(self):
        with self.assertRaises(ValueError):
            HybridConfig(seed=0, max_evaluations=0)

    def test_algorithm_validation_is_delegated(self):
        with self.assertRaises(ValueError):
            HybridConfig(seed=0, population_size=1)
        with self.assertRaises(ValueError):
            HybridConfig(seed=0, local_search_mode="orbital")
        with self.assertRaises(ValueError):
            HybridConfig(seed=0, p_crossover=1.5)

    def test_rejects_non_str_output_dir(self):
        with self.assertRaises(TypeError):
            HybridConfig(seed=0, output_dir=5)

    def test_is_frozen(self):
        with self.assertRaises(Exception):
            HybridConfig(seed=0).seed = 2


def _synthetic_result(**over):
    base = dict(
        seed=1, variant="nsga2_rover", rover_aware=True, local_search=False,
        population_size=30, n_generations=4, max_evaluations=150,
        n_evaluations=150, n_ga_evaluations=150, n_ls_evaluations=0,
        n_generations_completed=4, n_feasible=140, n_infeasible=10, n_invalid=0,
        feasibility_rate=140 / 150, archive_size=3, official_score=-5500.0,
        hypervolume=0.55, elapsed_seconds=12.0, min_f1=0.8, min_f2=0.05,
        n_rover_repairs=40, n_ls_calls=0, n_ls_accepted=0,
        p_crossover=0.9, eta_c=15.0, eta_m=20.0, p_mutation_cont=0.1,
        p_mutation_int=0.1, p_swap=0.5, local_search_budget_fraction=0.1,
        local_search_mode="combined", archive_entries=(),
        stratified_init=False, gap_targeting=False,
        gap_injection_rate=0.20, n_gap_injected=0,
    )
    base.update(over)
    return HybridRunResult(**base)


class TestCsvWriting(unittest.TestCase):
    def test_summary_header_once_then_appends(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "hybrid_summary.csv")
            _write_summary_csv(_synthetic_result(seed=1), path)
            _write_summary_csv(_synthetic_result(seed=2, variant="hybrid_full"), path)
            with open(path, encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 2)
        self.assertEqual(rows[0]["seed"], "1")
        self.assertEqual(rows[1]["variant"], "hybrid_full")

    def test_summary_records_every_tracked_quantity(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "s.csv")
            _write_summary_csv(_synthetic_result(), path)
            with open(path, encoding="utf-8") as f:
                row = list(csv.DictReader(f))[0]
        for field in ("hypervolume", "feasibility_rate", "archive_size",
                      "elapsed_seconds", "n_evaluations", "n_ga_evaluations",
                      "n_ls_evaluations", "n_rover_repairs", "n_ls_accepted",
                      "variant", "rover_aware", "local_search",
                      "stratified_init", "gap_targeting", "gap_injection_rate",
                      "n_gap_injected"):
            self.assertIn(field, row)
            self.assertNotEqual(row[field], "")

    def test_archive_csv_schema_matches_the_other_algorithms(self):
        entries = (ArchiveEntry((0.5, 1, 2), 1.0, 2.0, -1.0, -2.0),)
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "a.csv")
            _write_archive_csv(entries, path)
            with open(path, encoding="utf-8") as f:
                rows = list(csv.reader(f))
        self.assertEqual(rows[0], ["x0", "x1", "x2", "f1", "f2", "c1", "c2"])

    def test_empty_archive_writes_no_file(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = os.path.join(tmp, "a.csv")
            _write_archive_csv((), path)
            self.assertFalse(os.path.exists(path))


class TestAllFourArmsIntegration(unittest.TestCase):
    """Runs every ablation arm against the real evaluator at equal budget."""

    BUDGET = 12

    @classmethod
    def setUpClass(cls):
        cls.tmp_ctx = tempfile.TemporaryDirectory()
        cls.tmp = cls.tmp_ctx.name
        cls.results = {}
        for rover in (False, True):
            for ls in (False, True):
                cfg = HybridConfig(
                    seed=20261207, max_evaluations=cls.BUDGET,
                    population_size=4, n_generations=2,
                    rover_aware=rover, local_search=ls,
                    local_search_budget_fraction=0.25,
                    output_dir=cls.tmp, save_history=True,
                )
                cls.results[cfg.variant] = run_hybrid_baseline(cfg)

        from evaluator.constellations_udp import udp

        cls.lb, cls.ub = udp.get_bounds()
        cls.n_int = udp.get_nix()

    @classmethod
    def tearDownClass(cls):
        cls.tmp_ctx.cleanup()

    def test_all_four_variants_produced_results(self):
        self.assertEqual(set(self.results),
                         {"nsga2_control", "nsga2_rover", "nsga2_ls", "hybrid_full"})

    def test_every_arm_used_the_same_budget(self):
        for name, r in self.results.items():
            self.assertLessEqual(r.n_evaluations, self.BUDGET, msg=name)
            self.assertEqual(r.n_evaluations, self.BUDGET, msg=name)

    def test_evaluation_counts_are_attributable(self):
        for name, r in self.results.items():
            self.assertEqual(r.n_ga_evaluations + r.n_ls_evaluations, r.n_evaluations)
            self.assertEqual(r.n_feasible + r.n_infeasible + r.n_invalid,
                             r.n_evaluations)

    def test_local_search_only_runs_when_enabled(self):
        self.assertEqual(self.results["nsga2_control"].n_ls_evaluations, 0)
        self.assertEqual(self.results["nsga2_rover"].n_ls_evaluations, 0)
        self.assertGreater(self.results["hybrid_full"].n_ls_evaluations, 0)

    def test_rover_repairs_only_happen_when_enabled(self):
        self.assertEqual(self.results["nsga2_control"].n_rover_repairs, 0)
        self.assertGreater(self.results["nsga2_rover"].n_rover_repairs, 0)

    def test_rover_aware_arms_are_fully_c1_feasible(self):
        for name in ("nsga2_rover", "hybrid_full"):
            files = glob.glob(os.path.join(self.tmp, f"hybrid_history_{name}_*.csv"))
            self.assertEqual(len(files), 1, msg=name)
            with open(files[0], encoding="utf-8") as f:
                rows = list(csv.DictReader(f))
            for row in rows:
                self.assertLessEqual(float(row["c1"]), 0.0, msg=name)

    def test_archives_are_feasible_and_non_dominated(self):
        for name, r in self.results.items():
            for e in r.archive_entries:
                self.assertTrue(is_feasible(e.c1, e.c2), msg=name)
            for i, a in enumerate(r.archive_entries):
                for j, b in enumerate(r.archive_entries):
                    if i != j:
                        self.assertFalse(dominates(a.objectives, b.objectives), msg=name)

    def test_archive_chromosomes_valid_against_real_bounds(self):
        n_cont = len(self.lb) - self.n_int
        for name, r in self.results.items():
            for e in r.archive_entries:
                self.assertEqual(len(e.chromosome), 20, msg=name)
                for i, v in enumerate(e.chromosome):
                    self.assertGreaterEqual(v, self.lb[i], msg=name)
                    self.assertLessEqual(v, self.ub[i], msg=name)
                    if i >= n_cont:
                        self.assertIsInstance(v, int, msg=name)

    def test_official_score_matches_direct_combine_scores(self):
        from evaluator.constellations_udp import combine_scores

        for name, r in self.results.items():
            points = [list(e.objectives) for e in r.archive_entries]
            self.assertAlmostEqual(r.official_score, combine_scores(points),
                                   places=10, msg=name)

    def test_hypervolume_matches_the_score_relationship(self):
        for name, r in self.results.items():
            self.assertAlmostEqual(r.hypervolume, -r.official_score / 10000.0,
                                   places=12, msg=name)

    def test_summary_csv_has_one_row_per_arm(self):
        path = os.path.join(self.tmp, "hybrid_summary.csv")
        with open(path, encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), 4)
        self.assertEqual({r["variant"] for r in rows},
                         {"nsga2_control", "nsga2_rover", "nsga2_ls", "hybrid_full"})

    def test_history_rows_are_tagged_by_source(self):
        files = glob.glob(os.path.join(self.tmp, "hybrid_history_hybrid_full_*.csv"))
        with open(files[0], encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        self.assertEqual(len(rows), self.BUDGET)
        self.assertEqual({r["source"] for r in rows}, {"ga", "ls"})

    def test_elapsed_time_is_recorded(self):
        for name, r in self.results.items():
            self.assertGreater(r.elapsed_seconds, 0.0, msg=name)


class TestReproducibility(unittest.TestCase):
    def test_same_seed_identical_for_the_full_hybrid(self):
        cfg = HybridConfig(seed=4242, max_evaluations=8, population_size=4,
                           n_generations=1, rover_aware=True, local_search=False)
        a = run_hybrid_baseline(cfg)
        b = run_hybrid_baseline(cfg)
        self.assertEqual(a.official_score, b.official_score)
        self.assertEqual(a.n_feasible, b.n_feasible)
        self.assertEqual([e.chromosome for e in a.archive_entries],
                         [e.chromosome for e in b.archive_entries])


class TestOutputDirNone(unittest.TestCase):
    def test_writes_nothing_when_output_dir_is_none(self):
        from evaluator.constellations_udp import udp  # noqa: F401

        cwd = os.getcwd()
        with tempfile.TemporaryDirectory() as tmp:
            try:
                os.chdir(tmp)
                cfg = HybridConfig(seed=5, max_evaluations=6, population_size=3,
                                   n_generations=1, rover_aware=True)
                r = run_hybrid_baseline(cfg)
                self.assertEqual(r.n_evaluations, 6)
                self.assertEqual(os.listdir(tmp), [])
            finally:
                os.chdir(cwd)


if __name__ == "__main__":
    unittest.main()
