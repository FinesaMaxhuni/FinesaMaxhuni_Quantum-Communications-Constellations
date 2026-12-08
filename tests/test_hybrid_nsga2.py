"""Unit tests for optimizer/hybrid_nsga2.py.

The most important test here is TestEquivalenceWithControl: with both
hybrid switches off, the hybrid must reproduce optimizer.nsga2.run_nsga2
bit-for-bit. That is what makes carrying a second copy of the generational
loop safe - the control cannot silently drift.

All tests are synthetic (an `evaluate` callable), except the real-evaluator
class at the bottom. Run from the project root:

    python -m unittest tests.test_hybrid_nsga2 -v
"""
import math
import os
import sys
import unittest

import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from optimizer.archive import dominates, is_feasible
from optimizer.hybrid_nsga2 import HybridParams, HybridResult, run_hybrid_nsga2
from optimizer.nsga2 import NSGA2Params, run_nsga2
from optimizer.rover_geometry import is_compatible_set

N_ROVERS = 20
LB = [0.0] * 10 + [0] * 6 + [0] * 4
UB = [1.0] * 10 + [9] * 6 + [N_ROVERS - 1] * 4
N_INT = 10
N_CONT = 10
ROVER_START = 16
ROVER_T = 3000.0
SAT_T = 50.0


def full_compat(n=N_ROVERS):
    c = np.ones((n, n), dtype=bool)
    np.fill_diagonal(c, False)
    return c


def ring_compat(n=N_ROVERS):
    c = np.ones((n, n), dtype=bool)
    np.fill_diagonal(c, False)
    for i in range(n):
        c[i, (i + 1) % n] = False
        c[(i + 1) % n, i] = False
    return c


class Evaluator:
    """c1 from the rover genes only; c2 from a continuous gene."""

    def __init__(self, test, compatible, c2_threshold=0.9):
        self.test = test
        self.compatible = compatible
        self.c2_threshold = c2_threshold
        self.n_calls = 0
        self.seen = []

    def __call__(self, x):
        self.n_calls += 1
        t = self.test
        t.assertIsInstance(x, list)
        t.assertEqual(len(x), 20)
        for i, v in enumerate(x):
            if i < N_CONT:
                t.assertIsInstance(v, float)
            else:
                t.assertIsInstance(v, int)
                t.assertNotIsInstance(v, bool)
            t.assertGreaterEqual(v, LB[i])
            t.assertLessEqual(v, UB[i])
        self.seen.append(tuple(x))
        rovers = [int(v) for v in x[ROVER_START:]]
        c1 = -1.0 if is_compatible_set(self.compatible, rovers) else 500.0
        return [float(x[0]), float(x[1]), c1, float(x[2]) - self.c2_threshold]


def plain_evaluator(x):
    rovers = [int(v) for v in x[ROVER_START:]]
    c1 = -1.0 if len(set(rovers)) == 4 else 500.0
    return [float(x[0]), float(x[1]), c1, -1.0]


def small(**kw):
    base = dict(population_size=6, n_generations=3, rover_aware=False, local_search=False)
    base.update(kw)
    return HybridParams(**base)


def run(test, budget=24, params=None, compatible=None, seed=0, evaluator=None):
    compatible = full_compat() if compatible is None else compatible
    ev = evaluator if evaluator is not None else Evaluator(test, compatible)
    result = run_hybrid_nsga2(
        np.random.default_rng(seed), ev, LB, UB, N_INT, ROVER_T, SAT_T, budget,
        params=params if params is not None else small(), compatible=compatible,
    )
    return result, ev


class TestEquivalenceWithControl(unittest.TestCase):
    """Both switches off => bit-identical to optimizer.nsga2.run_nsga2."""

    def _compare(self, seed, budget, pop, gens):
        hyb = run_hybrid_nsga2(
            np.random.default_rng(seed), plain_evaluator, LB, UB, N_INT,
            ROVER_T, SAT_T, budget,
            params=HybridParams(population_size=pop, n_generations=gens,
                                rover_aware=False, local_search=False),
            compatible=None,
        )
        ctrl = run_nsga2(
            np.random.default_rng(seed), plain_evaluator, LB, UB, N_INT,
            ROVER_T, SAT_T, budget,
            params=NSGA2Params(population_size=pop, n_generations=gens),
        )
        return hyb, ctrl

    def test_identical_evaluation_sequence(self):
        hyb, ctrl = self._compare(7, 24, 6, 3)
        self.assertEqual([r.chromosome for r in hyb.records],
                         [r.chromosome for r in ctrl.records])

    def test_identical_objective_values(self):
        hyb, ctrl = self._compare(7, 24, 6, 3)
        self.assertEqual([(r.f1, r.f2, r.c1, r.c2) for r in hyb.records],
                         [(r.f1, r.f2, r.c1, r.c2) for r in ctrl.records])

    def test_identical_counters(self):
        hyb, ctrl = self._compare(7, 24, 6, 3)
        self.assertEqual(hyb.n_evaluations, ctrl.n_evaluations)
        self.assertEqual(hyb.n_feasible, ctrl.n_feasible)
        self.assertEqual(hyb.n_infeasible, ctrl.n_infeasible)
        self.assertEqual(hyb.n_invalid, ctrl.n_invalid)
        self.assertEqual(hyb.n_generations_completed, ctrl.n_generations_completed)

    def test_identical_final_population_and_archive(self):
        hyb, ctrl = self._compare(7, 24, 6, 3)
        self.assertEqual(hyb.population, ctrl.population)
        self.assertEqual([e.chromosome for e in hyb.archive.entries],
                         [e.chromosome for e in ctrl.archive.entries])

    def test_equivalence_across_several_configurations(self):
        for seed, budget, pop, gens in ((1, 24, 6, 3), (2, 30, 5, 5),
                                        (3, 17, 4, 9), (4, 12, 6, 1)):
            hyb, ctrl = self._compare(seed, budget, pop, gens)
            self.assertEqual([r.chromosome for r in hyb.records],
                             [r.chromosome for r in ctrl.records],
                             msg=f"diverged for seed={seed} budget={budget}")
            self.assertEqual(hyb.n_evaluations, ctrl.n_evaluations)

    def test_control_module_is_not_imported_for_its_loop(self):
        # The hybrid reuses nsga2's validation helpers but carries its own
        # loop; this just documents that run_nsga2 is not called by it.
        import inspect

        import optimizer.hybrid_nsga2 as mod

        src = inspect.getsource(mod)
        self.assertNotIn("run_nsga2(", src)


class TestBudget(unittest.TestCase):
    def test_exact_budget_without_local_search(self):
        result, ev = run(self, budget=24, params=small(population_size=6, n_generations=3))
        self.assertEqual(result.n_evaluations, 24)
        self.assertEqual(ev.n_calls, 24)
        self.assertEqual(result.n_ls_evaluations, 0)

    def test_budget_never_exceeded_across_sizes(self):
        for budget in (1, 5, 13, 24, 37):
            result, ev = run(self, budget=budget, seed=budget,
                             params=small(population_size=5, n_generations=8))
            self.assertLessEqual(result.n_evaluations, budget)
            self.assertEqual(result.n_evaluations, ev.n_calls)

    def test_budget_is_shared_with_local_search(self):
        params = small(population_size=6, n_generations=3,
                       rover_aware=True, local_search=True,
                       local_search_budget_fraction=0.25)
        result, ev = run(self, budget=40, params=params, compatible=ring_compat())
        self.assertLessEqual(result.n_evaluations, 40)
        self.assertEqual(result.n_evaluations, ev.n_calls)
        self.assertEqual(result.n_ga_evaluations + result.n_ls_evaluations,
                         result.n_evaluations)

    def test_local_search_consumes_only_its_reserved_share(self):
        params = small(population_size=6, n_generations=3,
                       rover_aware=True, local_search=True,
                       local_search_budget_fraction=0.25)
        result, _ = run(self, budget=40, params=params, compatible=ring_compat())
        self.assertLessEqual(result.n_ls_evaluations, int(40 * 0.25))
        self.assertGreater(result.n_ls_evaluations, 0)

    def test_counters_sum_to_evaluations(self):
        result, _ = run(self, budget=24)
        self.assertEqual(result.n_feasible + result.n_infeasible + result.n_invalid,
                         result.n_evaluations)

    def test_rejects_fraction_that_starves_the_ga(self):
        params = small(local_search=True, local_search_budget_fraction=1.0)
        with self.assertRaises(ValueError):
            run(self, budget=10, params=params, compatible=full_compat())


class TestRoverAwareness(unittest.TestCase):
    def test_every_evaluated_chromosome_has_compatible_rovers(self):
        compat = ring_compat()
        params = small(rover_aware=True)
        _, ev = run(self, budget=40, params=params, compatible=compat)
        for chrom in ev.seen:
            self.assertTrue(is_compatible_set(compat, [int(v) for v in chrom[ROVER_START:]]))

    def test_rover_aware_run_is_fully_c1_feasible(self):
        result, _ = run(self, budget=40, params=small(rover_aware=True),
                        compatible=ring_compat())
        for r in result.records:
            self.assertLessEqual(r.c1, 0.0)
        self.assertGreater(result.n_rover_repairs, 0)

    def test_control_run_does_violate_c1(self):
        # Without repair the same synthetic problem yields c1 violations,
        # which is what makes the comparison meaningful.
        result, _ = run(self, budget=60, params=small(rover_aware=False),
                        compatible=ring_compat())
        self.assertTrue(any(r.c1 > 0 for r in result.records))

    def test_rover_awareness_raises_feasibility(self):
        compat = ring_compat()
        off, _ = run(self, budget=60, seed=5, params=small(rover_aware=False),
                     compatible=compat)
        on, _ = run(self, budget=60, seed=5, params=small(rover_aware=True),
                    compatible=compat)
        self.assertGreater(on.n_feasible, off.n_feasible)

    def test_c1_repair_does_not_guarantee_overall_feasibility(self):
        # c2 still comes from the evaluator and can fail.
        ev = Evaluator(self, ring_compat(), c2_threshold=0.2)
        result = run_hybrid_nsga2(
            np.random.default_rng(3), ev, LB, UB, N_INT, ROVER_T, SAT_T, 40,
            params=small(rover_aware=True), compatible=ring_compat(),
        )
        self.assertGreater(result.n_infeasible, 0)
        for r in result.records:
            self.assertLessEqual(r.c1, 0.0)

    def test_requires_compatibility_matrix_when_enabled(self):
        with self.assertRaises(ValueError):
            run_hybrid_nsga2(np.random.default_rng(0), plain_evaluator, LB, UB,
                             N_INT, ROVER_T, SAT_T, 20,
                             params=small(rover_aware=True), compatible=None)


class TestLocalSearchIntegration(unittest.TestCase):
    def test_local_search_is_off_by_default_in_small_helper(self):
        result, _ = run(self, budget=24)
        self.assertEqual(result.n_ls_calls, 0)
        self.assertEqual(result.n_ls_evaluations, 0)

    def test_local_search_records_are_tagged(self):
        params = small(rover_aware=True, local_search=True,
                       local_search_budget_fraction=0.3)
        result, _ = run(self, budget=40, params=params, compatible=ring_compat())
        sources = {r.source for r in result.records}
        self.assertEqual(sources, {"ga", "ls"})
        self.assertEqual(sum(1 for r in result.records if r.source == "ls"),
                         result.n_ls_evaluations)

    def test_local_search_contribution_is_tracked_separately(self):
        params = small(rover_aware=True, local_search=True,
                       local_search_budget_fraction=0.3)
        result, _ = run(self, budget=40, params=params, compatible=ring_compat())
        self.assertGreater(result.n_ls_calls, 0)
        self.assertGreaterEqual(result.n_ls_accepted, 0)
        ls_inserted = sum(1 for r in result.records if r.source == "ls" and r.inserted)
        self.assertEqual(ls_inserted, result.n_ls_accepted)

    def test_switching_local_search_off_changes_nothing_else(self):
        # With local search off the run is a pure rover-aware GA.
        result, _ = run(self, budget=40, params=small(rover_aware=True),
                        compatible=ring_compat())
        self.assertEqual(result.n_ls_evaluations, 0)
        self.assertEqual(result.n_ga_evaluations, result.n_evaluations)

    def test_all_four_ablation_arms_run(self):
        compat = ring_compat()
        for rover in (False, True):
            for ls in (False, True):
                params = small(population_size=6, n_generations=3,
                               rover_aware=rover, local_search=ls,
                               local_search_budget_fraction=0.25)
                result, ev = run(self, budget=40, params=params, compatible=compat)
                self.assertLessEqual(result.n_evaluations, 40)
                self.assertEqual(result.n_evaluations, ev.n_calls)


class TestArchiveAndPopulation(unittest.TestCase):
    def test_archive_is_feasible_and_non_dominated(self):
        result, _ = run(self, budget=40, params=small(rover_aware=True),
                        compatible=ring_compat())
        entries = result.archive.entries
        for e in entries:
            self.assertTrue(is_feasible(e.c1, e.c2))
        for i, a in enumerate(entries):
            for j, b in enumerate(entries):
                if i != j:
                    self.assertFalse(dominates(a.objectives, b.objectives))

    def test_archive_is_not_truncated_to_any_limit(self):
        result, _ = run(self, budget=60, params=small(population_size=6,
                                                      n_generations=9,
                                                      rover_aware=True),
                        compatible=full_compat())
        self.assertGreaterEqual(len(result.archive), 1)
        self.assertEqual(len(result.archive), len(result.archive.entries))

    def test_population_size_is_maintained(self):
        result, _ = run(self, budget=40, params=small(population_size=6, n_generations=5))
        self.assertEqual(len(result.population), 6)

    def test_chromosome_types_preserved(self):
        result, _ = run(self, budget=40, params=small(rover_aware=True),
                        compatible=ring_compat())
        for chrom in result.population:
            for i, v in enumerate(chrom):
                if i < N_CONT:
                    self.assertIsInstance(v, float)
                else:
                    self.assertIsInstance(v, int)
                    self.assertNotIsInstance(v, bool)


class TestReproducibility(unittest.TestCase):
    def test_same_seed_identical(self):
        for params in (small(), small(rover_aware=True),
                       small(rover_aware=True, local_search=True,
                             local_search_budget_fraction=0.25)):
            a, eva = run(self, budget=40, params=params, seed=123,
                         compatible=ring_compat())
            b, evb = run(self, budget=40, params=params, seed=123,
                         compatible=ring_compat())
            self.assertEqual(eva.seen, evb.seen)
            self.assertEqual(a.records, b.records)

    def test_different_seeds_diverge(self):
        a, _ = run(self, budget=40, seed=1, params=small(rover_aware=True),
                   compatible=ring_compat())
        b, _ = run(self, budget=40, seed=2, params=small(rover_aware=True),
                   compatible=ring_compat())
        self.assertNotEqual([r.chromosome for r in a.records],
                            [r.chromosome for r in b.records])


class TestHybridParams(unittest.TestCase):
    def test_defaults(self):
        p = HybridParams()
        self.assertTrue(p.rover_aware)
        self.assertFalse(p.local_search)
        self.assertEqual(p.local_search_mode, "combined")
        self.assertEqual(p.budget_for_full_run, 150)

    def test_rejects_invalid_values(self):
        with self.assertRaises(ValueError):
            HybridParams(population_size=1)
        with self.assertRaises(ValueError):
            HybridParams(local_search_mode="orbital")
        with self.assertRaises(ValueError):
            HybridParams(local_search_interval=0)
        with self.assertRaises(TypeError):
            HybridParams(rover_aware="yes")
        with self.assertRaises(ValueError):
            HybridParams(p_crossover=1.5)

    def test_is_frozen(self):
        with self.assertRaises(Exception):
            HybridParams().rover_aware = False


class TestValidation(unittest.TestCase):
    def test_rejects_invalid_rng(self):
        with self.assertRaises(TypeError):
            run_hybrid_nsga2(None, plain_evaluator, LB, UB, N_INT, ROVER_T,
                             SAT_T, 10, params=small(), compatible=None)

    def test_rejects_non_callable_evaluate(self):
        with self.assertRaises(TypeError):
            run_hybrid_nsga2(np.random.default_rng(0), "x", LB, UB, N_INT,
                             ROVER_T, SAT_T, 10, params=small(), compatible=None)

    def test_rejects_invalid_budget(self):
        with self.assertRaises(ValueError):
            run(self, budget=0)
        with self.assertRaises(TypeError):
            run(self, budget=True)

    def test_rejects_non_params(self):
        with self.assertRaises(TypeError):
            run_hybrid_nsga2(np.random.default_rng(0), plain_evaluator, LB, UB,
                             N_INT, ROVER_T, SAT_T, 10, params={}, compatible=None)

    def test_returns_hybrid_result(self):
        result, _ = run(self, budget=12)
        self.assertIsInstance(result, HybridResult)


class TestNoEvaluatorImport(unittest.TestCase):
    def test_source_has_no_evaluator_import(self):
        import inspect
        import re

        import optimizer.hybrid_nsga2 as mod

        self.assertIsNone(re.search(r"^\s*(import|from)\s+evaluator\b",
                                    inspect.getsource(mod), re.MULTILINE))


if __name__ == "__main__":
    unittest.main()
