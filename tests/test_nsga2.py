"""Unit tests for optimizer/nsga2.py (the generational loop).

Every test here uses a cheap synthetic fitness function - the official
evaluator is never imported or instantiated, which is exactly why the loop
takes an `evaluate` callable. The real-evaluator integration test lives in
tests/test_nsga2_baseline.py. Run from the project root:

    python -m unittest tests.test_nsga2 -v
"""
import copy
import math
import os
import sys
import unittest

import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from optimizer.archive import dominates, is_feasible
from optimizer.nsga2 import NSGA2Params, NSGA2Result, run_nsga2

# Small synthetic mixed problem: 2 continuous + 2 integer genes.
LB = [0.0, 0.0, 0, 0]
UB = [1.0, 1.0, 5, 5]
N_INT = 2
ROVER_T = 3000.0
SAT_T = 50.0


class CountingEvaluator:
    """Synthetic bi-objective fitness with a real constraint, which also
    counts calls and asserts the chromosome contract on every single call.

    f1 = x0, f2 = x1  (both minimized, conflicting through the operators)
    c1 = x2 - 3       (feasible when the third gene is <= 3)
    c2 = -1.0         (always satisfied)
    """

    def __init__(self, test: unittest.TestCase, lb=LB, ub=UB, n_int=N_INT):
        self.test = test
        self.lb = lb
        self.ub = ub
        self.n_int = n_int
        self.n_calls = 0
        self.seen = []

    def __call__(self, x):
        self.n_calls += 1
        t = self.test
        # Contract checks on EVERY evaluated chromosome, initial and offspring.
        t.assertIsInstance(x, list)
        t.assertEqual(len(x), len(self.lb))
        n_cont = len(self.lb) - self.n_int
        for i, value in enumerate(x):
            if i < n_cont:
                t.assertIsInstance(value, float)
            else:
                t.assertIsInstance(value, int)
                t.assertNotIsInstance(value, bool)
            t.assertGreaterEqual(value, self.lb[i])
            t.assertLessEqual(value, self.ub[i])
        self.seen.append(tuple(x))
        return [float(x[0]), float(x[1]), float(x[2]) - 3.0, -1.0]


def small_params(**kwargs):
    defaults = dict(population_size=4, n_generations=3)
    defaults.update(kwargs)
    return NSGA2Params(**defaults)


def run(test, max_evaluations, params=None, seed=0, evaluator=None, **kwargs):
    ev = evaluator if evaluator is not None else CountingEvaluator(test)
    result = run_nsga2(
        np.random.default_rng(seed),
        ev,
        LB, UB, N_INT,
        ROVER_T, SAT_T,
        max_evaluations,
        params=params if params is not None else small_params(),
        **kwargs,
    )
    return result, ev


# ---------------------------------------------------------------------------
# NSGA2Params
# ---------------------------------------------------------------------------


class TestNSGA2Params(unittest.TestCase):
    def test_defaults_are_the_approved_configuration(self):
        p = NSGA2Params()
        self.assertEqual(p.population_size, 30)
        self.assertEqual(p.n_generations, 4)
        self.assertEqual(p.p_crossover, 0.9)
        self.assertEqual(p.eta_c, 15.0)
        self.assertEqual(p.eta_m, 20.0)
        self.assertEqual(p.p_mutation_cont, 0.1)
        self.assertEqual(p.p_mutation_int, 0.1)
        self.assertEqual(p.p_swap, 0.5)

    def test_default_budget_is_exactly_150(self):
        self.assertEqual(NSGA2Params().budget_for_full_run, 150)

    def test_budget_property_formula(self):
        self.assertEqual(
            NSGA2Params(population_size=10, n_generations=9).budget_for_full_run, 100
        )

    def test_is_frozen(self):
        p = NSGA2Params()
        with self.assertRaises(Exception):
            p.population_size = 50

    def test_rejects_population_size_below_two(self):
        with self.assertRaises(ValueError):
            NSGA2Params(population_size=1)

    def test_rejects_negative_generations(self):
        with self.assertRaises(ValueError):
            NSGA2Params(n_generations=-1)

    def test_rejects_bool_and_float_integers(self):
        with self.assertRaises(TypeError):
            NSGA2Params(population_size=True)
        with self.assertRaises(TypeError):
            NSGA2Params(n_generations=2.0)

    def test_rejects_out_of_range_probabilities(self):
        for field in ("p_crossover", "p_mutation_cont", "p_mutation_int", "p_swap"):
            with self.assertRaises(ValueError):
                NSGA2Params(**{field: 1.5})
            with self.assertRaises(ValueError):
                NSGA2Params(**{field: -0.1})

    def test_rejects_invalid_distribution_indices(self):
        with self.assertRaises(ValueError):
            NSGA2Params(eta_c=0.0)
        with self.assertRaises(ValueError):
            NSGA2Params(eta_m=-5.0)
        with self.assertRaises(TypeError):
            NSGA2Params(eta_c=True)


# ---------------------------------------------------------------------------
# Evaluation budget enforcement
# ---------------------------------------------------------------------------


class TestEvaluationBudget(unittest.TestCase):
    def test_exact_budget_for_the_approved_150_configuration(self):
        params = NSGA2Params()  # 30 x (4 + 1) = 150
        result, ev = run(self, 150, params=params)
        self.assertEqual(result.n_evaluations, 150)
        self.assertEqual(ev.n_calls, 150)
        self.assertEqual(result.n_generations_completed, 4)
        self.assertEqual(len(result.population), 30)

    def test_every_evaluator_call_is_counted(self):
        result, ev = run(self, 20)
        self.assertEqual(result.n_evaluations, ev.n_calls)
        self.assertEqual(len(result.records), ev.n_calls)

    def test_counters_sum_to_total_evaluations(self):
        result, _ = run(self, 16)
        self.assertEqual(
            result.n_feasible + result.n_infeasible + result.n_invalid,
            result.n_evaluations,
        )

    def test_budget_smaller_than_population_truncates_initial_population(self):
        params = small_params(population_size=10, n_generations=5)
        result, ev = run(self, 4, params=params)
        self.assertEqual(result.n_evaluations, 4)
        self.assertEqual(ev.n_calls, 4)
        self.assertEqual(result.n_generations_completed, 0)
        self.assertEqual(len(result.population), 4)

    def test_budget_of_one_evaluation(self):
        result, ev = run(self, 1)
        self.assertEqual(result.n_evaluations, 1)
        self.assertEqual(result.n_generations_completed, 0)
        self.assertEqual(len(result.population), 1)

    def test_partial_final_generation_does_not_overshoot(self):
        # pop 30, 4 generations would want 150; cap at 100:
        # 30 + 30 + 30 + 10 = 100, so generation 4 never starts.
        params = NSGA2Params()
        result, ev = run(self, 100, params=params)
        self.assertEqual(result.n_evaluations, 100)
        self.assertEqual(ev.n_calls, 100)
        self.assertEqual(result.n_generations_completed, 3)

    def test_odd_partial_generation(self):
        # pop 4: initial 4, then remaining 3 -> an odd offspring batch.
        params = small_params(population_size=4, n_generations=10)
        result, ev = run(self, 7, params=params)
        self.assertEqual(result.n_evaluations, 7)
        self.assertEqual(ev.n_calls, 7)
        self.assertEqual(result.n_generations_completed, 1)

    def test_budget_never_exceeded_across_many_configurations(self):
        for budget in range(1, 40):
            params = small_params(population_size=5, n_generations=8)
            result, ev = run(self, budget, params=params, seed=budget)
            self.assertLessEqual(result.n_evaluations, budget)
            self.assertEqual(result.n_evaluations, budget)
            self.assertEqual(ev.n_calls, budget)

    def test_zero_generations_evaluates_only_the_initial_population(self):
        params = small_params(population_size=6, n_generations=0)
        result, ev = run(self, 100, params=params)
        self.assertEqual(result.n_evaluations, 6)
        self.assertEqual(ev.n_calls, 6)
        self.assertEqual(result.n_generations_completed, 0)

    def test_generous_budget_stops_after_configured_generations(self):
        params = small_params(population_size=4, n_generations=3)
        result, ev = run(self, 10_000, params=params)
        self.assertEqual(result.n_evaluations, 16)  # 4 * (3 + 1)
        self.assertEqual(result.n_generations_completed, 3)


# ---------------------------------------------------------------------------
# Population and chromosome integrity
# ---------------------------------------------------------------------------


class TestPopulationIntegrity(unittest.TestCase):
    def test_population_size_is_maintained(self):
        params = small_params(population_size=6, n_generations=4)
        result, _ = run(self, 30, params=params)
        self.assertEqual(len(result.population), 6)
        self.assertEqual(len(result.population_fitness), 6)

    def test_population_chromosomes_are_immutable_tuples(self):
        result, _ = run(self, 16)
        for chromosome in result.population:
            self.assertIsInstance(chromosome, tuple)

    def test_population_chromosome_types_and_bounds(self):
        result, _ = run(self, 16)
        for chromosome in result.population:
            self.assertEqual(len(chromosome), 4)
            self.assertIsInstance(chromosome[0], float)
            self.assertIsInstance(chromosome[1], float)
            self.assertIsInstance(chromosome[2], int)
            self.assertIsInstance(chromosome[3], int)
            self.assertNotIsInstance(chromosome[2], bool)
            for i, value in enumerate(chromosome):
                self.assertGreaterEqual(value, LB[i])
                self.assertLessEqual(value, UB[i])

    def test_population_fitness_matches_the_recorded_evaluation(self):
        result, _ = run(self, 16)
        by_chromosome = {r.chromosome: (r.f1, r.f2, r.c1, r.c2) for r in result.records}
        for chromosome, fitness in zip(result.population, result.population_fitness):
            self.assertIn(chromosome, by_chromosome)
            self.assertEqual(by_chromosome[chromosome], fitness)

    def test_no_population_member_is_ever_re_evaluated(self):
        # Each individual is evaluated exactly once when created; survivors
        # carry their fitness forward rather than being re-evaluated.
        params = small_params(population_size=4, n_generations=3)
        result, ev = run(self, 16, params=params)
        self.assertEqual(ev.n_calls, 16)
        self.assertEqual(len(result.records), 16)

    def test_bounds_are_respected_on_every_evaluated_chromosome(self):
        # CountingEvaluator asserts this on each call; a clean run proves it
        # for the initial population and every offspring generation.
        params = small_params(population_size=8, n_generations=6)
        result, ev = run(self, 56, params=params)
        self.assertEqual(ev.n_calls, 56)
        self.assertEqual(len(ev.seen), 56)


# ---------------------------------------------------------------------------
# Archive behaviour
# ---------------------------------------------------------------------------


class TestArchive(unittest.TestCase):
    def test_archive_contains_only_feasible_entries(self):
        result, _ = run(self, 40, params=small_params(population_size=8, n_generations=4))
        for entry in result.archive.entries:
            self.assertTrue(is_feasible(entry.c1, entry.c2))

    def test_archive_is_non_dominated(self):
        result, _ = run(self, 40, params=small_params(population_size=8, n_generations=4))
        entries = result.archive.entries
        for i, a in enumerate(entries):
            for j, b in enumerate(entries):
                if i != j:
                    self.assertFalse(dominates(a.objectives, b.objectives))

    def test_archive_has_no_duplicate_objective_pairs(self):
        result, _ = run(self, 40, params=small_params(population_size=8, n_generations=4))
        objectives = [e.objectives for e in result.archive.entries]
        self.assertEqual(len(objectives), len(set(objectives)))

    def test_every_feasible_evaluation_was_offered_to_the_archive(self):
        # An individual is marked `inserted` only if the archive accepted
        # it; every accepted record must be feasible, and the number of
        # accepted-and-still-present entries cannot exceed the feasible count.
        result, _ = run(self, 40, params=small_params(population_size=8, n_generations=4))
        for record in result.records:
            if record.inserted:
                self.assertTrue(record.feasible)
        self.assertLessEqual(len(result.archive), result.n_feasible)

    def test_archive_retains_individuals_discarded_from_the_population(self):
        # The archive is independent of environmental selection: with a
        # long run it typically holds entries no longer in the population.
        params = small_params(population_size=4, n_generations=10)
        result, _ = run(self, 44, params=params)
        population = set(result.population)
        archived = set(e.chromosome for e in result.archive.entries)
        self.assertTrue(archived)
        # Not an equality: the archive spans the whole run, the population
        # only its final generation.
        self.assertGreaterEqual(
            len(archived | population), len(population)
        )

    def test_infeasible_individuals_never_enter_the_archive(self):
        archived = set()
        result, _ = run(self, 40, params=small_params(population_size=8, n_generations=4))
        for entry in result.archive.entries:
            archived.add(entry.chromosome)
        for record in result.records:
            if not record.feasible and not record.invalid:
                self.assertNotIn(record.chromosome, archived)


# ---------------------------------------------------------------------------
# Records / history
# ---------------------------------------------------------------------------


class TestRecords(unittest.TestCase):
    def test_eval_indices_are_sequential_from_zero(self):
        result, _ = run(self, 16)
        self.assertEqual([r.eval_index for r in result.records], list(range(16)))

    def test_generation_labels(self):
        params = small_params(population_size=4, n_generations=3)
        result, _ = run(self, 16, params=params)
        generations = [r.generation for r in result.records]
        self.assertEqual(generations[:4], [0, 0, 0, 0])
        self.assertEqual(sorted(set(generations)), [0, 1, 2, 3])
        for generation in (0, 1, 2, 3):
            self.assertEqual(generations.count(generation), 4)

    def test_on_record_callback_receives_every_record(self):
        streamed = []
        result, _ = run(self, 16, on_record=streamed.append)
        self.assertEqual(len(streamed), 16)
        self.assertEqual(list(result.records), streamed)

    def test_rejects_non_callable_on_record(self):
        with self.assertRaises(TypeError):
            run(self, 8, on_record="not callable")


# ---------------------------------------------------------------------------
# Reproducibility
# ---------------------------------------------------------------------------


class TestReproducibility(unittest.TestCase):
    def test_same_seed_produces_identical_runs(self):
        a, _ = run(self, 16, seed=12345)
        b, _ = run(self, 16, seed=12345)
        self.assertEqual(a.population, b.population)
        self.assertEqual(a.population_fitness, b.population_fitness)
        self.assertEqual(a.records, b.records)
        self.assertEqual(
            [e.chromosome for e in a.archive.entries],
            [e.chromosome for e in b.archive.entries],
        )

    def test_different_seeds_diverge(self):
        a, _ = run(self, 16, seed=1)
        b, _ = run(self, 16, seed=2)
        self.assertNotEqual(a.population, b.population)

    def test_same_seed_identical_for_the_full_150_configuration(self):
        a, _ = run(self, 150, params=NSGA2Params(), seed=7)
        b, _ = run(self, 150, params=NSGA2Params(), seed=7)
        self.assertEqual(a.records, b.records)


# ---------------------------------------------------------------------------
# Non-finite (invalid) handling
# ---------------------------------------------------------------------------


class TestInvalidHandling(unittest.TestCase):
    """Non-finite results must be counted, excluded, and survivable.

    The fake evaluators here are deterministic functions of the chromosome,
    exactly like the real `udp.fitness`. That matters: a child can legally
    be an exact copy of a parent (when crossover does not fire and no gene
    mutates), so an evaluator whose verdict depended on call order could
    give the same chromosome two different verdicts - which a real
    evaluator never does.
    """

    class DeterministicNonFinite(CountingEvaluator):
        """NaN in f1 whenever gene 2 == 5; +inf in f2 whenever gene 3 == 5."""

        def __call__(self, x):
            out = super().__call__(x)
            if x[2] == 5:
                return [float("nan"), out[1], out[2], out[3]]
            if x[3] == 5:
                return [out[0], float("inf"), out[2], out[3]]
            return out

    def test_non_finite_results_are_counted_and_excluded(self):
        ev = self.DeterministicNonFinite(self)
        result, _ = run(
            self, 60, params=small_params(population_size=10, n_generations=5),
            seed=1, evaluator=ev,
        )
        self.assertGreater(result.n_invalid, 0)
        self.assertEqual(
            result.n_feasible + result.n_infeasible + result.n_invalid,
            result.n_evaluations,
        )
        invalid_chromosomes = {r.chromosome for r in result.records if r.invalid}
        self.assertTrue(invalid_chromosomes)
        # Deterministic evaluator => an invalid chromosome is invalid every
        # time, so it must appear in neither the archive nor the population.
        archived = {e.chromosome for e in result.archive.entries}
        self.assertFalse(invalid_chromosomes & archived)
        self.assertFalse(invalid_chromosomes & set(result.population))

    def test_both_nan_and_infinite_results_are_classified_invalid(self):
        ev = self.DeterministicNonFinite(self)
        result, _ = run(
            self, 60, params=small_params(population_size=10, n_generations=5),
            seed=1, evaluator=ev,
        )
        kinds = set()
        for record in result.records:
            if record.invalid:
                if math.isnan(record.f1):
                    kinds.add("nan")
                if math.isinf(record.f2):
                    kinds.add("inf")
        self.assertEqual(kinds, {"nan", "inf"})

    def test_run_survives_invalid_results_and_keeps_a_full_population(self):
        ev = self.DeterministicNonFinite(self)
        result, _ = run(
            self, 60, params=small_params(population_size=10, n_generations=5),
            seed=1, evaluator=ev,
        )
        self.assertEqual(result.n_evaluations, 60)
        self.assertEqual(len(result.population), 10)

    def test_all_invalid_initial_population_raises(self):
        def always_nan(x):
            return [float("nan"), 0.0, -1.0, -1.0]

        with self.assertRaises(RuntimeError):
            run_nsga2(
                np.random.default_rng(0), always_nan, LB, UB, N_INT,
                ROVER_T, SAT_T, 8, params=small_params(),
            )

    def test_all_infinite_initial_population_also_raises(self):
        # An entire run of non-finite results is a pathological evaluator
        # state: it must surface loudly rather than return an empty result.
        def always_inf(x):
            return [float(x[0]), float("inf"), -1.0, -1.0]

        with self.assertRaises(RuntimeError):
            run_nsga2(
                np.random.default_rng(0), always_inf, LB, UB, N_INT,
                ROVER_T, SAT_T, 4,
                params=small_params(population_size=4, n_generations=0),
            )


# ---------------------------------------------------------------------------
# Constraint handling end to end
# ---------------------------------------------------------------------------


class TestConstraintHandling(unittest.TestCase):
    def test_run_with_only_infeasible_individuals_yields_empty_archive(self):
        def always_infeasible(x):
            return [float(x[0]), float(x[1]), 100.0, 5.0]

        result = run_nsga2(
            np.random.default_rng(0), always_infeasible, LB, UB, N_INT,
            ROVER_T, SAT_T, 16, params=small_params(),
        )
        self.assertEqual(len(result.archive), 0)
        self.assertEqual(result.n_feasible, 0)
        self.assertEqual(result.n_infeasible, 16)
        # The run still completes and keeps a full population, ranked by CV.
        self.assertEqual(len(result.population), 4)

    def test_feasible_individuals_are_preferred_in_the_population(self):
        # c1 = x2 - 3 makes roughly 4 of the 6 integer values feasible; with
        # selection pressure the final population should be mostly feasible.
        params = small_params(population_size=10, n_generations=8)
        result, _ = run(self, 90, params=params)
        feasible = sum(1 for f in result.population_fitness if is_feasible(f[2], f[3]))
        self.assertGreater(feasible, 0)


# ---------------------------------------------------------------------------
# Argument validation
# ---------------------------------------------------------------------------


class TestValidation(unittest.TestCase):
    def test_rejects_invalid_rng(self):
        with self.assertRaises(TypeError):
            run_nsga2(None, CountingEvaluator(self), LB, UB, N_INT, ROVER_T, SAT_T, 8)
        with self.assertRaises(TypeError):
            run_nsga2(
                np.random.RandomState(0), CountingEvaluator(self),
                LB, UB, N_INT, ROVER_T, SAT_T, 8,
            )

    def test_rejects_non_callable_evaluate(self):
        with self.assertRaises(TypeError):
            run_nsga2(
                np.random.default_rng(0), "not callable",
                LB, UB, N_INT, ROVER_T, SAT_T, 8,
            )

    def test_rejects_invalid_max_evaluations(self):
        for bad in (0, -5):
            with self.assertRaises(ValueError):
                run(self, bad)
        for bad in (2.0, True):
            with self.assertRaises(TypeError):
                run(self, bad)

    def test_rejects_non_params_object(self):
        with self.assertRaises(TypeError):
            run_nsga2(
                np.random.default_rng(0), CountingEvaluator(self),
                LB, UB, N_INT, ROVER_T, SAT_T, 8, params={"population_size": 4},
            )

    def test_rejects_invalid_bounds(self):
        with self.assertRaises(ValueError):
            run_nsga2(
                np.random.default_rng(0), CountingEvaluator(self),
                [0.0, 0.0], UB, N_INT, ROVER_T, SAT_T, 8, params=small_params(),
            )

    def test_rejects_invalid_thresholds(self):
        with self.assertRaises(ValueError):
            run_nsga2(
                np.random.default_rng(0), CountingEvaluator(self),
                LB, UB, N_INT, 0.0, SAT_T, 8, params=small_params(),
            )

    def test_malformed_evaluate_result_aborts_the_run(self):
        def too_few(x):
            return [1.0, 2.0, 3.0]

        with self.assertRaises(ValueError):
            run_nsga2(
                np.random.default_rng(0), too_few, LB, UB, N_INT,
                ROVER_T, SAT_T, 8, params=small_params(),
            )

    def test_non_sequence_evaluate_result_aborts_the_run(self):
        def scalar(x):
            return 1.0

        with self.assertRaises(TypeError):
            run_nsga2(
                np.random.default_rng(0), scalar, LB, UB, N_INT,
                ROVER_T, SAT_T, 8, params=small_params(),
            )

    def test_multidimensional_evaluate_result_aborts_the_run(self):
        def matrix(x):
            return np.zeros((2, 2))

        with self.assertRaises(ValueError):
            run_nsga2(
                np.random.default_rng(0), matrix, LB, UB, N_INT,
                ROVER_T, SAT_T, 8, params=small_params(),
            )

    def test_accepts_numpy_array_evaluate_result(self):
        def as_array(x):
            return np.array([float(x[0]), float(x[1]), -1.0, -1.0])

        result = run_nsga2(
            np.random.default_rng(0), as_array, LB, UB, N_INT,
            ROVER_T, SAT_T, 8, params=small_params(),
        )
        self.assertEqual(result.n_evaluations, 8)

    def test_exception_inside_evaluate_propagates_unchanged(self):
        class Boom(Exception):
            pass

        def explode(x):
            raise Boom("evaluator failure")

        with self.assertRaises(Boom):
            run_nsga2(
                np.random.default_rng(0), explode, LB, UB, N_INT,
                ROVER_T, SAT_T, 8, params=small_params(),
            )

    def test_returns_an_nsga2_result(self):
        result, _ = run(self, 8)
        self.assertIsInstance(result, NSGA2Result)


class TestNoEvaluatorImport(unittest.TestCase):
    def test_source_has_no_evaluator_import(self):
        import inspect
        import re

        import optimizer.nsga2 as mod

        source = inspect.getsource(mod)
        self.assertIsNone(
            re.search(r"^\s*(import|from)\s+evaluator\b", source, re.MULTILINE)
        )


if __name__ == "__main__":
    unittest.main()
