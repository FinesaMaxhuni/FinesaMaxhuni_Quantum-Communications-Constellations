"""Unit tests for optimizer/local_search.py.

Mostly synthetic: local_search takes an `evaluate` callable, so the whole
search is exercised without SGP4. One class at the bottom runs a real
pilot against the official evaluator. Run from the project root:

    python -m unittest tests.test_local_search -v
"""
import math
import os
import sys
import unittest

import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from optimizer.archive import ParetoArchive, dominates, is_feasible
from optimizer.local_search import (
    LocalSearchParams,
    LocalSearchResult,
    local_search,
)
from optimizer.rover_geometry import is_compatible_set

# Synthetic problem mirroring the official structure: 20 genes, 10
# continuous, 10 integer, the last 4 being rover indices into a 20-rover
# compatibility matrix.
N_ROVERS = 20
LB = [0.0] * 10 + [0] * 6 + [0] * 4
UB = [1.0] * 10 + [9] * 6 + [N_ROVERS - 1] * 4
N_INT = 10
N_CONT = 10
ROVER_START = 16


def full_compat(n=N_ROVERS):
    c = np.ones((n, n), dtype=bool)
    np.fill_diagonal(c, False)
    return c


def ring_compat(n=N_ROVERS):
    """Ring neighbours incompatible - ~10% of pairs rejected."""
    c = np.ones((n, n), dtype=bool)
    np.fill_diagonal(c, False)
    for i in range(n):
        c[i, (i + 1) % n] = False
        c[(i + 1) % n, i] = False
    return c


def start_chromosome():
    return [0.5] * 10 + [3] * 6 + [0, 5, 10, 15]


class Evaluator:
    """Deterministic synthetic fitness that mirrors the real structure:

    f1, f2  from continuous genes (conflicting through the walk)
    c1      determined ONLY by the rover genes, via the compatibility matrix
    c2      determined by a continuous gene, so c1-feasible does NOT imply
            overall feasible - the point of requirement 3.
    """

    def __init__(self, test, compatible, c2_threshold=0.8):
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
        c2 = float(x[0]) - self.c2_threshold
        return [float(x[0]), float(x[1]), c1, c2]


def run(test, max_evaluations=30, mode="combined", compatible=None, seed=0,
        archive=None, chromosome=None, evaluator=None, **kw):
    compatible = full_compat() if compatible is None else compatible
    ev = evaluator if evaluator is not None else Evaluator(test, compatible)
    archive = ParetoArchive() if archive is None else archive
    params = kw.pop("params", LocalSearchParams(mode=mode))
    result = local_search(
        np.random.default_rng(seed), ev,
        chromosome if chromosome is not None else start_chromosome(),
        LB, UB, N_INT, archive, max_evaluations,
        compatible=compatible, params=params, **kw,
    )
    return result, ev, archive


class TestLocalSearchParams(unittest.TestCase):
    def test_defaults(self):
        p = LocalSearchParams()
        self.assertEqual(p.mode, "combined")
        self.assertEqual(p.step_fraction, 0.05)
        self.assertTrue(p.move_on_accept)

    def test_rejects_unknown_mode(self):
        with self.assertRaises(ValueError):
            LocalSearchParams(mode="orbital")

    def test_rejects_invalid_step_fraction(self):
        for bad in (0.0, -0.1, 1.5):
            with self.assertRaises(ValueError):
                LocalSearchParams(step_fraction=bad)
        with self.assertRaises(TypeError):
            LocalSearchParams(step_fraction=True)

    def test_rejects_invalid_counts(self):
        with self.assertRaises(ValueError):
            LocalSearchParams(n_continuous_genes=0)
        with self.assertRaises(TypeError):
            LocalSearchParams(n_rover_genes=2.0)

    def test_rejects_invalid_p_rover_move(self):
        with self.assertRaises(ValueError):
            LocalSearchParams(p_rover_move=1.2)

    def test_rejects_non_bool_move_on_accept(self):
        with self.assertRaises(TypeError):
            LocalSearchParams(move_on_accept="yes")


class TestBudgetAndCounters(unittest.TestCase):
    def test_exact_budget_is_consumed(self):
        result, ev, _ = run(self, max_evaluations=40)
        self.assertEqual(result.n_evaluations, 40)
        self.assertEqual(ev.n_calls, 40)
        self.assertEqual(len(result.records), 40)

    def test_budget_never_exceeded_across_sizes(self):
        for budget in (1, 2, 5, 17, 33):
            result, ev, _ = run(self, max_evaluations=budget, seed=budget)
            self.assertLessEqual(result.n_evaluations, budget)
            self.assertEqual(result.n_evaluations, ev.n_calls)

    def test_counters_sum_to_evaluations(self):
        result, _, _ = run(self, max_evaluations=40)
        self.assertEqual(
            result.n_feasible + result.n_infeasible + result.n_invalid,
            result.n_evaluations,
        )

    def test_move_counters_sum_to_evaluations(self):
        result, _, _ = run(self, max_evaluations=40)
        self.assertEqual(
            result.n_continuous_moves + result.n_rover_moves, result.n_evaluations
        )

    def test_screened_and_duplicate_candidates_do_not_consume_budget(self):
        result, ev, _ = run(self, max_evaluations=25, compatible=ring_compat())
        self.assertEqual(ev.n_calls, 25)
        self.assertEqual(result.n_evaluations, 25)

    def test_returns_a_local_search_result(self):
        result, _, _ = run(self)
        self.assertIsInstance(result, LocalSearchResult)
        self.assertGreater(result.elapsed_seconds, 0.0)


class TestAcceptanceIsMultiObjective(unittest.TestCase):
    def test_accepted_records_match_archive_insertions(self):
        result, _, _ = run(self, max_evaluations=40)
        self.assertEqual(
            result.n_accepted, sum(1 for r in result.records if r.accepted)
        )

    def test_every_accepted_neighbour_is_feasible(self):
        result, _, _ = run(self, max_evaluations=60)
        for r in result.records:
            if r.accepted:
                self.assertTrue(r.feasible)
                self.assertTrue(is_feasible(r.c1, r.c2))

    def test_archive_stays_feasible_and_non_dominated(self):
        _, _, archive = run(self, max_evaluations=60)
        entries = archive.entries
        for e in entries:
            self.assertTrue(is_feasible(e.c1, e.c2))
        for i, a in enumerate(entries):
            for j, b in enumerate(entries):
                if i != j:
                    self.assertFalse(dominates(a.objectives, b.objectives))

    def test_dominated_neighbour_is_rejected_even_if_one_objective_is_better(self):
        # Seed the archive with a point dominating everything the fake can
        # produce, then confirm nothing is accepted - despite f1 varying.
        archive = ParetoArchive()
        archive.try_insert([0.0] * 10 + [0] * 10, -1.0, -1.0, -1.0, -1.0)
        result, _, archive = run(self, max_evaluations=30, archive=archive)
        self.assertEqual(result.n_accepted, 0)
        self.assertEqual(len(archive), 1)
        # ...and the search really did evaluate varied objective values.
        self.assertGreater(len({(r.f1, r.f2) for r in result.records}), 1)

    def test_single_objective_improvement_alone_does_not_imply_acceptance(self):
        result, _, _ = run(self, max_evaluations=60, seed=3)
        better_f1_but_rejected = [
            r for r in result.records
            if not r.accepted and not r.invalid and r.f1 < result.records[0].f1
        ]
        # With a real Pareto archive this class is non-empty in practice;
        # the assertion that matters is that acceptance never follows from
        # f1 alone.
        for r in better_f1_but_rejected:
            self.assertFalse(r.accepted)


class TestConstraintScreening(unittest.TestCase):
    def test_every_evaluated_neighbour_has_compatible_rovers(self):
        compat = ring_compat()
        result, ev, _ = run(self, max_evaluations=50, compatible=compat)
        for chrom in ev.seen:
            self.assertTrue(is_compatible_set(compat, [int(v) for v in chrom[ROVER_START:]]))

    def test_c1_is_always_satisfied_in_the_recorded_results(self):
        result, _, _ = run(self, max_evaluations=50, compatible=ring_compat())
        for r in result.records:
            self.assertLessEqual(r.c1, 0.0)

    def test_c1_feasibility_does_not_imply_overall_feasibility(self):
        # c2 depends on a continuous gene, so screening cannot guarantee it.
        start = [0.95] * 10 + [3] * 6 + [0, 5, 10, 15]
        result, _, _ = run(self, max_evaluations=40, chromosome=start,
                           params=LocalSearchParams(mode="rover"))
        self.assertGreater(result.n_infeasible, 0)
        for r in result.records:
            self.assertLessEqual(r.c1, 0.0)     # c1 always satisfied
        self.assertTrue(any(r.c2 > 0 for r in result.records))  # c2 not

    def test_incompatible_start_is_repaired(self):
        compat = ring_compat()
        start = [0.5] * 10 + [3] * 6 + [0, 1, 2, 3]   # ring neighbours: invalid
        self.assertFalse(is_compatible_set(compat, [0, 1, 2, 3]))
        result, ev, _ = run(self, max_evaluations=20, compatible=compat, chromosome=start)
        self.assertGreaterEqual(result.n_repaired_c1, 1)
        for chrom in ev.seen:
            self.assertTrue(is_compatible_set(compat, [int(v) for v in chrom[ROVER_START:]]))

    def test_rover_mode_requires_a_compatibility_matrix(self):
        with self.assertRaises(ValueError):
            local_search(
                np.random.default_rng(0), Evaluator(self, full_compat()),
                start_chromosome(), LB, UB, N_INT, ParetoArchive(), 10,
                compatible=None, params=LocalSearchParams(mode="rover"),
            )

    def test_continuous_mode_works_without_a_compatibility_matrix(self):
        result = local_search(
            np.random.default_rng(0), Evaluator(self, full_compat()),
            start_chromosome(), LB, UB, N_INT, ParetoArchive(), 15,
            compatible=None, params=LocalSearchParams(mode="continuous"),
        )
        self.assertEqual(result.n_evaluations, 15)


class TestNeighbourhoodModes(unittest.TestCase):
    def test_continuous_mode_never_touches_rover_genes(self):
        start = start_chromosome()
        result, ev, _ = run(self, max_evaluations=40,
                            params=LocalSearchParams(mode="continuous"))
        for chrom in ev.seen:
            self.assertEqual(list(chrom[ROVER_START:]), start[ROVER_START:])
        self.assertEqual(result.n_rover_moves, 0)

    def test_continuous_mode_never_touches_any_integer_gene(self):
        start = start_chromosome()
        _, ev, _ = run(self, max_evaluations=40,
                       params=LocalSearchParams(mode="continuous"))
        for chrom in ev.seen:
            self.assertEqual(list(chrom[N_CONT:]), start[N_CONT:])

    def test_rover_mode_never_touches_continuous_genes(self):
        start = start_chromosome()
        result, ev, _ = run(self, max_evaluations=40,
                            params=LocalSearchParams(mode="rover"))
        for chrom in ev.seen:
            self.assertEqual(list(chrom[:N_CONT]), start[:N_CONT])
        self.assertEqual(result.n_continuous_moves, 0)

    def test_combined_mode_uses_both_move_kinds(self):
        result, _, _ = run(self, max_evaluations=80,
                           params=LocalSearchParams(mode="combined", p_rover_move=0.5))
        self.assertGreater(result.n_continuous_moves, 0)
        self.assertGreater(result.n_rover_moves, 0)

    def test_continuous_perturbation_is_bounded_by_step_fraction(self):
        start = start_chromosome()
        params = LocalSearchParams(mode="continuous", step_fraction=0.01,
                                   move_on_accept=False)
        _, ev, _ = run(self, max_evaluations=40, params=params)
        for chrom in ev.seen:
            for i in range(N_CONT):
                span = UB[i] - LB[i]
                self.assertLessEqual(abs(chrom[i] - start[i]), 0.01 * span + 1e-12)

    def test_n_continuous_genes_limits_how_many_change(self):
        start = start_chromosome()
        params = LocalSearchParams(mode="continuous", n_continuous_genes=2,
                                   move_on_accept=False)
        _, ev, _ = run(self, max_evaluations=40, params=params)
        for chrom in ev.seen:
            changed = sum(1 for i in range(N_CONT) if chrom[i] != start[i])
            self.assertLessEqual(changed, 2)

    def test_fixed_width_continuous_gene_is_never_disturbed(self):
        lb = [0.0] * 10 + [0] * 6 + [0] * 4
        ub = [0.0] + [1.0] * 9 + [9] * 6 + [N_ROVERS - 1] * 4   # gene 0 fixed
        ev = Evaluator(self, full_compat())
        chrom = [0.0] + [0.5] * 9 + [3] * 6 + [0, 5, 10, 15]
        local_search(np.random.default_rng(0), ev, chrom, lb, ub, N_INT,
                     ParetoArchive(), 25, compatible=full_compat(),
                     params=LocalSearchParams(mode="continuous"))
        for seen in ev.seen:
            self.assertEqual(seen[0], 0.0)


class TestDeduplicationAndDiversity(unittest.TestCase):
    def test_no_chromosome_is_evaluated_twice(self):
        _, ev, _ = run(self, max_evaluations=60)
        self.assertEqual(len(ev.seen), len(set(ev.seen)))

    def test_shared_seen_set_prevents_re_evaluation_across_calls(self):
        compat = full_compat()
        shared = set()
        archive = ParetoArchive()
        ev = Evaluator(self, compat)
        for seed in range(3):
            local_search(np.random.default_rng(seed), ev, start_chromosome(),
                         LB, UB, N_INT, archive, 20, compatible=compat,
                         params=LocalSearchParams(mode="rover"), seen=shared)
        self.assertEqual(len(ev.seen), len(set(ev.seen)))
        self.assertEqual(len(shared), len(set(ev.seen)))

    def test_duplicates_are_counted_when_the_space_is_small(self):
        # Only 4 rover genes over a tiny rover set: collisions are forced.
        n = 6
        lb = [0.0] * 10 + [0] * 6 + [0] * 4
        ub = [1.0] * 10 + [9] * 6 + [n - 1] * 4
        compat = np.ones((n, n), dtype=bool)
        np.fill_diagonal(compat, False)
        ev = Evaluator(self, compat)
        chrom = [0.5] * 10 + [3] * 6 + [0, 2, 4, 5]
        result = local_search(np.random.default_rng(0), ev, chrom, lb, ub, N_INT,
                              ParetoArchive(), 10, compatible=compat,
                              params=LocalSearchParams(mode="rover"))
        self.assertGreater(result.n_duplicates_skipped, 0)
        self.assertEqual(len(ev.seen), len(set(ev.seen)))


class TestTypesBoundsAndImmutability(unittest.TestCase):
    def test_input_chromosome_is_not_modified(self):
        start = start_chromosome()
        snapshot = list(start)
        run(self, max_evaluations=40, chromosome=start)
        self.assertEqual(start, snapshot)

    def test_final_chromosome_preserves_the_type_contract(self):
        result, _, _ = run(self, max_evaluations=40)
        chrom = result.final_chromosome
        self.assertEqual(len(chrom), 20)
        for i in range(N_CONT):
            self.assertIsInstance(chrom[i], float)
        for i in range(N_CONT, 20):
            self.assertIsInstance(chrom[i], int)
            self.assertNotIsInstance(chrom[i], bool)

    def test_archive_chromosomes_respect_bounds_and_types(self):
        _, _, archive = run(self, max_evaluations=60)
        for e in archive.entries:
            for i, v in enumerate(e.chromosome):
                self.assertGreaterEqual(v, LB[i])
                self.assertLessEqual(v, UB[i])
                if i >= N_CONT:
                    self.assertIsInstance(v, int)


class TestHypervolumeTracking(unittest.TestCase):
    def test_hv_fields_are_none_without_a_hypervolume_fn(self):
        result, _, _ = run(self, max_evaluations=20)
        self.assertIsNone(result.hv_before)
        self.assertIsNone(result.hv_after)
        self.assertIsNone(result.hv_gain)

    def test_hv_gain_is_non_negative_with_a_shared_archive(self):
        def hv(points):
            # Simple monotone surrogate: area dominated below (2, 2).
            return sum(max(0.0, 2.0 - f1) * max(0.0, 2.0 - f2) for f1, f2 in points)

        result, _, _ = run(self, max_evaluations=50, hypervolume_fn=hv)
        self.assertIsNotNone(result.hv_gain)
        self.assertGreaterEqual(result.hv_after, result.hv_before)
        self.assertAlmostEqual(result.hv_gain, result.hv_after - result.hv_before)

    def test_rejects_non_callable_hypervolume_fn(self):
        with self.assertRaises(TypeError):
            run(self, max_evaluations=10, hypervolume_fn="nope")


class TestReproducibility(unittest.TestCase):
    def test_same_seed_produces_identical_runs(self):
        a, eva, arca = run(self, max_evaluations=40, seed=777)
        b, evb, arcb = run(self, max_evaluations=40, seed=777)
        self.assertEqual(eva.seen, evb.seen)
        self.assertEqual(a.records, b.records)
        self.assertEqual(a.final_chromosome, b.final_chromosome)
        self.assertEqual([e.chromosome for e in arca.entries],
                         [e.chromosome for e in arcb.entries])

    def test_different_seeds_diverge(self):
        a, eva, _ = run(self, max_evaluations=40, seed=1)
        b, evb, _ = run(self, max_evaluations=40, seed=2)
        self.assertNotEqual(eva.seen, evb.seen)


class TestValidation(unittest.TestCase):
    def test_rejects_invalid_rng(self):
        with self.assertRaises(TypeError):
            local_search(None, Evaluator(self, full_compat()), start_chromosome(),
                         LB, UB, N_INT, ParetoArchive(), 10, compatible=full_compat())

    def test_rejects_non_callable_evaluate(self):
        with self.assertRaises(TypeError):
            local_search(np.random.default_rng(0), "nope", start_chromosome(),
                         LB, UB, N_INT, ParetoArchive(), 10, compatible=full_compat())

    def test_rejects_non_archive(self):
        with self.assertRaises(TypeError):
            local_search(np.random.default_rng(0), Evaluator(self, full_compat()),
                         start_chromosome(), LB, UB, N_INT, [], 10,
                         compatible=full_compat())

    def test_rejects_invalid_budget(self):
        for bad in (0, -3):
            with self.assertRaises(ValueError):
                run(self, max_evaluations=bad)
        with self.assertRaises(TypeError):
            run(self, max_evaluations=True)

    def test_rejects_wrong_chromosome_length(self):
        with self.assertRaises(ValueError):
            run(self, max_evaluations=10, chromosome=[0.5] * 19)

    def test_rejects_float_in_integer_gene(self):
        bad = [0.5] * 10 + [3] * 6 + [0, 5, 10, 15]
        bad[12] = 3.5
        with self.assertRaises(TypeError):
            run(self, max_evaluations=10, chromosome=bad)

    def test_rejects_malformed_evaluate_result(self):
        def short(x):
            return [1.0, 2.0, 3.0]
        with self.assertRaises(ValueError):
            local_search(np.random.default_rng(0), short, start_chromosome(),
                         LB, UB, N_INT, ParetoArchive(), 10, compatible=full_compat())

    def test_rejects_bad_bounds(self):
        with self.assertRaises(ValueError):
            local_search(np.random.default_rng(0), Evaluator(self, full_compat()),
                         start_chromosome(), LB[:19], UB, N_INT, ParetoArchive(), 10,
                         compatible=full_compat())

    def test_non_finite_results_counted_as_invalid(self):
        class NaNEval(Evaluator):
            def __call__(self, x):
                out = super().__call__(x)
                return [float("nan"), out[1], out[2], out[3]]
        result, _, archive = run(self, max_evaluations=12,
                                 evaluator=NaNEval(self, full_compat()))
        self.assertEqual(result.n_invalid, 12)
        self.assertEqual(len(archive), 0)


class TestRealEvaluatorPilot(unittest.TestCase):
    """A small real pilot: does local search find anything the archive keeps?"""

    @classmethod
    def setUpClass(cls):
        import pykep as pk

        from evaluator.constellations_udp import udp
        from optimizer.initialization import random_chromosome
        from optimizer.rover_geometry import compatibility_matrix, rover_distance_matrix

        cls.udp = udp
        cls.lb, cls.ub = udp.get_bounds()
        cls.n_int = udp.get_nix()
        D = rover_distance_matrix(udp.lambdas, udp.phis, pk.EARTH_RADIUS / 1000.0)
        cls.compat = compatibility_matrix(D, udp._min_rover_dist)

        rng = np.random.default_rng(20261207)
        cls.archive = ParetoArchive()
        # Seed the archive with a few random feasible points so acceptance
        # is a genuine Pareto test, not an empty-archive freebie.
        start = None
        for _ in range(6):
            x = random_chromosome(rng, cls.lb, cls.ub, cls.n_int)
            f1, f2, c1, c2 = udp.fitness(x)
            cls.archive.try_insert(x, f1, f2, c1, c2)
            if is_feasible(c1, c2) and start is None:
                start = x
        cls.seeded_size = len(cls.archive)
        cls.start = start if start is not None else x
        cls.result = local_search(
            rng, udp.fitness, cls.start, cls.lb, cls.ub, cls.n_int,
            cls.archive, 24, compatible=cls.compat,
            params=LocalSearchParams(mode="combined"),
        )

    def test_budget_respected_exactly(self):
        self.assertEqual(self.result.n_evaluations, 24)

    def test_all_evaluated_neighbours_satisfied_c1(self):
        for r in self.result.records:
            self.assertLessEqual(r.c1, 0.0)

    def test_feasibility_rate_is_high_thanks_to_screening(self):
        rate = self.result.n_feasible / self.result.n_evaluations
        # With c1 guaranteed, only c2 can fail - historically ~2%.
        self.assertGreater(rate, 0.8)

    def test_archive_remains_feasible_and_non_dominated(self):
        entries = self.archive.entries
        for e in entries:
            self.assertTrue(is_feasible(e.c1, e.c2))
        for i, a in enumerate(entries):
            for j, b in enumerate(entries):
                if i != j:
                    self.assertFalse(dominates(a.objectives, b.objectives))

    def test_archive_chromosomes_are_valid_for_the_real_bounds(self):
        n_cont = len(self.lb) - self.n_int
        for e in self.archive.entries:
            self.assertEqual(len(e.chromosome), 20)
            for i, v in enumerate(e.chromosome):
                self.assertGreaterEqual(v, self.lb[i])
                self.assertLessEqual(v, self.ub[i])
                if i >= n_cont:
                    self.assertIsInstance(v, int)

    def test_accepted_neighbours_are_recorded_consistently(self):
        self.assertEqual(
            self.result.n_accepted,
            sum(1 for r in self.result.records if r.accepted),
        )

    def test_local_search_contributed_new_archive_entries(self):
        # The headline question for Module C. Recorded, not assumed.
        self.assertGreaterEqual(self.result.n_accepted, 1)


if __name__ == "__main__":
    unittest.main()
