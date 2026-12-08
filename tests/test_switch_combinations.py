"""Phase 1 gate: every combination of the two new hybrid switches.

The two switches added for the Top-3 strategy are ``stratified_init`` and
``gap_targeting``. This file runs all four combinations

    1. both disabled              (must be bit-identical to the old hybrid)
    2. stratified initialization only
    3. gap targeting only
    4. both enabled

and applies the same battery of invariants to each: evaluator-call
accounting, bounds and genuine gene types, rover compatibility, feasibility
accounting, the f2 identity, archive correctness, counter honesty and
reproducibility.

The problem geometry is the real one - official bounds, the official
integer tail, the real rover compatibility matrix - so the switches are
exercised over the f2 range they were designed for. Only the objective
evaluation is synthetic, which keeps the file fast and deterministic.

Run from the project root:

    python -m unittest tests.test_switch_combinations -v
"""
import itertools
import os
import sys
import unittest

import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from optimizer.archive import dominates, is_feasible
from optimizer.hybrid_nsga2 import HybridParams, run_hybrid_nsga2
from optimizer.rover_geometry import is_compatible_set
from optimizer.stratified_init import f2_of

ROVER_T = 3000.0
SAT_T = 50.0


def problem():
    """Official bounds, integer tail and rover compatibility matrix.

    Cached on the function so the expensive evaluator import happens once
    per process even though every test needs the geometry.
    """
    if getattr(problem, "_cache", None) is None:
        import pykep as pk

        from evaluator.constellations_udp import udp
        from optimizer.rover_geometry import compatibility_matrix, rover_distance_matrix

        lb, ub = udp.get_bounds()
        distances = rover_distance_matrix(udp.lambdas, udp.phis, pk.EARTH_RADIUS / 1000.0)
        problem._cache = (
            list(lb), list(ub), int(udp.get_nix()),
            compatibility_matrix(distances, float(udp._min_rover_dist)),
        )
    return problem._cache


class SyntheticEvaluator:
    """Real f2 and a real c1 verdict; a cheap deterministic f1.

    f2 comes from ``f2_of``, which is bit-exact against the official
    evaluator (verified over all 9,100 recorded evaluations), so the f2
    identity test below is meaningful. c1 reproduces the measured fact that
    an incompatible rover set is always infeasible. No evaluator call is
    made, so the suite stays fast.
    """

    def __init__(self, compatible, rover_start):
        self.compatible = compatible
        self.rover_start = rover_start
        self.calls = 0
        self.seen = []

    def __call__(self, x):
        self.calls += 1
        self.seen.append(tuple(x))
        rovers = [int(v) for v in x[self.rover_start:self.rover_start + 4]]
        ok = is_compatible_set(self.compatible, rovers)
        c1 = -500.0 if ok else 250.0
        # f1 falls as the two efficiency genes rise, so the synthetic
        # landscape has a genuine trade-off against f2 instead of a
        # single trivially-best corner.
        c2 = -10.0 if (int(x[10]) * int(x[11])) % 7 != 3 else 5.0
        f1 = 1.15 - 0.30 * (float(x[4]) + float(x[9])) / 2000.0
        return [f1, f2_of(x), c1, c2]


COMBOS = [
    ("both_off", False, False),
    ("stratified_only", True, False),
    ("gap_only", False, True),
    ("both_on", True, True),
]


def params_for(stratified, gap, **over):
    cfg = dict(population_size=12, n_generations=4, rover_aware=True,
               local_search=False, stratified_init=stratified,
               gap_targeting=gap, gap_injection_rate=0.5)
    cfg.update(over)
    return HybridParams(**cfg)


def run_combo(stratified, gap, seed=7, budget=60, **over):
    lb, ub, n_int, compatible = problem()
    rng = np.random.default_rng(seed)
    ev = SyntheticEvaluator(compatible, len(lb) - 4)
    result = run_hybrid_nsga2(
        rng, ev, lb, ub, n_int, ROVER_T, SAT_T, budget,
        params=params_for(stratified, gap, **over), compatible=compatible,
    )
    return result, ev


class TestAllFourCombinations(unittest.TestCase):
    """The same invariants, asserted for every switch combination."""

    def test_evaluator_call_accounting_is_exact(self):
        for name, s, g in COMBOS:
            with self.subTest(combo=name):
                result, ev = run_combo(s, g, budget=60)
                self.assertEqual(ev.calls, result.n_evaluations,
                                 "the counter must match the real call count")
                self.assertLessEqual(result.n_evaluations, 60)
                self.assertEqual(result.n_ga_evaluations + result.n_ls_evaluations,
                                 result.n_evaluations)
                self.assertEqual(len(result.records), result.n_evaluations,
                                 "one history record per evaluator call")

    def test_budget_is_never_exceeded_at_any_size(self):
        for name, s, g in COMBOS:
            for budget in (1, 5, 12, 13, 37, 60):
                with self.subTest(combo=name, budget=budget):
                    result, ev = run_combo(s, g, budget=budget)
                    self.assertLessEqual(ev.calls, budget)
                    self.assertEqual(ev.calls, result.n_evaluations)

    def test_every_chromosome_is_in_bounds_with_genuine_int_genes(self):
        lb, ub, n_int, _ = problem()
        n_cont = len(lb) - n_int
        for name, s, g in COMBOS:
            with self.subTest(combo=name):
                _, ev = run_combo(s, g)
                self.assertGreater(len(ev.seen), 0)
                for x in ev.seen:
                    self.assertEqual(len(x), len(lb))
                    for i, v in enumerate(x):
                        self.assertGreaterEqual(v, lb[i])
                        self.assertLessEqual(v, ub[i])
                    for i in range(n_cont, len(lb)):
                        self.assertIsInstance(x[i], (int, np.integer),
                                              f"gene {i} must stay a genuine integer")
                        self.assertNotIsInstance(x[i], bool)

    def test_every_chromosome_has_a_compatible_rover_set(self):
        """rover_aware must survive both new injection paths."""
        lb, _, _, compatible = problem()
        rover_start = len(lb) - 4
        for name, s, g in COMBOS:
            with self.subTest(combo=name):
                _, ev = run_combo(s, g)
                for x in ev.seen:
                    rovers = [int(v) for v in x[rover_start:rover_start + 4]]
                    self.assertEqual(len(set(rovers)), 4,
                                     "repeated rover indices are always infeasible")
                    self.assertTrue(is_compatible_set(compatible, rovers),
                                    f"{name} produced an incompatible set {rovers}")

    def test_feasibility_accounting_partitions_every_call(self):
        for name, s, g in COMBOS:
            with self.subTest(combo=name):
                result, _ = run_combo(s, g)
                self.assertEqual(
                    result.n_feasible + result.n_infeasible + result.n_invalid,
                    result.n_evaluations)
                self.assertGreater(result.n_feasible, 0,
                                   "a rover-aware run must find feasible points")

    def test_recorded_f2_matches_the_gene_identity(self):
        """No switch may corrupt genes between sampling and evaluation."""
        for name, s, g in COMBOS:
            with self.subTest(combo=name):
                result, _ = run_combo(s, g)
                for rec in result.records:
                    self.assertEqual(rec.f2, f2_of(rec.chromosome),
                                     f"{name}: f2 is not the gene-derived value")

    def test_archive_is_a_mutually_non_dominated_feasible_set(self):
        for name, s, g in COMBOS:
            with self.subTest(combo=name):
                result, _ = run_combo(s, g)
                entries = list(result.archive.entries)
                for e in entries:
                    self.assertTrue(is_feasible(e.c1, e.c2),
                                    "the archive must hold feasible points only")
                for a, b in itertools.permutations(entries, 2):
                    self.assertFalse(dominates((a.f1, a.f2), (b.f1, b.f2)),
                                     f"{name}: archive member dominates another")

    def test_runs_are_reproducible_from_the_seed(self):
        for name, s, g in COMBOS:
            with self.subTest(combo=name):
                a, _ = run_combo(s, g, seed=19)
                b, _ = run_combo(s, g, seed=19)
                self.assertEqual([r.chromosome for r in a.records],
                                 [r.chromosome for r in b.records])
                self.assertEqual(a.archive.objective_points(),
                                 b.archive.objective_points())
                self.assertEqual(a.n_gap_injected, b.n_gap_injected)
                self.assertEqual(a.n_feasible, b.n_feasible)

    def test_different_seeds_give_different_runs(self):
        for name, s, g in COMBOS:
            with self.subTest(combo=name):
                a, _ = run_combo(s, g, seed=19)
                b, _ = run_combo(s, g, seed=20)
                self.assertNotEqual([r.chromosome for r in a.records],
                                    [r.chromosome for r in b.records])


class TestSwitchesActuallyDoSomething(unittest.TestCase):
    """A switch that changes nothing measurable is a silent no-op."""

    def test_gap_counter_is_positive_only_when_gap_targeting_is_on(self):
        for name, s, g in COMBOS:
            with self.subTest(combo=name):
                result, _ = run_combo(s, g, budget=60)
                if g:
                    self.assertGreater(result.n_gap_injected, 0,
                                       "gap targeting must inject offspring")
                else:
                    self.assertEqual(result.n_gap_injected, 0)

    def test_stratified_init_spreads_the_initial_population_over_f2(self):
        """The whole point of the switch: high-f2 coverage from the start."""
        pop = 12
        plain, _ = run_combo(False, False, seed=3, budget=pop)
        strat, _ = run_combo(True, False, seed=3, budget=pop)
        plain_hi = sum(1 for r in plain.records if r.f2 >= 0.9)
        strat_hi = sum(1 for r in strat.records if r.f2 >= 0.9)
        self.assertGreater(strat_hi, plain_hi,
                           f"stratified gave {strat_hi} high-f2 of {pop}, "
                           f"uniform gave {plain_hi}")

    def test_stratified_init_changes_the_initial_population(self):
        pop = 12
        plain, _ = run_combo(False, False, seed=3, budget=pop)
        strat, _ = run_combo(True, False, seed=3, budget=pop)
        self.assertNotEqual([r.chromosome for r in plain.records],
                            [r.chromosome for r in strat.records])

    def test_gap_targeting_leaves_the_initial_population_untouched(self):
        """Gap injection acts on offspring only, never on generation 0."""
        pop = 12
        plain, _ = run_combo(False, False, seed=3, budget=pop)
        gap, _ = run_combo(False, True, seed=3, budget=pop)
        self.assertEqual([r.chromosome for r in plain.records],
                         [r.chromosome for r in gap.records])

    def test_injection_rate_zero_is_the_same_as_the_switch_being_off(self):
        off, _ = run_combo(False, False, seed=11, budget=60)
        zero, _ = run_combo(False, True, seed=11, budget=60, gap_injection_rate=0.0)
        self.assertEqual(zero.n_gap_injected, 0)
        self.assertEqual([r.chromosome for r in off.records],
                         [r.chromosome for r in zero.records])


class TestDefaultsAndGuards(unittest.TestCase):
    def test_both_switches_default_to_off(self):
        p = HybridParams()
        self.assertFalse(p.stratified_init)
        self.assertFalse(p.gap_targeting)

    def test_switches_reject_non_bool(self):
        for field in ("stratified_init", "gap_targeting"):
            with self.subTest(field=field):
                with self.assertRaises(TypeError):
                    HybridParams(**{field: 1})

    def test_injection_rate_is_validated(self):
        with self.assertRaises(TypeError):
            HybridParams(gap_injection_rate="half")
        with self.assertRaises(ValueError):
            HybridParams(gap_injection_rate=1.5)
        with self.assertRaises(ValueError):
            HybridParams(gap_injection_rate=-0.1)

    def test_either_new_switch_requires_a_compatibility_matrix(self):
        """Without the matrix the switches would silently do nothing."""
        lb, ub, n_int, compatible = problem()
        for s, g in ((True, False), (False, True), (True, True)):
            with self.subTest(stratified=s, gap=g):
                with self.assertRaises(ValueError):
                    run_hybrid_nsga2(
                        np.random.default_rng(0),
                        SyntheticEvaluator(compatible, len(lb) - 4),
                        lb, ub, n_int, ROVER_T, SAT_T, 20,
                        params=params_for(s, g, rover_aware=False),
                        compatible=None,
                    )


if __name__ == "__main__":
    unittest.main(verbosity=2)
