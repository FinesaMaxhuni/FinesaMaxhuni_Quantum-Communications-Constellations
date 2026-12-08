"""Unit tests for optimizer/stratified_init.py.

Mostly synthetic. One class validates f2_of against the official
evaluator - the correctness claim the whole stratification rests on.

    python -m unittest tests.test_stratified_init -v
"""
import math
import os
import sys
import unittest

import numpy as np

_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from optimizer.rover_geometry import is_compatible_set
from optimizer.stratified_init import (
    band_coverage,
    band_density,
    default_bands,
    f2_of,
    pick_gap_band,
    sample_in_band,
    stratified_population,
)

LB = [1.06, 0.0, 0.0, 0.0, 1.0, 2.0, 0.0, 0.0, 0.0, 1.0] + [4, 2, 0, 4, 2, 0] + [0] * 4
UB = [1.8, 0.02, math.pi, 2 * math.pi, 1000.0, 3.5, 0.1, math.pi, 2 * math.pi, 1000.0] \
     + [10, 10, 9, 10, 10, 9] + [99] * 4
N_INT = 10


def full_compat(n=100):
    c = np.ones((n, n), dtype=bool)
    np.fill_diagonal(c, False)
    return c


class TestF2Formula(unittest.TestCase):
    def test_matches_the_official_definition(self):
        x = [1.5, 0.01, 1.0, 1.0, 500.0, 2.5, 0.05, 1.0, 1.0, 400.0,
             5, 4, 0, 6, 3, 0, 1, 2, 3, 4]
        expected = (500.0 * 5 * 4 + 400.0 * 6 * 3) / 100000.0
        self.assertAlmostEqual(f2_of(x), expected, places=15)

    def test_zero_eta_gives_minimal_f2(self):
        x = [0.0] * 4 + [1.0] + [0.0] * 4 + [1.0] + [4, 2, 0, 4, 2, 0] + [0] * 4
        self.assertAlmostEqual(f2_of(x), (1 * 8 + 1 * 8) / 100000.0, places=15)

    def test_maximum_possible_f2(self):
        x = [0.0] * 4 + [1000.0] + [0.0] * 4 + [1000.0] + [10, 10, 9, 10, 10, 9] + [0] * 4
        self.assertAlmostEqual(f2_of(x), 2.0, places=12)

    def test_depends_only_on_the_six_relevant_genes(self):
        base = [1.5, 0.01, 1.0, 1.0, 500.0, 2.5, 0.05, 1.0, 1.0, 400.0,
                5, 4, 0, 6, 3, 0, 1, 2, 3, 4]
        before = f2_of(base)
        for i in (0, 1, 2, 3, 5, 6, 7, 8, 12, 15, 16, 17, 18, 19):
            mutated = list(base)
            mutated[i] = mutated[i] + (1 if isinstance(mutated[i], int) else 0.5)
            self.assertAlmostEqual(f2_of(mutated), before, places=15)


class TestBands(unittest.TestCase):
    def test_default_bands_cover_zero_to_just_below_reference(self):
        b = default_bands()
        self.assertEqual(b[0][0], 0.0)
        self.assertLess(b[-1][1], 1.4)
        for lo, hi in b:
            self.assertLess(lo, hi)
        for i in range(len(b) - 1):
            self.assertAlmostEqual(b[i][1], b[i + 1][0])

    def test_rejects_malformed_bands(self):
        rng = np.random.default_rng(0)
        for bad in ([], [(0.5, 0.2)], [(-0.1, 0.5)], [(0.1,)], "x"):
            with self.assertRaises((ValueError, TypeError)):
                stratified_population(rng, LB, UB, N_INT, 4, bands=bad)


class TestSampleInBand(unittest.TestCase):
    def test_returns_chromosome_inside_the_band(self):
        rng = np.random.default_rng(0)
        for band in [(0.0, 0.1), (0.3, 0.5), (0.9, 1.1), (1.1, 1.39)]:
            x = sample_in_band(rng, LB, UB, N_INT, band)
            self.assertIsNotNone(x, msg=f"band {band} unreachable")
            self.assertGreaterEqual(f2_of(x), band[0])
            self.assertLess(f2_of(x), band[1])

    def test_preserves_types_and_bounds(self):
        rng = np.random.default_rng(1)
        x = sample_in_band(rng, LB, UB, N_INT, (0.9, 1.1))
        for i, v in enumerate(x):
            if i < 10:
                self.assertIsInstance(v, float)
            else:
                self.assertIsInstance(v, int)
                self.assertNotIsInstance(v, bool)
            self.assertGreaterEqual(v, LB[i])
            self.assertLessEqual(v, UB[i])

    def test_repairs_rovers_when_a_matrix_is_given(self):
        rng = np.random.default_rng(2)
        c = full_compat()
        for _ in range(25):
            x = sample_in_band(rng, LB, UB, N_INT, (0.2, 0.6), compatible=c)
            self.assertIsNotNone(x)
            self.assertTrue(is_compatible_set(c, [int(v) for v in x[-4:]]))

    def test_returns_none_for_an_unreachable_band(self):
        rng = np.random.default_rng(3)
        # f2 can never exceed 2.0, so this band is empty by construction.
        self.assertIsNone(sample_in_band(rng, LB, UB, N_INT, (5.0, 6.0), max_attempts=200))

    def test_reproducible_with_same_seed(self):
        a = sample_in_band(np.random.default_rng(7), LB, UB, N_INT, (0.5, 0.7))
        b = sample_in_band(np.random.default_rng(7), LB, UB, N_INT, (0.5, 0.7))
        self.assertEqual(a, b)

    def test_rejects_bad_rng(self):
        with self.assertRaises(TypeError):
            sample_in_band(None, LB, UB, N_INT, (0.1, 0.2))


class TestStratifiedPopulation(unittest.TestCase):
    def test_exact_population_size_for_many_sizes(self):
        rng = np.random.default_rng(0)
        for size in (1, 5, 7, 14, 30, 51):
            pop = stratified_population(rng, LB, UB, N_INT, size)
            self.assertEqual(len(pop), size)

    def test_spreads_across_bands(self):
        rng = np.random.default_rng(1)
        bands = default_bands()
        pop = stratified_population(rng, LB, UB, N_INT, 70, bands=bands)
        cov = band_coverage([(0.0, f2_of(x)) for x in pop], bands)
        self.assertEqual(sum(cov), 70)
        for c in cov:
            self.assertGreater(c, 0, msg=f"a band got no samples: {cov}")

    def test_reaches_the_hv_critical_high_f2_region(self):
        rng = np.random.default_rng(2)
        bands = default_bands()
        pop = stratified_population(rng, LB, UB, N_INT, 70, bands=bands)
        high = sum(1 for x in pop if f2_of(x) >= 0.9)
        # Uniform sampling historically put ~3.7% here; stratification must
        # do far better or the whole mechanism is pointless.
        self.assertGreater(high / 70, 0.20)

    def test_never_proposes_a_non_scoring_f2(self):
        rng = np.random.default_rng(3)
        pop = stratified_population(rng, LB, UB, N_INT, 60)
        for x in pop:
            self.assertLess(f2_of(x), 1.4)

    def test_weights_shift_the_allocation(self):
        rng = np.random.default_rng(4)
        bands = [(0.0, 0.5), (0.5, 1.39)]
        pop = stratified_population(rng, LB, UB, N_INT, 40, bands=bands,
                                    weights=[0.25, 0.75])
        cov = band_coverage([(0.0, f2_of(x)) for x in pop], bands)
        self.assertEqual(sum(cov), 40)
        self.assertGreater(cov[1], cov[0])

    def test_types_bounds_and_rover_feasibility(self):
        rng = np.random.default_rng(5)
        c = full_compat()
        pop = stratified_population(rng, LB, UB, N_INT, 40, compatible=c)
        for x in pop:
            self.assertEqual(len(x), 20)
            for i, v in enumerate(x):
                if i < 10:
                    self.assertIsInstance(v, float)
                else:
                    self.assertIsInstance(v, int)
                self.assertGreaterEqual(v, LB[i])
                self.assertLessEqual(v, UB[i])
            self.assertTrue(is_compatible_set(c, [int(v) for v in x[-4:]]))

    def test_reproducible_with_same_seed(self):
        a = stratified_population(np.random.default_rng(9), LB, UB, N_INT, 20)
        b = stratified_population(np.random.default_rng(9), LB, UB, N_INT, 20)
        self.assertEqual(a, b)

    def test_different_seeds_diverge(self):
        a = stratified_population(np.random.default_rng(1), LB, UB, N_INT, 20)
        b = stratified_population(np.random.default_rng(2), LB, UB, N_INT, 20)
        self.assertNotEqual(a, b)

    def test_rejects_invalid_size_and_weights(self):
        rng = np.random.default_rng(0)
        for bad in (0, -3):
            with self.assertRaises(ValueError):
                stratified_population(rng, LB, UB, N_INT, bad)
        with self.assertRaises(TypeError):
            stratified_population(rng, LB, UB, N_INT, True)
        with self.assertRaises(ValueError):
            stratified_population(rng, LB, UB, N_INT, 10, weights=[1.0])


class TestGapTargeting(unittest.TestCase):
    def test_band_coverage_counts_correctly(self):
        bands = [(0.0, 0.5), (0.5, 1.0)]
        pts = [(0.8, 0.1), (0.8, 0.2), (0.8, 0.7)]
        self.assertEqual(band_coverage(pts, bands), [2, 1])

    def test_points_outside_every_band_are_not_counted(self):
        bands = [(0.0, 0.5)]
        self.assertEqual(band_coverage([(0.8, 0.9)], bands), [0])

    def test_pick_gap_band_selects_an_empty_band(self):
        rng = np.random.default_rng(0)
        bands = [(0.0, 0.5), (0.5, 1.0), (1.0, 1.39)]
        pts = [(0.8, 0.1)] * 5 + [(0.8, 0.7)] * 3     # third band empty
        for _ in range(20):
            self.assertEqual(pick_gap_band(rng, pts, bands), (1.0, 1.39))

    def test_density_is_width_neutral(self):
        # A narrow band with 2 points is DENSER than a wide band with 3.
        bands = [(0.0, 0.1), (0.1, 1.0)]
        pts = [(0.8, 0.05)] * 2 + [(0.8, 0.5)] * 3
        d = band_density(pts, bands)
        self.assertAlmostEqual(d[0], 20.0)
        self.assertAlmostEqual(d[1], 3 / 0.9)
        self.assertGreater(d[0], d[1])

    def test_pick_gap_band_uses_density_not_raw_count(self):
        # Raw counts would pick the narrow band (2 < 3); density must pick
        # the wide one, which genuinely holds more unclaimed f2 slab.
        rng = np.random.default_rng(0)
        bands = [(0.0, 0.1), (0.1, 1.0)]
        pts = [(0.8, 0.05)] * 2 + [(0.8, 0.5)] * 3
        for _ in range(15):
            self.assertEqual(pick_gap_band(rng, pts, bands), (0.1, 1.0))

    def test_pick_gap_band_breaks_ties_randomly(self):
        rng = np.random.default_rng(1)
        bands = [(0.0, 0.5), (0.5, 1.0)]
        picks = {pick_gap_band(rng, [], bands) for _ in range(40)}
        self.assertEqual(len(picks), 2)

    def test_pick_gap_band_rejects_bad_rng(self):
        with self.assertRaises(TypeError):
            pick_gap_band(None, [], [(0.0, 1.0)])


class TestAgainstOfficialEvaluator(unittest.TestCase):
    """f2_of must reproduce the evaluator exactly, or stratification is
    targeting the wrong quantity."""

    @classmethod
    def setUpClass(cls):
        from evaluator.constellations_udp import udp
        from optimizer.initialization import random_chromosome

        cls.udp = udp
        cls.lb, cls.ub = udp.get_bounds()
        cls.n_int = udp.get_nix()
        rng = np.random.default_rng(4242)
        cls.samples = []
        for _ in range(10):
            x = random_chromosome(rng, cls.lb, cls.ub, cls.n_int)
            cls.samples.append((x, udp.fitness(x)))

    def test_f2_is_bit_exact_against_the_evaluator(self):
        for x, (f1, f2, c1, c2) in self.samples:
            self.assertEqual(f2_of(x), f2)

    def test_official_bounds_are_what_the_module_assumes(self):
        self.assertEqual(len(self.lb), 20)
        self.assertEqual(self.n_int, 10)
        self.assertEqual((self.lb[4], self.ub[4]), (1.0, 1000.0))
        self.assertEqual((self.lb[10], self.ub[10]), (4, 10))
        self.assertEqual((self.lb[11], self.ub[11]), (2, 10))

    def test_sampled_band_matches_the_evaluator_after_a_real_call(self):
        rng = np.random.default_rng(5)
        band = (0.9, 1.1)
        x = sample_in_band(rng, self.lb, self.ub, self.n_int, band)
        self.assertIsNotNone(x)
        f1, f2, c1, c2 = self.udp.fitness(x)
        self.assertGreaterEqual(f2, band[0])
        self.assertLess(f2, band[1])


if __name__ == "__main__":
    unittest.main()
