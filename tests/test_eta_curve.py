"""Tests for cached-geometry eta evaluation and phase refinement.

The whole method rests on one claim: for a fixed geometry, changing eta
changes only the additive `-log(eta)` term, so a cached geometry can serve
any eta exactly. These tests check that claim against the official
evaluator, and check the invariants it implies.

    python -m unittest tests.test_eta_curve -v
"""
import math
import os
import sys
import unittest

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)


class Base(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import pykep as pk

        from evaluator.constellations_udp import udp
        from optimizer.rover_geometry import (compatibility_matrix,
                                              rover_distance_matrix)
        cls.udp = udp
        d = rover_distance_matrix(udp.lambdas, udp.phis, pk.EARTH_RADIUS / 1000.0)
        cls.compat = compatibility_matrix(d, float(udp._min_rover_dist))
        cls.lb, cls.ub = udp.get_bounds()

    def a_chromosome(self, rng):
        from optimizer.rover_operators import random_compatible_set
        x = [float(rng.uniform(self.lb[i], self.ub[i])) for i in range(10)]
        x += [int(rng.integers(int(self.lb[i]), int(self.ub[i]) + 1))
              for i in range(10, 16)]
        x += [int(v) for v in random_compatible_set(rng, self.compat, 4, 100)]
        return x


class TestCachedEtaIsExact(Base):
    def test_matches_official_evaluator_across_four_decades_of_eta(self):
        from optimizer.eta_curve import GeometryCache
        rng = np.random.default_rng(3)
        worst_f1 = worst_c2 = 0.0
        checked = 0
        for _ in range(3):
            x = self.a_chromosome(rng)
            cache = GeometryCache(self.udp, x)
            if not cache.ok:
                continue
            for a, b in ((1000.0, 1000.0), (500.0, 250.0), (50.0, 10.0),
                         (3.0, 1.0), (1.0, 1000.0)):
                got = cache.evaluate_eta(a, b, self.compat)
                if got is None:
                    continue
                y, f1, f2, c2 = got
                o = self.udp.fitness(y)
                worst_f1 = max(worst_f1, abs(float(o[0]) - f1))
                worst_c2 = max(worst_c2, abs(float(o[3]) - c2))
                self.assertAlmostEqual(float(o[1]), f2, places=12)
                checked += 1
        self.assertGreater(checked, 8, "too few eta points exercised")
        self.assertLess(worst_f1, 1e-9, f"f1 deviation {worst_f1:.3e}")
        self.assertLess(worst_c2, 1e-6, f"c2 deviation {worst_c2:.3e}")

    def test_c2_does_not_depend_on_eta(self):
        """c2 comes from link distances, which eta cannot touch."""
        from optimizer.eta_curve import GeometryCache
        rng = np.random.default_rng(4)
        x = self.a_chromosome(rng)
        cache = GeometryCache(self.udp, x)
        self.assertTrue(cache.ok)
        seen = set()
        for a, b in ((1000.0, 1000.0), (10.0, 10.0), (1.0, 1.0)):
            got = cache.evaluate_eta(a, b, self.compat)
            if got is not None:
                seen.add(round(cache.c2_of(got[0][-4:]), 12))
        self.assertLessEqual(len(seen), 1,
                             "c2 changed with eta, which it cannot do")

    def test_rover_optimum_is_recomputed_per_eta(self):
        """Edge weights move with eta, so the optimal rover set may move."""
        from optimizer.eta_curve import GeometryCache
        rng = np.random.default_rng(11)
        differs = False
        for _ in range(6):
            x = self.a_chromosome(rng)
            cache = GeometryCache(self.udp, x)
            if not cache.ok:
                continue
            hi = cache.evaluate_eta(1000.0, 1000.0, self.compat)
            lo = cache.evaluate_eta(1.0, 1.0, self.compat)
            if hi and lo and tuple(hi[0][-4:]) != tuple(lo[0][-4:]):
                differs = True
                break
        self.assertTrue(differs,
                        "the rover optimum never moved; recomputation would be pointless")

    def test_f2_is_linear_in_eta(self):
        from optimizer.eta_curve import GeometryCache
        rng = np.random.default_rng(5)
        x = self.a_chromosome(rng)
        cache = GeometryCache(self.udp, x)
        self.assertTrue(cache.ok)
        a = cache.evaluate_eta(100.0, 100.0, self.compat)
        b = cache.evaluate_eta(200.0, 200.0, self.compat)
        self.assertIsNotNone(a)
        self.assertIsNotNone(b)
        self.assertAlmostEqual(b[2], 2.0 * a[2], places=10)


class TestEtaSearchOperators(Base):
    def test_eta_pairs_stay_in_bounds_and_vary(self):
        from optimizer.eta_search import EtaSearchParams, eta_pairs_around
        rng = np.random.default_rng(7)
        p = EtaSearchParams(n_eta=8)
        x = self.a_chromosome(rng)
        pairs = eta_pairs_around(rng, x, p)
        self.assertEqual(len(pairs), 8)
        for a, b in pairs:
            self.assertGreaterEqual(a, p.eta_lo - 1e-9)
            self.assertLessEqual(a, p.eta_hi + 1e-9)
            self.assertGreaterEqual(b, p.eta_lo - 1e-9)
            self.assertLessEqual(b, p.eta_hi + 1e-9)
        # the first pair is the parent's own, up to the exp(log(.)) round trip
        self.assertAlmostEqual(pairs[0][0], max(float(x[4]), p.eta_lo), places=9)
        self.assertAlmostEqual(pairs[0][1], max(float(x[9]), p.eta_lo), places=9)
        self.assertGreater(len({round(a, 9) for a, _ in pairs}), 1)

    def test_block_crossover_keeps_each_walker_with_its_eta(self):
        from optimizer.eta_search import crossover_blocks, BLOCK1, BLOCK2
        rng = np.random.default_rng(8)
        a = self.a_chromosome(rng)
        b = self.a_chromosome(rng)
        for _ in range(25):
            c = crossover_blocks(rng, a, b, self.lb, self.ub)
            for block, eta_i in ((BLOCK1, 4), (BLOCK2, 9)):
                from_a = all(c[i] == a[i] for i in block) and c[eta_i] == a[eta_i]
                from_b = all(c[i] == b[i] for i in block) and c[eta_i] == b[eta_i]
                self.assertTrue(from_a or from_b,
                                "a walker block was split from its eta")

    def test_mutation_keeps_bounds_and_integer_genes(self):
        from optimizer.eta_search import EtaSearchParams, mutate_geometry
        rng = np.random.default_rng(9)
        p = EtaSearchParams()
        base = self.a_chromosome(rng)
        for _ in range(120):
            m = mutate_geometry(rng, base, self.lb, self.ub, p)
            for i in range(16):
                self.assertGreaterEqual(m[i], self.lb[i])
                self.assertLessEqual(m[i], self.ub[i])
            for i in range(10, 16):
                self.assertIsInstance(m[i], (int, np.integer))


class TestPhase(Base):
    def test_phase_period_is_far_below_the_old_mutation_step(self):
        """The quantitative claim behind the phase finding."""
        import pykep as pk

        from optimizer.phase_refine import (da_for_phase, epoch_interval,
                                            phase_periods)
        rng = np.random.default_rng(10)
        x = self.a_chromosome(rng)
        p1, _ = phase_periods(x)
        dt = epoch_interval(self.udp)
        da = abs(da_for_phase(float(x[0]), p1, 2 * p1, pk.MU_EARTH,
                              pk.EARTH_RADIUS, dt))
        # The claim is that the smallest mutation step we ever used spanned
        # several full phase periods, so every mutation of `a` randomized the
        # phase. The period depends on S and on a, so assert the ratio, not a
        # fixed magnitude.
        old_step = 1e-3 * (self.ub[0] - self.lb[0])
        self.assertGreater(old_step / da, 5.0,
                           f"phase period {da:.3e}, old step {old_step:.3e}, "
                           f"ratio {old_step/da:.1f}")

    def test_da_for_phase_wraps_to_the_shortest_equivalent(self):
        import pykep as pk

        from optimizer.phase_refine import da_for_phase, epoch_interval
        dt = epoch_interval(self.udp)
        period = 0.7854
        a = 1.4
        full = da_for_phase(a, period, period, pk.MU_EARTH, pk.EARTH_RADIUS, dt)
        self.assertAlmostEqual(full, 0.0, places=12,
                               msg="a full period must wrap to no change")

    def test_refinement_never_worsens_f1_and_never_moves_f2(self):
        from optimizer.phase_refine import refine_phase
        from optimizer.rover_f1 import RoverCostModel, optimal_rover_set
        rng = np.random.default_rng(12)
        for _ in range(2):
            x = self.a_chromosome(rng)
            model = RoverCostModel(self.udp, x)
            best, _ = optimal_rover_set(model.cost_vector(), self.compat, 4)
            before = model.f1_of_set(best)
            got = refine_phase(self.udp, x, self.compat, grid=4, polish_rounds=1)
            if got is None:
                continue
            y, f1, _ = got
            self.assertLessEqual(f1, before + 1e-12)
            o_before = self.udp.fitness(x)
            o_after = self.udp.fitness(y)
            self.assertAlmostEqual(float(o_after[1]), float(o_before[1]),
                                   places=12, msg="f2 moved; a must not affect f2")


if __name__ == "__main__":
    unittest.main(verbosity=2)
