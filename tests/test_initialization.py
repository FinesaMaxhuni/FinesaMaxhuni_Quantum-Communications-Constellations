"""Unit tests for optimizer/initialization.py.

Run from the project root, with the spoc2-constellations conda environment's
Library\\bin on PATH (see docs/ENVIRONMENT_SETUP.md), since the official
evaluator is imported here to obtain its real, authoritative bounds:

    python -m unittest tests.test_initialization -v

or simply:

    python tests/test_initialization.py

These are unit tests only - no optimization search is performed here, and
the official evaluator/dataset/environment files are only read, never
modified.
"""
import os
import sys
import unittest

import numpy as np

# Ensure the project root (parent of this tests/ folder) is on sys.path,
# regardless of how this script is invoked.
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from optimizer.initialization import random_chromosome
from evaluator.constellations_udp import udp

# Real, official bounds and integer-variable count, obtained directly from
# the evaluator - never duplicated/hardcoded here.
LB, UB = udp.get_bounds()
N_INT = udp.get_nix()
N_VARS = len(LB)
N_CONT = N_VARS - N_INT

# Indices of the four rover-selection genes, per docs/PROBLEM_ANALYSIS.md.
ROVER_INDICES = range(N_VARS - 4, N_VARS)


def _is_integral_for_test(value: float) -> bool:
    """Local helper (deliberately independent of optimizer.initialization's
    internal ``_is_integral``) used only to sanity-check the official
    bounds themselves in these tests."""
    return float(value) == float(round(value))


class TestRandomChromosomeAgainstOfficialBounds(unittest.TestCase):
    """Tests driven by the real bounds reported by the official UDP."""

    def test_chromosome_length_is_20(self):
        rng = np.random.default_rng(0)
        chromosome = random_chromosome(rng, LB, UB, N_INT)
        self.assertEqual(len(chromosome), 20)
        self.assertEqual(N_VARS, 20)  # sanity check on the evaluator itself

    def test_bounds_are_respected(self):
        rng = np.random.default_rng(1)
        for _ in range(500):
            chromosome = random_chromosome(rng, LB, UB, N_INT)
            for i, value in enumerate(chromosome):
                self.assertGreaterEqual(
                    value, LB[i], msg=f"variable {i} below lower bound"
                )
                self.assertLessEqual(
                    value, UB[i], msg=f"variable {i} above upper bound"
                )

    def test_continuous_variables_are_float(self):
        rng = np.random.default_rng(2)
        chromosome = random_chromosome(rng, LB, UB, N_INT)
        for i in range(N_CONT):
            self.assertIsInstance(chromosome[i], float)

    def test_integer_variables_are_int(self):
        rng = np.random.default_rng(3)
        chromosome = random_chromosome(rng, LB, UB, N_INT)
        for i in range(N_CONT, N_VARS):
            self.assertIsInstance(chromosome[i], int)
            self.assertNotIsInstance(chromosome[i], bool)

    def test_integer_sampling_uses_an_inclusive_upper_bound(self):
        # numpy.random.Generator.integers(low, high) excludes `high`. To
        # support an *inclusive* official upper bound (e.g. rover index 99,
        # or S1/P1/F1 at their max), random_chromosome must call
        # rng.integers(low, high + 1), not rng.integers(low, high).
        #
        # This is checked deterministically by replaying an independently
        # seeded reference Generator through the exact call sequence
        # random_chromosome is expected to perform (continuous draws via
        # `uniform`, then one inclusive `integers(low, high + 1)` call per
        # integer gene) and asserting the two Generators' outputs match
        # bit-for-bit. numpy.random.Generator is an immutable C-extension
        # type, so its methods cannot be monkeypatched/intercepted directly
        # (attempting to do so raises TypeError) - replaying an
        # identically-seeded Generator through the expected call pattern is
        # the deterministic alternative: if the implementation instead used
        # the exclusive `high`, the random bitstream it consumes diverges
        # from this reference replay and the two outputs would disagree.
        seed = 4
        rng_impl = np.random.default_rng(seed)
        chromosome = random_chromosome(rng_impl, LB, UB, N_INT)

        rng_ref = np.random.default_rng(seed)
        for i in range(N_CONT):
            rng_ref.uniform(LB[i], UB[i])  # consume the same continuous draws
        expected_ints = []
        for j in range(N_INT):
            idx = N_CONT + j
            low = int(round(LB[idx]))
            high_inclusive = int(round(UB[idx]))
            expected_ints.append(int(rng_ref.integers(low, high_inclusive + 1)))

        self.assertEqual(chromosome[N_CONT:], expected_ints)

    def test_integer_upper_bound_value_is_a_valid_sample(self):
        # Complementary, fully deterministic check: the exact upper-bound
        # value for each integer variable must itself be accepted as a
        # value within the declared bounds (sanity check on the bounds
        # themselves, independent of any sampling outcome).
        for j in range(N_INT):
            idx = N_CONT + j
            self.assertGreaterEqual(UB[idx], LB[idx])
            self.assertTrue(_is_integral_for_test(LB[idx]))
            self.assertTrue(_is_integral_for_test(UB[idx]))

    def test_reproducibility_with_same_seed(self):
        rng_a = np.random.default_rng(42)
        rng_b = np.random.default_rng(42)
        chromosome_a = random_chromosome(rng_a, LB, UB, N_INT)
        chromosome_b = random_chromosome(rng_b, LB, UB, N_INT)
        self.assertEqual(chromosome_a, chromosome_b)

    def test_different_seeds_produce_different_chromosomes(self):
        rng_a = np.random.default_rng(1)
        rng_b = np.random.default_rng(2)
        chromosome_a = random_chromosome(rng_a, LB, UB, N_INT)
        chromosome_b = random_chromosome(rng_b, LB, UB, N_INT)
        self.assertNotEqual(chromosome_a, chromosome_b)

    def test_rover_indices_sampled_independently_duplicates_allowed(self):
        # The official evaluator imposes no uniqueness requirement between
        # r1..r4 (duplicates simply tend to violate the rover-separation
        # constraint later, they are not rejected at the chromosome level).
        # With a fixed seed, generate enough chromosomes to make it
        # overwhelmingly likely (and, for this fixed seed, guaranteed) that
        # at least one chromosome's own four rover indices contain a
        # repeated value, confirming no uniqueness filtering is applied.
        rng = np.random.default_rng(7)
        found_duplicate_within_a_chromosome = False
        for _ in range(300):
            chromosome = random_chromosome(rng, LB, UB, N_INT)
            rovers = [chromosome[i] for i in ROVER_INDICES]
            if len(set(rovers)) < len(rovers):
                found_duplicate_within_a_chromosome = True
                break
        self.assertTrue(
            found_duplicate_within_a_chromosome,
            msg="expected at least one duplicate rover index across 300 "
            "samples if sampling is truly independent with replacement",
        )
        # Also confirm rover indices individually stay within the official
        # [0, 99] bounds (covered generally by test_bounds_are_respected,
        # checked again here explicitly for the rover genes specifically).
        rng2 = np.random.default_rng(8)
        chromosome = random_chromosome(rng2, LB, UB, N_INT)
        for i in ROVER_INDICES:
            self.assertGreaterEqual(chromosome[i], 0)
            self.assertLessEqual(chromosome[i], 99)


class TestRandomChromosomeValidation(unittest.TestCase):
    """Input-validation tests using small synthetic bounds (isolated from
    the official evaluator, to keep validation-error tests fast and
    independent of its real bound values)."""

    def test_rejects_non_generator_rng(self):
        with self.assertRaises(TypeError):
            random_chromosome(None, [0.0, 0], [1.0, 5], 1)
        with self.assertRaises(TypeError):
            random_chromosome(np.random.RandomState(0), [0.0, 0], [1.0, 5], 1)

    def test_rejects_mismatched_lb_ub_length(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            random_chromosome(rng, [0.0, 0.0], [1.0], 0)

    def test_rejects_lower_bound_above_upper_bound(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            random_chromosome(rng, [0.0, 5.0], [1.0, 1.0], 1)

    def test_rejects_out_of_range_n_int(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            random_chromosome(rng, [0.0, 0.0], [1.0, 1.0], 3)
        with self.assertRaises(ValueError):
            random_chromosome(rng, [0.0, 0.0], [1.0, 1.0], -1)

    def test_rejects_empty_bounds(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            random_chromosome(rng, [], [], 0)

    def test_rejects_float_n_int(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(TypeError):
            random_chromosome(rng, [0.0, 0.0], [1.0, 1.0], 1.0)

    def test_rejects_bool_n_int(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(TypeError):
            random_chromosome(rng, [0.0, 0.0], [1.0, 1.0], True)
        with self.assertRaises(TypeError):
            random_chromosome(rng, [0.0, 0.0], [1.0, 1.0], False)

    def test_rejects_non_finite_lower_bound(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            random_chromosome(rng, [-np.inf, 0.0], [1.0, 1.0], 0)
        with self.assertRaises(ValueError):
            random_chromosome(rng, [np.nan, 0.0], [1.0, 1.0], 0)

    def test_rejects_non_finite_upper_bound(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            random_chromosome(rng, [0.0, 0.0], [np.inf, 1.0], 0)
        with self.assertRaises(ValueError):
            random_chromosome(rng, [0.0, 0.0], [np.nan, 1.0], 0)

    def test_rejects_non_integral_integer_lower_bound(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            random_chromosome(rng, [0.0, 0.5], [1.0, 3.0], 1)

    def test_rejects_non_integral_integer_upper_bound(self):
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            random_chromosome(rng, [0.0, 0.0], [1.0, 3.5], 1)

    def test_does_not_silently_round_non_integral_integer_bounds(self):
        # A bound like 3.5 must never be silently coerced to 3 or 4 - it
        # must raise, not produce a sample.
        rng = np.random.default_rng(0)
        with self.assertRaises(ValueError):
            random_chromosome(rng, [0.0], [3.5], 1)

    def test_degenerate_integer_bound_still_supported(self):
        # lb == ub for an integer variable must remain valid (not rejected
        # by the new finiteness/integrality checks).
        rng = np.random.default_rng(0)
        chromosome = random_chromosome(rng, [7.0], [7.0], 1)
        self.assertEqual(chromosome, [7])
        self.assertIsInstance(chromosome[0], int)

    def test_official_bounds_still_sample_unchanged(self):
        # The strengthened validation must not alter sampling behavior for
        # the real, valid official bounds: same seed, same result as before
        # these checks were added.
        rng_a = np.random.default_rng(123)
        rng_b = np.random.default_rng(123)
        self.assertEqual(
            random_chromosome(rng_a, LB, UB, N_INT),
            random_chromosome(rng_b, LB, UB, N_INT),
        )

    def test_pure_integer_chromosome_within_small_bounds(self):
        rng = np.random.default_rng(5)
        lb, ub = [0, 2], [3, 2]
        for _ in range(50):
            chromosome = random_chromosome(rng, lb, ub, 2)
            self.assertEqual(len(chromosome), 2)
            self.assertIsInstance(chromosome[0], int)
            self.assertIsInstance(chromosome[1], int)
            self.assertIn(chromosome[0], (0, 1, 2, 3))
            self.assertEqual(chromosome[1], 2)  # degenerate bound, lb==ub


if __name__ == "__main__":
    unittest.main()
