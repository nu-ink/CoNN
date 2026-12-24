"""Controlled four-method validation and exact canonicalization invariants."""

from fractions import Fraction
import random
import unittest

from methods import (METHODS, canonicalize_product, instrument_case,
                     decompose_bf16, round_bf16)
from bf16 import reconstruct_bf16
from entropy import empirical_entropy, count_based_entropy
from reference import reference_multiply, round_fraction


def exact_value(sign, p, k):
    return (-1)**sign * (Fraction(p << k) if k >= 0 else Fraction(p, 1 << -k))


class CanonicalTests(unittest.TestCase):
    def test_identity_and_idempotence(self):
        for sign in (0, 1):
            for p, k in ((24, 3), (12, 4), (6, 5), (3, 6)):
                with self.subTest(sign=sign, p=p, k=k):
                    key = canonicalize_product(sign, p, k)
                    self.assertEqual(key, (sign, 3, 6))
                    self.assertEqual(exact_value(*key), exact_value(sign, p, k))
                    self.assertEqual(canonicalize_product(*key), key)
                    self.assertEqual(key[1] % 2, 1)
        self.assertEqual(canonicalize_product(0, 192 * 128, -14), (0, 3, -1))
        self.assertEqual(canonicalize_product(0, 128 * 192, -14), (0, 3, -1))
        self.assertEqual(canonicalize_product(0, 128, -140),
                         canonicalize_product(0, 256, -141))

    def test_invalid_components(self):
        for parts, error in (((0, 0, 0), ValueError), ((0, -1, 0), ValueError),
                             ((2, 1, 0), ValueError), ((True, 1, 0), TypeError),
                             ((0, 1.0, 0), TypeError)):
            with self.subTest(parts=parts):
                with self.assertRaises(error):
                    canonicalize_product(*parts)

    def test_random_finite_products(self):
        rng = random.Random(20261223)
        checked = mismatches = 0
        for _ in range(10000):
            x = (rng.randrange(2) << 15) | rng.randrange(1, 0x7F80)
            y = (rng.randrange(2) << 15) | rng.randrange(1, 0x7F80)
            a, b = decompose_bf16(x), decompose_bf16(y)
            raw = (a["sign"] ^ b["sign"], a["significand"] * b["significand"],
                   a["exponent"] + b["exponent"])
            key = canonicalize_product(*raw)
            expected = reference_multiply(x, y)
            original, normalized = round_bf16(*raw), round_bf16(*key)
            identity = exact_value(*raw) == exact_value(*key)
            match = identity and original == normalized == expected
            checked += 1
            mismatches += not match
            with self.subTest(x=f"0x{x:04X}", y=f"0x{y:04X}"):
                self.assertTrue(identity)
                self.assertEqual(canonicalize_product(*key), key)
                self.assertEqual(key[1] % 2, 1)
                self.assertEqual(normalized, original)
                self.assertEqual(normalized, expected)
        print(f"Sampled finite product canonicalizations: {checked}; mismatches: {mismatches}")

    def test_rounding_boundaries(self):
        boundaries = [(1028, -10), (1036, -10), (2044, -10),
                      (2, -135), (6, -135), (510, -135), (1022, 118)]
        checked = 0
        for sign in (0, 1):
            for middle, k in boundaries:
                for offset in (-1, 0, 1):
                    raw = (sign, middle + offset, k)
                    key = canonicalize_product(*raw)
                    with self.subTest(raw=raw):
                        self.assertEqual(exact_value(*key), exact_value(*raw))
                        expected = round_fraction(sign, abs(exact_value(*raw)))
                        self.assertEqual(round_bf16(*key), expected)
                        self.assertEqual(round_bf16(*raw), expected)
                        checked += 1
        print(f"Canonicalized rational rounding boundary checks: {checked}")


class FourMethodTests(unittest.TestCase):
    cases = entropy_checks = 0
    actual_totals = {"B": 0, "C": 0, "D": 0}
    predicted_totals = {"B": 0, "C": 0, "D": 0}
    max_entropy_difference = 0.0

    @classmethod
    def tearDownClass(cls):
        print(f"Four-method vector cases: {cls.cases}; entropy checks: {cls.entropy_checks}; "
              f"max entropy difference: {cls.max_entropy_difference:.3g}")
        print(f"Actual rounding calls: {cls.actual_totals}; "
              f"predicted rounding calls: {cls.predicted_totals}")

    def compare(self, u, v):
        expected = METHODS["A"](u, v)
        metrics = instrument_case(u, v)
        self.assertLessEqual(metrics["Z_f"], metrics["K_canonical"])
        self.assertLessEqual(metrics["K_canonical"], metrics["K"])
        self.assertLessEqual(metrics["K"], metrics["P"])
        self.assertEqual(metrics["actual_calls"], metrics["predicted_calls"])
        for name, output in metrics["outputs"].items():
            self.assertEqual(dict(output), dict(expected), name)
            type(self).actual_totals[name] += metrics["actual_calls"][name]
            type(self).predicted_totals[name] += metrics["predicted_calls"][name]
        shuffled_u, shuffled_v = list(u), list(v)
        rng = random.Random(20261223)
        rng.shuffle(shuffled_u)
        rng.shuffle(shuffled_v)
        for name, method in METHODS.items():
            result = method(u, v)
            self.assertEqual(dict(result), dict(expected), name)
            self.assertEqual(sum(result.values()), len(u) * len(v))
            self.assertTrue(all(type(count) is int and count > 0 for count in result.values()))
            self.assertEqual(dict(method(v, u)), dict(expected), name + " symmetry")
            self.assertEqual(dict(method(shuffled_u, v)), dict(expected), name + " permutation u")
            self.assertEqual(dict(method(u, shuffled_v)), dict(expected), name + " permutation v")
            if expected:
                difference = abs(empirical_entropy(result) - count_based_entropy(expected))
                self.assertLessEqual(difference, 1e-12)
                self.assertTrue(-1e-12 <= empirical_entropy(result) <= 16 + 1e-12)
                type(self).max_entropy_difference = max(type(self).max_entropy_difference, difference)
                type(self).entropy_checks += 1
        type(self).cases += 1
        return expected, metrics

    def test_classroom(self):
        histogram, metrics = self.compare([0x4000, 0x4000, 0x4080],
                                          [0x4000, 0x4080, 0x4080])
        self.assertEqual(histogram, {0x4080: 2, 0x4100: 5, 0x4180: 2})
        self.assertEqual([metrics[k] for k in ("P", "K", "K_canonical", "Z_f")], [4, 3, 3, 3])
        self.assertLessEqual(abs(empirical_entropy(histogram) - 1.4355205042826666), 1e-12)

    def test_equivalent_products_across_groups(self):
        for u, v in (([0x3F80, 0x3FC0], [0x3F80, 0x3FC0]),
                     ([1, 2], [0x3F80, 0x3F00])):
            with self.subTest(u=u, v=v):
                _, metrics = self.compare(u, v)
                self.assertLess(metrics["K_canonical"], metrics["K"])
                self.assertLess(metrics["actual_calls"]["D"], metrics["actual_calls"]["C"])

    def test_consecutive_exponents(self):
        vector = [reconstruct_bf16(0, 128, q) for q in range(-100, 28)]
        _, metrics = self.compare(vector, vector)
        self.assertEqual((metrics["P"], metrics["K"], metrics["K_canonical"]), (16384, 255, 255))
        self.assertAlmostEqual(metrics["R_C"], 64.25098039215686, places=12)

    def test_exceptional_values(self):
        vector = [0, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0x7F81,
                  0xFF81, 0x3F80, 0xBF80, 1, 0x8001]
        self.compare(vector, vector * 2)

    def test_boundary_vectors(self):
        self.compare([1, 0x8001, 0x7F, 0x80, 0x7F7F, 0xFF7F, 0x3FFF],
                     [0x3F00, 0x3F01, 0x3F80, 0x4000, 0xBF00, 0x3F81])

    def test_empty_and_exceptional_only(self):
        for u, v in (([], []), ([], [0x7FC0]), ([1], []),
                     ([0, 0x8000, 0x7F80], [0xFF80, 0x7FC0])):
            with self.subTest(u=u, v=v):
                histogram, metrics = self.compare(u, v)
                self.assertEqual((metrics["P"], metrics["K"], metrics["K_canonical"], metrics["Z_f"]),
                                 (0, 0, 0, 0))
                self.assertIsNone(metrics["R_C"])
                self.assertIsNone(metrics["R_D"])
                self.assertIsNone(metrics["R_improvement"])

    def test_random_vectors(self):
        rng = random.Random(20261223)
        special = (0, 0x8000, 1, 0x7F, 0x80, 0x7F7F, 0x7F80, 0xFF80, 0x7FC0, 0xFF81)
        checked = 0
        for index in range(100):
            def vector():
                return [rng.choice(special) if rng.random() < 0.3 else rng.randrange(65536)
                        for _ in range(rng.randrange(1, 11))]
            u, v = vector(), vector()
            with self.subTest(case=index):
                self.compare(u, v)
                checked += 1
        print(f"Randomized four-method vector cases completed: {checked}")

    def test_invalid_inputs(self):
        for name, method in METHODS.items():
            for value, error in ((True, TypeError), (-1, ValueError), (65536, ValueError)):
                with self.subTest(name=name, value=value):
                    with self.assertRaises(error):
                        method([1, value], [0x3F80])


if __name__ == "__main__":
    unittest.main()
