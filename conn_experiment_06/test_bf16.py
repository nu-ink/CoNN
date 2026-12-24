"""Exhaustive BF16 checks against an independent binary32 reference."""

from collections import Counter
import math
from fractions import Fraction
import random
import struct
import unittest

from bf16 import decompose_bf16, reconstruct_bf16
from convolution import convolve_histograms
from entropy import empirical_entropy, count_based_entropy
from histogram import build_histogram
from reference import (reference_multiply, reference_histogram,
                       distinct_value_histogram, round_fraction)
from reconstruction import reconstruct_histogram
from rounding import round_bf16


class BF16Tests(unittest.TestCase):
    def test_boundaries_and_known_decompositions(self):
        cases = [
            (0x0000, 0, 0, 0, "zero"),
            (0x8000, 1, 0, 0, "zero"),
            (0x0001, 0, 1, -133, "subnormal"),
            (0x007F, 0, 127, -133, "subnormal"),
            (0x0080, 0, 128, -133, "normal"),
            (0x3F80, 0, 128, -7, "normal"),
            (0xBF80, 1, 128, -7, "normal"),
            (0x4000, 0, 128, -6, "normal"),
            (0x4140, 0, 192, -4, "normal"),
            (0xC140, 1, 192, -4, "normal"),
            (0x7F7F, 0, 255, 120, "normal"),
            (0xFF7F, 1, 255, 120, "normal"),
            (0x7F80, 0, None, None, "infinity"),
            (0xFF80, 1, None, None, "infinity"),
            (0x7FC0, 0, None, None, "nan"),
            (0x7F81, 0, None, None, "nan"),
        ]
        for bits, sign, significand, exponent, classification in cases:
            with self.subTest(bits=f"0x{bits:04X}"):
                self.assertEqual(decompose_bf16(bits), {
                    "sign": sign,
                    "significand": significand,
                    "exponent": exponent,
                    "classification": classification,
                })

    def test_invalid_inputs(self):
        for bits in (None, True, False, 1.0, "1", b"1", [], {}):
            with self.subTest(bits=repr(bits)):
                with self.assertRaises(TypeError):
                    decompose_bf16(bits)
        for bits in (-1, 65536, 10**100):
            with self.subTest(bits=bits):
                with self.assertRaises(ValueError):
                    decompose_bf16(bits)

        for components in ((True, 128, -7), (0, None, None), (0, 128.0, -7)):
            with self.subTest(components=components):
                with self.assertRaises(TypeError):
                    reconstruct_bf16(*components)
        for components in ((2, 128, -7), (0, 0, -133), (0, 127, -132),
                           (0, 256, 0), (0, 128, 121)):
            with self.subTest(components=components):
                with self.assertRaises(ValueError):
                    reconstruct_bf16(*components)

    def test_exhaustive(self):
        counts = Counter()
        examined = finite_checks = numerical_checks = nonzero_checks = 0
        classification_mismatches = reconstruction_mismatches = 0
        numerical_mismatches = failed_patterns = 0
        minimum_normal = math.ldexp(1.0, -126)

        for bits in range(65536):
            examined += 1
            with self.subTest(bits=f"0x{bits:04X}"):
                try:
                    parts = decompose_bf16(bits)
                    sign = parts["sign"]
                    significand = parts["significand"]
                    exponent = parts["exponent"]
                    classification = parts["classification"]
                    counts[classification] += 1
                    reference = struct.unpack(">f", struct.pack(">I", bits << 16))[0]
                    reference_sign = int(math.copysign(1.0, reference) < 0)
                    self.assertEqual(sign, reference_sign, "sign")

                    if math.isnan(reference):
                        expected_classification = "nan"
                    elif math.isinf(reference):
                        expected_classification = "infinity"
                    elif reference == 0:
                        expected_classification = "zero"
                    elif abs(reference) < minimum_normal:
                        expected_classification = "subnormal"
                    else:
                        expected_classification = "normal"
                    classification_mismatches += classification != expected_classification
                    self.assertEqual(classification, expected_classification, "classification")

                    if classification in ("infinity", "nan"):
                        self.assertIsNone(significand)
                        self.assertIsNone(exponent)
                        continue

                    self.assertIs(type(significand), int)
                    self.assertIs(type(exponent), int)
                    if classification == "normal":
                        self.assertTrue(128 <= significand <= 255,
                                        f"expected significand in [128, 255], got {significand}")
                        self.assertTrue(-133 <= exponent <= 120,
                                        f"expected exponent in [-133, 120], got {exponent}")
                    elif classification == "subnormal":
                        self.assertTrue(1 <= significand <= 127,
                                        f"expected significand in [1, 127], got {significand}")
                        self.assertEqual(exponent, -133)
                    else:
                        self.assertEqual((significand, exponent), (0, 0))

                    value = math.ldexp((-1)**sign * significand, exponent)
                    numerical_checks += 1
                    # Integer multiplication loses negative zero; check its sign
                    # independently through the reconstructed encoding below.
                    numerical_mismatches += value != reference
                    nonzero_checks += reference != 0
                    self.assertEqual(value, reference, "finite numerical value")

                    reconstructed = reconstruct_bf16(sign, significand, exponent)
                    finite_checks += 1
                    reconstruction_mismatches += reconstructed != bits
                    self.assertEqual(reconstructed, bits,
                                     f"expected 0x{bits:04X}, got 0x{reconstructed:04X}")
                    if reference == 0:
                        reconstructed_zero = struct.unpack(
                            ">f", struct.pack(">I", reconstructed << 16))[0]
                        self.assertEqual(math.copysign(1.0, reconstructed_zero),
                                         math.copysign(1.0, reference), "zero sign")
                except AssertionError:
                    failed_patterns += 1
                    raise

        expected_counts = {"normal": 65024, "subnormal": 254, "zero": 2,
                           "infinity": 2, "nan": 254}
        self.assertEqual(dict(counts), expected_counts)
        self.assertEqual(examined, 65536)
        self.assertEqual(finite_checks, 65280)
        self.assertEqual(numerical_checks, 65280)
        self.assertEqual(nonzero_checks, 65278)
        result = "PASS" if failed_patterns == 0 else "FAIL"
        print("\n" + "=" * 60)
        print("CONN-006-001 - BF16 DECOMPOSITION VALIDATION")
        print("=" * 60)
        rows = [
            ("Total patterns examined", examined),
            ("Normal numbers", counts["normal"]),
            ("Subnormal numbers", counts["subnormal"]),
            ("Signed zeros", counts["zero"]),
            ("Infinities", counts["infinity"]),
            ("NaNs", counts["nan"]),
            ("Finite reconstruction checks", finite_checks),
            ("Numerical validation checks", numerical_checks),
            ("Finite nonzero decomposition checks", nonzero_checks),
            ("Classification mismatches", classification_mismatches),
            ("Reconstruction mismatches", reconstruction_mismatches),
            ("Numerical mismatches", numerical_mismatches),
            ("Failed patterns", failed_patterns),
        ]
        for label, count in rows:
            print(f"{label + ':':<40}{count:>12,}")
        print(f"{'Overall result:':<40}{result:>12}")
        print("=" * 60)


class ReferenceTests(unittest.TestCase):
    def test_known_products(self):
        cases = [
            (0x4000, 0x4040, 0x40C0),  # 2 * 3 = 6
            (0xC140, 0x4000, 0xC1C0),  # -12 * 2 = -24
            (0x3F80, 0x0001, 0x0001),
            (0x0000, 0xBF80, 0x8000),
            (0x8000, 0xBF80, 0x0000),
            (0x8000, 0x0000, 0x8000),
            (0x7F80, 0xBF80, 0xFF80),
            (0xFF80, 0xFF80, 0x7F80),
            (0x7F80, 0x0000, 0x7FC0),
            (0xFF80, 0x8000, 0x7FC0),
            (0x7F81, 0x3F80, 0x7FC0),
            (0xFF81, 0x7F80, 0x7FC0),
            (0x7F7F, 0x4000, 0x7F80),
            (0xFF7F, 0x4000, 0xFF80),
            (0x0001, 0x3F00, 0x0000),  # half minimum subnormal, even zero
            (0x8001, 0x3F00, 0x8000),
            (0x0003, 0x3F00, 0x0002),  # odd tie rounds upward to even
            (0x0080, 0x3F00, 0x0040),
        ]
        checked = 0
        for x, y, expected in cases:
            with self.subTest(x=f"0x{x:04X}", y=f"0x{y:04X}"):
                self.assertEqual(reference_multiply(x, y), expected)
                self.assertEqual(reference_multiply(y, x), expected)
                checked += 2
        print(f"Known independent reference products checked: {checked}")

    def test_invalid_inputs(self):
        for value, error in ((True, TypeError), (1.0, TypeError),
                             (-1, ValueError), (65536, ValueError)):
            with self.subTest(value=value):
                with self.assertRaises(error):
                    reference_multiply(value, 0x3F80)


class HistogramConvolutionTests(unittest.TestCase):
    def test_grouping_and_exceptions(self):
        vector = [0x4000, 0x4000, 0x4080, 0xC000, 1, 0, 0x8000,
                  0x7F80, 0xFF80, 0x7FC0, 0xFF81]
        result = build_histogram(vector)
        self.assertEqual(result["groups"], {
            (0, 128): Counter({-6: 2, -5: 1}),
            (1, 128): Counter({-6: 1}), (0, 1): Counter({-133: 1})})
        self.assertEqual(result["zeros"], Counter({0: 1, 1: 1}))
        self.assertEqual(result["infinities"], Counter({0: 1, 1: 1}))
        self.assertEqual(result["nans"], 2)
        self.assertEqual(result["length"], len(vector))
        total = sum(sum(h.values()) for h in result["groups"].values())
        total += sum(result["zeros"].values()) + sum(result["infinities"].values())
        self.assertEqual(total + result["nans"], len(vector))
        self.assertEqual(build_histogram([])["length"], 0)

    def test_sparse_integer_convolution(self):
        huge = 10**80
        cases = [({}, {}, {}), ({1: 3}, {}, {}),
                 ({-6: 2, -5: 1}, {-6: 1, -5: 2}, {-12: 2, -11: 5, -10: 2}),
                 ({-133: huge}, {120: huge}, {-13: huge**2}),
                 ({-100: 1, 100: 2}, {-200: 3, 200: 4},
                  {-300: 3, 100: 4, -100: 6, 300: 8}),
                 ({0: 0}, {1: 4}, {})]
        for A, B, expected in cases:
            with self.subTest(A=A, B=B):
                actual = convolve_histograms(A, B)
                self.assertEqual(actual, expected)
                self.assertEqual(sum(actual.values()), sum(A.values()) * sum(B.values()))
                self.assertTrue(all(type(x) is int for x in actual.values()))

    def test_invalid_convolution(self):
        with self.assertRaises(ValueError):
            convolve_histograms({0: -1}, {1: 1})
        with self.assertRaises(TypeError):
            convolve_histograms({0: 1.0}, {1: 1})


class RoundingTests(unittest.TestCase):
    def test_exact_encodings(self):
        checked = 0
        for bits in range(65536):
            parts = decompose_bf16(bits)
            if parts["significand"] is not None:
                with self.subTest(bits=f"0x{bits:04X}"):
                    self.assertEqual(round_bf16(parts["sign"], parts["significand"],
                                                parts["exponent"]), bits)
                    checked += 1
        print(f"Exact finite production rounding checks: {checked}")

    def test_halfway_boundaries(self):
        # The three adjacent integer numerators straddle each exact midpoint.
        # expected: (below, tie, above), positive magnitudes.
        boundaries = [
            (1028, -10, (0x3F80, 0x3F80, 0x3F81)),  # midpoint 1 + 2**-8
            (1036, -10, (0x3F81, 0x3F82, 0x3F82)),  # midpoint 1 + 3*2**-8
            (2044, -10, (0x3FFF, 0x4000, 0x4000)),  # midpoint 2 - 2**-8
            (2, -135, (0x0000, 0x0000, 0x0001)),  # zero underflow tie
            (6, -135, (0x0001, 0x0002, 0x0002)),  # subnormal odd tie
            (510, -135, (0x007F, 0x0080, 0x0080)),  # normal transition
            (1022, 118, (0x7F7F, 0x7F80, 0x7F80)),  # overflow midpoint
        ]
        checked = 0
        for middle, exponent, expected in boundaries:
            for sign in (0, 1):
                for offset, output in zip((-1, 0, 1), expected):
                    significand = middle + offset
                    value = (Fraction(significand * 2**exponent) if exponent >= 0
                             else Fraction(significand, 2**-exponent))
                    wanted = (sign << 15) | output
                    with self.subTest(sign=sign, significand=significand, exponent=exponent):
                        self.assertEqual(round_fraction(sign, value), wanted)
                        self.assertEqual(round_bf16(sign, significand, exponent), wanted)
                        checked += 1
        print(f"Independent halfway rounding boundary checks: {checked}")

    def test_invalid_rounding(self):
        for parts, error in (((0, 1.0, 0), TypeError), ((2, 1, 0), ValueError),
                             ((0, -1, 0), ValueError)):
            with self.subTest(parts=parts):
                with self.assertRaises(error):
                    round_bf16(*parts)

    def test_random_products_against_reference(self):
        rng = random.Random(20261223)
        checked = mismatches = 0
        exceptional = (0, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0xFF81)
        for index in range(10000):
            x, y = rng.randrange(65536), rng.randrange(65536)
            # Explicitly enrich the exceptional tail while retaining random pairs.
            if index % 10 == 0:
                x = rng.choice(exceptional)
            a, b = decompose_bf16(x), decompose_bf16(y)
            expected = reference_multiply(x, y)
            if a["significand"] is not None and b["significand"] is not None:
                actual = round_bf16(a["sign"] ^ b["sign"],
                                    a["significand"] * b["significand"],
                                    a["exponent"] + b["exponent"])
            else:
                actual_histogram = reconstruct_histogram([x], [y])
                self.assertEqual(sum(actual_histogram.values()), 1)
                actual = next(iter(actual_histogram))
            checked += 1
            mismatches += actual != expected
            with self.subTest(x=f"0x{x:04X}", y=f"0x{y:04X}"):
                self.assertEqual(actual, expected,
                                 f"expected 0x{expected:04X}, got 0x{actual:04X}")
        print(f"Sampled multiplication pairs: {checked}; mismatches: {mismatches}")


class ReconstructionTests(unittest.TestCase):
    def compare_methods(self, u, v):
        reference = reference_histogram(u, v)
        distinct = distinct_value_histogram(u, v)
        actual = reconstruct_histogram(u, v)
        self.assertEqual(actual, reference)
        self.assertEqual(distinct, reference)
        for histogram in (reference, distinct, actual):
            self.assertEqual(sum(histogram.values()), len(u) * len(v))
            self.assertTrue(all(type(n) is int and n > 0 for n in histogram.values()))
        self.assertEqual(actual, reconstruct_histogram(v, u))
        shuffled_u, shuffled_v = list(u), list(v)
        rng = random.Random(20261223)
        rng.shuffle(shuffled_u)
        rng.shuffle(shuffled_v)
        self.assertEqual(actual, reconstruct_histogram(shuffled_u, v))
        self.assertEqual(actual, reconstruct_histogram(u, shuffled_v))
        self.assertEqual(actual, reconstruct_histogram(shuffled_u, shuffled_v))
        if actual:
            first, second = empirical_entropy(actual), count_based_entropy(actual)
            self.assertLessEqual(abs(first - second), 1e-12)
            self.assertTrue(-1e-12 <= first <= 16 + 1e-12)
        return actual

    def test_classroom_example(self):
        u, v = [0x4000, 0x4000, 0x4080], [0x4000, 0x4080, 0x4080]
        self.assertEqual(build_histogram(u)["groups"], {(0, 128): {-6: 2, -5: 1}})
        self.assertEqual(build_histogram(v)["groups"], {(0, 128): {-6: 1, -5: 2}})
        result = self.compare_methods(u, v)
        self.assertEqual(result, {0x4080: 2, 0x4100: 5, 0x4180: 2})
        self.assertLessEqual(abs(empirical_entropy(result) - 1.4355205042826666), 1e-12)

    def test_empty_and_repeated(self):
        for u, v in (([], []), ([], [0x7FC0]), ([0xFF80], []),
                     ([0xC000] * 20, [0x4000] * 15)):
            with self.subTest(u=u, v=v):
                self.compare_methods(u, v)

    def test_exceptional_cross_product(self):
        values = [0, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0xFF81,
                  0x3F80, 0xBF80, 1, 0x8001, 0x7F7F, 0xFF7F]
        self.compare_methods(values, values)

    def test_random_vectors(self):
        rng = random.Random(20261223)
        checked = entries = 0
        special = (0, 0x8000, 1, 0x8001, 0x7F80, 0xFF80, 0x7FC0, 0xFF81,
                   0x3F80, 0xBF80, 0x7F7F)
        for index in range(100):
            def vector():
                return [rng.choice(special) if rng.random() < 0.35 else rng.randrange(65536)
                        for _ in range(rng.randrange(1, 13))]
            u, v = vector(), vector()
            with self.subTest(case=index):
                self.compare_methods(u, v)
                checked += 1
                entries += len(u) * len(v)
        print(f"Sampled three-method vector comparisons: {checked}; "
              f"reference element pairs: {entries}; all exact histogram, conservation, "
              "permutation, symmetry and entropy assertions completed")


class EntropyTests(unittest.TestCase):
    def test_known_distributions(self):
        for size in (1, 2, 4, 8, 65536):
            histogram = {x: 1 for x in range(size)}
            for method in (empirical_entropy, count_based_entropy):
                with self.subTest(size=size, method=method.__name__):
                    self.assertLessEqual(abs(method(histogram) - math.log2(size)), 1e-12)
        counts = {0: 2, 1: 5, 2: 2, 3: 0}
        for method in (empirical_entropy, count_based_entropy):
            self.assertLessEqual(abs(method(counts) - 1.4355205042826666), 1e-12)

    def test_invalid_distributions(self):
        for histogram in ({}, {0: 0}, {0: -1}, {0: 2, 1: -1}):
            for method in (empirical_entropy, count_based_entropy):
                with self.subTest(histogram=histogram, method=method.__name__):
                    with self.assertRaises(ValueError):
                        method(histogram)
        for method in (empirical_entropy, count_based_entropy):
            with self.assertRaises(TypeError):
                method({0: 1.5})


if __name__ == "__main__":
    unittest.main()
