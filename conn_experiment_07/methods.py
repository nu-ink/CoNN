"""Controlled integer baselines and global exact-product consolidation."""

from collections import Counter
from pathlib import Path
import sys
from unittest.mock import patch

# Experiment 06 uses sibling imports. Append its directory without shadowing
# this experiment's benchmark.py; the old benchmark is loaded by a unique name.
EXPERIMENT_06 = Path(__file__).resolve().parent.parent / "conn_experiment_06"
if str(EXPERIMENT_06) not in sys.path:
    sys.path.append(str(EXPERIMENT_06))

from bf16 import decompose_bf16
from convolution import convolve_histograms
from histogram import build_histogram
from reference import reference_histogram
import reconstruction as experiment06_reconstruction
from rounding import round_bf16


grouped_reconstruction = experiment06_reconstruction.reconstruct_histogram


def canonicalize_product(sign, p, k):
    """Return the unique signed odd-significand representation of p * 2**k."""
    if any(type(value) is not int for value in (sign, p, k)):
        raise TypeError("product components must be integers")
    if sign not in (0, 1) or p <= 0:
        raise ValueError("canonicalization requires sign 0/1 and positive p")
    removed = (p & -p).bit_length() - 1
    return sign, p >> removed, k + removed


def _pairing_inputs(vector):
    counts = Counter()
    for bits in vector:
        # Reject bool before Counter can merge it with the integer 0 or 1.
        if type(bits) is not int:
            raise TypeError("BF16 encoding must be an integer (not bool)")
        counts[bits] += 1
    finite, categories = [], Counter()
    for bits, count in counts.items():
        parts = decompose_bf16(bits)
        kind, sign = parts["classification"], parts["sign"]
        if kind in ("normal", "subnormal"):
            finite.append((sign, parts["significand"], parts["exponent"], count))
            kind = "finite"
        if kind == "nan":
            sign = 0  # NaN signs and payloads do not affect canonical outputs.
        categories[kind, sign] += count
    return finite, categories


def _group_categories(histogram):
    categories = Counter()
    for (sign, _), exponents in histogram["groups"].items():
        categories["finite", sign] += sum(exponents.values())
    for name, kind in (("zeros", "zero"), ("infinities", "infinity")):
        for sign, count in histogram[name].items():
            categories[kind, sign] += count
    if histogram["nans"]:
        categories["nan", 0] = histogram["nans"]
    return categories


def _add_exceptional(result, categories_a, categories_b):
    """Count disjoint aggregated category/sign pairs; exclude finite/finite."""
    for (kind_a, sign_a), count_a in categories_a.items():
        for (kind_b, sign_b), count_b in categories_b.items():
            if kind_a == kind_b == "finite":
                continue
            if "nan" in (kind_a, kind_b) or {kind_a, kind_b} == {"zero", "infinity"}:
                output = 0x7FC0
            elif "infinity" in (kind_a, kind_b):
                output = ((sign_a ^ sign_b) << 15) | 0x7F80
            else:
                output = (sign_a ^ sign_b) << 15
            result[output] += count_a * count_b


def _check_total(result, u, v):
    if sum(result.values()) != len(u) * len(v):
        raise AssertionError("output frequency conservation failed")
    return result


def controlled_pairing(u, v):
    """Method B: pair distinct finite words using Experiment 06 integer rounding."""
    finite_a, categories_a = _pairing_inputs(u)
    finite_b, categories_b = _pairing_inputs(v)
    result = Counter()
    for s, a, q, count_a in finite_a:
        for t, b, r, count_b in finite_b:
            result[round_bf16(s ^ t, a * b, q + r)] += count_a * count_b
    _add_exceptional(result, categories_a, categories_b)
    return _check_total(result, u, v)


def _canonical_products(A, B):
    products = Counter()
    for (s, a), exponents_a in A["groups"].items():
        for (t, b), exponents_b in B["groups"].items():
            for k, count in convolve_histograms(exponents_a, exponents_b).items():
                products[canonicalize_product(s ^ t, a * b, k)] += count
    return products


def canonical_reconstruction(u, v):
    """Method D: consolidate all exact products globally, then round each once."""
    A, B = build_histogram(u), build_histogram(v)
    products = _canonical_products(A, B)
    result = Counter()
    for (sign, p, k), count in products.items():
        result[round_bf16(sign, p, k)] += count
    _add_exceptional(result, _group_categories(A), _group_categories(B))
    return _check_total(result, u, v)


METHODS = {"A": reference_histogram, "B": controlled_pairing,
           "C": grouped_reconstruction, "D": canonical_reconstruction}


def instrument_case(u, v):
    """Derive sumset bounds and independently count real rounding calls.

    Instrumentation is separate from every timed and allocation execution.
    Patching module bindings is temporary and restored by context managers.
    """
    A, B = build_histogram(u), build_histogram(v)
    du = sum(len(exponents) for exponents in A["groups"].values())
    dv = sum(len(exponents) for exponents in B["groups"].values())
    K = sum(len({q + r for q in E for r in F})
            for E in A["groups"].values() for F in B["groups"].values())
    products = _canonical_products(A, B)
    K_canonical = len(products)
    Z_f = len({round_bf16(*key) for key in products})
    P = du * dv
    if not Z_f <= K_canonical <= K <= P:
        raise AssertionError("rounding-call inequality failed")
    predicted = {"B": P, "C": K, "D": K_canonical}
    actual, outputs = {}, {}
    for name in ("B", "C", "D"):
        count = 0
        def counted_round(*args):
            nonlocal count
            count += 1
            return round_bf16_original(*args)
        round_bf16_original = round_bf16
        target = experiment06_reconstruction if name == "C" else sys.modules[__name__]
        with patch.object(target, "round_bf16", counted_round):
            outputs[name] = METHODS[name](u, v)
        actual[name] = count
    if actual != predicted:
        raise AssertionError(f"rounding calls: expected {predicted}, got {actual}")
    return {"m": len(u), "n": len(v), "d_u": du, "d_v": dv, "P": P,
            "K": K, "K_canonical": K_canonical, "Z_f": Z_f,
            "R_C": P / K if K else None,
            "R_D": P / K_canonical if K_canonical else None,
            "R_improvement": K / K_canonical if K_canonical else None,
            "predicted_calls": predicted, "actual_calls": actual,
            "outputs": outputs}
