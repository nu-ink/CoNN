"""Exact output frequencies through grouped exponent convolution."""

from collections import Counter
from histogram import build_histogram
from convolution import convolve_histograms
from rounding import round_bf16


def reconstruct_histogram(u, v):
    A, B = build_histogram(u), build_histogram(v)
    result = Counter()
    for (s, a), exponents_a in A["groups"].items():
        for (t, b), exponents_b in B["groups"].items():
            combined = convolve_histograms(exponents_a, exponents_b)
            for exponent, count in combined.items():
                result[round_bf16(s ^ t, a * b, exponent)] += count

    # Disjoint NaN cases: left NaN with anything; right NaN with non-NaN left.
    nan_count = A["nans"] * B["length"] + B["nans"] * (A["length"] - A["nans"])
    if nan_count:
        result[0x7FC0] += nan_count

    categories = []
    for inputs in (A, B):
        finite = Counter()
        for (sign, _), exponents in inputs["groups"].items():
            finite[sign] += sum(exponents.values())
        categories.append({"finite": finite, "zero": inputs["zeros"],
                           "infinity": inputs["infinities"]})
    for kind_a, signs_a in categories[0].items():
        for kind_b, signs_b in categories[1].items():
            if kind_a == kind_b == "finite":
                continue
            for sign_a, count_a in signs_a.items():
                for sign_b, count_b in signs_b.items():
                    if {kind_a, kind_b} == {"zero", "infinity"}:
                        bits = 0x7FC0
                    elif "infinity" in (kind_a, kind_b):
                        bits = ((sign_a ^ sign_b) << 15) | 0x7F80
                    else:
                        bits = (sign_a ^ sign_b) << 15
                    result[bits] += count_a * count_b
    if sum(result.values()) != A["length"] * B["length"]:
        raise AssertionError("output histogram conservation failed")
    return result
