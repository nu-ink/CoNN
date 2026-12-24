"""Group finite nonzero inputs by sign/significand and count exponents."""

from collections import Counter
from bf16 import decompose_bf16


def build_histogram(vector):
    groups, zeros, infinities = {}, Counter(), Counter()
    nans = length = 0
    for bits in vector:
        parts = decompose_bf16(bits)
        length += 1
        sign, kind = parts["sign"], parts["classification"]
        if kind == "nan":
            nans += 1
        elif kind == "zero":
            zeros[sign] += 1
        elif kind == "infinity":
            infinities[sign] += 1
        else:
            key = (sign, parts["significand"])
            groups.setdefault(key, Counter())[parts["exponent"]] += 1
    total = sum(sum(h.values()) for h in groups.values())
    if total + sum(zeros.values()) + sum(infinities.values()) + nans != length:
        raise AssertionError("input histogram conservation failed")
    return {"groups": groups, "zeros": zeros, "infinities": infinities,
            "nans": nans, "length": length}
