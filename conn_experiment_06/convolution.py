"""Direct sparse convolution of integer exponent counts."""

from collections import Counter


def convolve_histograms(A, B):
    for histogram in (A, B):
        for exponent, count in histogram.items():
            if type(exponent) is not int or type(count) is not int:
                raise TypeError("exponents and counts must be integers")
            if count < 0:
                raise ValueError("counts must be nonnegative")
    result = Counter()
    for q, nq in A.items():
        for r, nr in B.items():
            if nq and nr:
                result[q + r] += nq * nr
    if sum(result.values()) != sum(A.values()) * sum(B.values()):
        raise AssertionError("convolution conservation failed")
    return result
