"""Floating-point entropy evaluation of exact integer frequency histograms."""

import math


def _positive_counts(histogram):
    counts = []
    for count in histogram.values():
        if type(count) is not int:
            raise TypeError("frequencies must be integers")
        if count < 0:
            raise ValueError("frequencies must be nonnegative")
        if count:
            counts.append(count)
    if not counts:
        raise ValueError("distribution must have positive total frequency")
    return counts


def empirical_entropy(histogram):
    counts = _positive_counts(histogram)
    total = sum(counts)
    return -math.fsum((count / total) * math.log2(count / total) for count in counts)


def count_based_entropy(histogram):
    counts = _positive_counts(histogram)
    total = sum(counts)
    return math.log2(total) - math.fsum(
        (count / total) * math.log2(count) for count in counts)
