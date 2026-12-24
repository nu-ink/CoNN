"""Reproducible console comparison; timings and allocation runs are separate."""

from collections import Counter
import platform
import random
import statistics
import time
import tracemalloc

from entropy import empirical_entropy, count_based_entropy
from histogram import build_histogram
from reference import reference_histogram, distinct_value_histogram
from reconstruction import reconstruct_histogram


SEED = 20261223
LENGTHS = (8, 16, 32, 64, 128, 256)
METHODS = (("A", reference_histogram), ("B", distinct_value_histogram),
           ("C", reconstruct_histogram))


def make_case(kind, length, rng):
    """Create two independently drawn vectors from the specified population."""
    def vector():
        if kind == "constant":
            return [0x4000] * length
        if kind == "repeated":
            return rng.choices((0x3F80, 0x4000, 0x4040, 0x4080), k=length)
        if kind == "shared-significand":
            return [(rng.randrange(1, 255) << 7) | 32 for _ in range(length)]
        if kind == "random-finite":
            return [(rng.randrange(2) << 15) | rng.randrange(0x7F80)
                    for _ in range(length)]
        if kind == "mixed-signs":
            return [(rng.randrange(2) << 15) | rng.choice((0x3F80, 0x4000, 0x4140))
                    for _ in range(length)]
        if kind == "sparse-zero":
            return rng.choices((0, 0x8000, 0x3F80, 0xC000),
                               weights=(7, 7, 1, 1), k=length)
        if kind == "subnormal-heavy":
            return [(rng.randrange(2) << 15) | rng.randrange(1, 128)
                    for _ in range(length)]
        if kind == "exceptional":
            return rng.choices((0, 0x8000, 0x7F80, 0xFF80, 0x7FC0, 0xFF81,
                                0x3F80, 0xC000, 1), k=length)
        raise ValueError("unknown distribution")
    return vector(), vector()


def run_benchmarks():
    rng = random.Random(SEED)
    rows = []
    print(f"Python {platform.python_version()} / {platform.system()} {platform.release()}")
    print(f"Seed {SEED}; three timed repeats; median; warmed reference decode cache.")
    print("Allocation is peak traced Python bytes in a separate untimed run.")
    print("Case                  m   n entries distinct(u,v) groups(u,v) outputs "
          "method median_ms peak_bytes entropy_bits agree conserve")
    kinds = ("constant", "repeated", "shared-significand", "random-finite",
             "mixed-signs", "sparse-zero", "subnormal-heavy", "exceptional")
    max_entropy_difference = 0.0
    histogram_comparisons = histogram_mismatches = 0
    conservation_failures = entropy_discrepancies = 0
    for kind in kinds:
        for length in LENGTHS:
            u, v = make_case(kind, length, rng)
            distinct = (len(Counter(u)), len(Counter(v)))
            groups = (len(build_histogram(u)["groups"]), len(build_histogram(v)["groups"]))
            # Full histogram comparisons also warm the independent decoder cache.
            expected = reference_histogram(u, v)
            for name, method in METHODS:
                actual = method(u, v)
                agreement = actual == expected
                conservation = sum(actual.values()) == len(u) * len(v)
                histogram_comparisons += 1
                histogram_mismatches += not agreement
                conservation_failures += not conservation
                if not agreement or not conservation:
                    raise AssertionError(f"{kind}/{length}/{name}: histogram mismatch")
                entropy = empirical_entropy(actual)
                difference = abs(entropy - count_based_entropy(actual))
                max_entropy_difference = max(max_entropy_difference, difference)
                entropy_discrepancies += difference > 1e-12
                if difference > 1e-12 or not -1e-12 <= entropy <= 16 + 1e-12:
                    raise AssertionError("entropy validation failed")
                timings = []
                for _ in range(3):
                    start = time.perf_counter()
                    timed = method(u, v)
                    timings.append(time.perf_counter() - start)
                    histogram_comparisons += 1
                    histogram_mismatches += timed != expected
                    conservation_failures += sum(timed.values()) != len(u) * len(v)
                    if timed != expected:
                        raise AssertionError("timed histogram mismatch")
                tracemalloc.start()
                try:
                    allocated = method(u, v)
                    _, peak = tracemalloc.get_traced_memory()
                finally:
                    tracemalloc.stop()
                if allocated != expected:
                    raise AssertionError("allocation-run histogram mismatch")
                histogram_comparisons += 1
                histogram_mismatches += allocated != expected
                conservation_failures += sum(allocated.values()) != len(u) * len(v)
                elapsed = statistics.median(timings)
                rows.append((kind, length, name, elapsed, peak))
                print(f"{kind:<20} {length:3} {length:3} {length**2:7} "
                      f"{str(distinct):>13} {str(groups):>11} {len(actual):7} "
                      f"{name:>6} {elapsed*1000:9.3f} {peak:10} {entropy:12.9f} "
                      f"{str(agreement):>5} {str(conservation):>8}", flush=True)
    print("\nMedian milliseconds across the six vector lengths (descriptive only):")
    print("Case                       A_ms       B_ms       C_ms C_slower_A C_slower_B")
    slower_a = slower_b = 0
    for kind in kinds:
        medians = [statistics.median(row[3] for row in rows
                                    if row[0] == kind and row[2] == method)
                   for method in ("A", "B", "C")]
        comparisons = {}
        for method in ("A", "B"):
            comparisons[method] = []
            for length in LENGTHS:
                times = {row[2]: row[3] for row in rows
                         if row[0] == kind and row[1] == length}
                if times["C"] > times[method]:
                    comparisons[method].append(length)
        slower_a += len(comparisons["A"])
        slower_b += len(comparisons["B"])
        print(f"{kind:<22} {medians[0]*1000:10.3f} {medians[1]*1000:10.3f} "
              f"{medians[2]*1000:10.3f} {len(comparisons['A']):10} {len(comparisons['B']):10}")
        print(f"  C slower than A at lengths {comparisons['A']}; "
              f"than B at lengths {comparisons['B']}")
    print(f"Benchmark vector cases: {len(rows)//3}; "
          f"full histogram comparisons: {histogram_comparisons}; "
          f"histogram mismatches: {histogram_mismatches}; "
          f"conservation failures: {conservation_failures}; "
          f"entropy discrepancies >1e-12: {entropy_discrepancies}; "
          f"max entropy formula difference: {max_entropy_difference:.3g}")
    print(f"C slower than A: {slower_a}/48; C slower than B: {slower_b}/48")
    print("All benchmark comparisons passed.")


if __name__ == "__main__":
    run_benchmarks()
