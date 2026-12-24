"""Controlled four-method runtime, allocation, and rounding-call comparison."""

from collections import Counter
import importlib.util
import json
from pathlib import Path
import platform
import random
import statistics
import subprocess
import sys
import time
import tracemalloc

from methods import METHODS, EXPERIMENT_06, instrument_case
from entropy import empirical_entropy, count_based_entropy


SEED = 20261223
REPETITIONS = 5
POPULATIONS = ("constant", "repeated", "shared-significand", "random-finite",
               "mixed-signs", "sparse-zero", "subnormal-heavy", "exceptional")

# Use a unique module name rather than importing this file as "benchmark".
spec = importlib.util.spec_from_file_location("conn06_benchmark", EXPERIMENT_06 / "benchmark.py")
original_benchmark = importlib.util.module_from_spec(spec)
spec.loader.exec_module(original_benchmark)


def environment():
    root = Path(__file__).resolve().parent.parent
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, text=True).strip()
    print("Experiment 06 source commit:", git("rev-parse", "origin/feature/conn-006-001-bf16-decomposition"))
    print("Experiment 07 starting/current commit:", git("rev-parse", "HEAD"))
    print("Branch:", git("branch", "--show-current"))
    print("Working status (Experiment 07 is uncommitted):", git("status", "--short"))
    print("Python:", sys.version.replace("\n", " "))
    print("Executable:", sys.executable)
    print("Architecture:", platform.machine(), "/", platform.processor())
    if sys.platform == "win32":
        command = ("Get-CimInstance Win32_OperatingSystem | "
                   "Select-Object Caption,Version,BuildNumber,OSArchitecture | ConvertTo-Json -Compress")
        result = subprocess.run(["powershell.exe", "-NoProfile", "-Command", command],
                                capture_output=True, text=True)
        if result.returncode:
            raise RuntimeError("Cannot verify actual Windows caption/build: " + result.stderr)
        print("Verified OS:", json.loads(result.stdout))
    else:
        print("OS:", platform.platform())
    print(f"Seed={SEED}; repetitions={REPETITIONS}; perf_counter_ns; inclusive quartiles.")
    print("Peak traced Python allocations are measured separately; reference decode cache is warm.")
    print("A=rational reference; B=controlled distinct pairing; C=grouped; D=canonical grouped.")


def _number(value):
    return "N/A" if value is None else f"{value:.3f}"


def run_benchmarks():
    environment()
    rng = random.Random(SEED)
    rows = []
    executions = Counter()
    comparisons = histogram_mismatches = conservation_failures = 0
    entropy_discrepancies = 0
    max_entropy_difference = 0.0
    actual_calls, predicted_calls = Counter(), Counter()

    def verify(histogram, expected, total):
        nonlocal comparisons, histogram_mismatches, conservation_failures
        nonlocal entropy_discrepancies, max_entropy_difference
        comparisons += 1
        mismatch = dict(histogram) != dict(expected)
        bad_count = sum(histogram.values()) != total
        histogram_mismatches += mismatch
        conservation_failures += bad_count
        if mismatch or bad_count:
            raise AssertionError("histogram mismatch or failed count conservation")
        if not all(type(n) is int and n > 0 for n in histogram.values()):
            raise AssertionError("nonpositive or noninteger frequency")
        difference = abs(empirical_entropy(histogram) - count_based_entropy(histogram))
        max_entropy_difference = max(max_entropy_difference, difference)
        entropy_discrepancies += difference > 1e-12
        if difference > 1e-12:
            raise AssertionError("entropy formula disagreement")

    for kind in POPULATIONS:
        for length in original_benchmark.LENGTHS:
            u, v = original_benchmark.make_case(kind, length, rng)
            total = len(u) * len(v)
            expected = METHODS["A"](u, v)
            executions["A"] += 1
            if sum(expected.values()) != total:
                raise AssertionError("reference conservation failed")
            for name in ("B", "C", "D"):
                verify(METHODS[name](u, v), expected, total)
                executions[name] += 1
            names = list(METHODS)
            for name in names:
                verify(METHODS[name](u, v), expected, total)
                executions[name] += 1
            timings = {name: [] for name in names}
            for repetition in range(REPETITIONS):
                offset = (len(rows) + repetition) % len(names)
                order = names[offset:] + names[:offset]
                for name in order:
                    start = time.perf_counter_ns()
                    histogram = METHODS[name](u, v)
                    elapsed = time.perf_counter_ns() - start
                    timings[name].append(elapsed / 1e6)
                    executions[name] += 1
                    verify(histogram, expected, total)
            peaks = {}
            for name in names:
                tracemalloc.start()
                try:
                    histogram = METHODS[name](u, v)
                    _, peaks[name] = tracemalloc.get_traced_memory()
                finally:
                    tracemalloc.stop()
                executions[name] += 1
                verify(histogram, expected, total)
            metrics = instrument_case(u, v)
            for name, histogram in metrics.pop("outputs").items():
                executions[name] += 1
                verify(histogram, expected, total)
            actual_calls.update(metrics["actual_calls"])
            predicted_calls.update(metrics["predicted_calls"])
            measured = {}
            for name, values in timings.items():
                q1, _, q3 = statistics.quantiles(values, n=4, method="inclusive")
                measured[name] = {"min": min(values), "median": statistics.median(values),
                                  "max": max(values), "q1": q1, "q3": q3,
                                  "iqr": q3 - q1, "peak": peaks[name]}
            medians = {name: measured[name]["median"] for name in names}
            speedups = {"C_over_B": medians["B"] / medians["C"],
                        "D_over_B": medians["B"] / medians["D"],
                        "D_over_C": medians["C"] / medians["D"]}
            row = {"population": kind, "length": length, "metrics": metrics,
                   "measured": measured, "speedups": speedups}
            rows.append(row)
            print(f"\n{kind} {length}x{length}: entries={total} "
                  f"d_u={metrics['d_u']} d_v={metrics['d_v']} "
                  f"P={metrics['P']} K={metrics['K']} K_canonical={metrics['K_canonical']} "
                  f"Z_f={metrics['Z_f']} outputs={len(expected)} "
                  f"H={empirical_entropy(expected):.9f}")
            print("R_C=" + _number(metrics["R_C"]) + " R_D=" + _number(metrics["R_D"]) +
                  " R_improvement=" + _number(metrics["R_improvement"]) +
                  f" calls actual={metrics['actual_calls']} predicted={metrics['predicted_calls']}")
            print("Method    min_ms median_ms    max_ms     Q1_ms     Q3_ms    IQR_ms peak_bytes")
            for name, values in measured.items():
                print(f"{name:>6} {values['min']:9.3f} {values['median']:9.3f} "
                      f"{values['max']:9.3f} {values['q1']:9.3f} {values['q3']:9.3f} "
                      f"{values['iqr']:9.3f} {values['peak']:10}")
            print("Speedups (>1 is improvement):", {key: round(value, 4) for key, value in speedups.items()},
                  flush=True)

    print("\n256 x 256 SUMMARY: times in ms; C/B=B_time/C_time; D/B=B_time/D_time; D/C=C_time/D_time")
    print("Population                 A         B         C         D       P       K      Kcan "
          "     R_C      R_D      C/B      D/B      D/C")
    for row in rows:
        if row["length"] != 256:
            continue
        m, t, s = row["metrics"], row["measured"], row["speedups"]
        print(f"{row['population']:<20} " + " ".join(f"{t[name]['median']:9.3f}" for name in METHODS) +
              f" {m['P']:7} {m['K']:7} {m['K_canonical']:9} "
              f"{_number(m['R_C']):>8} {_number(m['R_D']):>8} "
              f"{s['C_over_B']:8.3f} {s['D_over_B']:8.3f} {s['D_over_C']:8.3f}")
    winners, ties = Counter(), []
    fewer_no_faster = {"C_vs_B": [], "D_vs_C": [], "D_vs_B": []}
    memory_increase = []
    for row in rows:
        label = f"{row['population']}/{row['length']}"
        t, m = row["measured"], row["metrics"]
        best = min(t[name]["median"] for name in ("B", "C", "D"))
        fastest = [name for name in ("B", "C", "D") if t[name]["median"] == best]
        if len(fastest) > 1:
            ties.append(label)
        else:
            winners[fastest[0]] += 1
        for key, smaller, larger, small_count, large_count in (
                ("C_vs_B", "C", "B", m["K"], m["P"]),
                ("D_vs_C", "D", "C", m["K_canonical"], m["K"]),
                ("D_vs_B", "D", "B", m["K_canonical"], m["P"])):
            if small_count < large_count and t[smaller]["median"] >= t[larger]["median"]:
                fewer_no_faster[key].append(label)
        if t["D"]["peak"] > t["C"]["peak"]:
            memory_increase.append(label)
    for name in ("B", "C", "D"):
        labels = [f"{r['population']}/{r['length']}" for r in rows
                  if r["measured"][name]["median"] == min(r["measured"][n]["median"] for n in ("B", "C", "D"))]
        print(f"{name} fastest cases ({winners[name]} unique wins): {labels}")
    print("Identical measured medians among B/C/D:", ties)
    print("Fewer rounding calls without faster runtime:", fewer_no_faster)
    print(f"D allocation higher than C ({len(memory_increase)}/{len(rows)}):", memory_increase)
    print("Actual production rounding calls:", dict(actual_calls), "predicted:", dict(predicted_calls))
    print(f"Cases={len(rows)}; executions={sum(executions.values())} {dict(executions)}; "
          f"full histogram comparisons={comparisons}; histogram mismatches={histogram_mismatches}; "
          f"conservation failures={conservation_failures}; entropy discrepancies={entropy_discrepancies}; "
          f"max entropy difference={max_entropy_difference:.3g}")
    print("Per case: 1 ground truth + 3 initial checks + 4 warmups + 20 timed + "
          "4 allocation + 3 instrumented = 35 method executions; 34 histogram comparisons.")
    print("Instrumentation also derives sumsets/canonical keys separately; those are not method executions.")
    print("All controlled benchmark assertions passed.")
    return rows


if __name__ == "__main__":
    run_benchmarks()
