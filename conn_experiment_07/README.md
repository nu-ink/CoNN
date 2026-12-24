# Experiment 07: Controlled arithmetic and canonical product evaluation

CONN-007 asks how much of Experiment 06's observed performance comes from
convolution rather than arithmetic implementation, and whether globally
merging equivalent exact products before rounding pays for its extra work.

Experiment 06 source and Experiment 07 starting commit:
`f00240e79ff494996dd8fb745420ea31d3a0e7a1`. Experiment 06 was validated
(18/18 tests), committed as exactly its ten requested files, pushed without
force, and verified synchronized before this branch was created.
Branch: `feature/conn-007-controlled-arithmetic`. All Experiment 07 code
was uncommitted during measurement. Experiments 01–06 are unchanged.

## Source review and controlled methods

Actual Experiment 06 source shows A explicitly pairs elements using
`reference_multiply`, and B pairs distinct raw words using that same exact
`Fraction` product and BF16-encoding bisection. C groups exponents and uses
integer `round_bf16`. Thus the old B/C comparison confounded arithmetic
with grouping. The old 720 histogram checks were
`48 cases * 3 methods * (1 initial + 3 timed + 1 allocation)`; each case
also had a separate reference execution not counted among those checks.
Its populations and sizes are reproducible by reusing `make_case`, the
original length tuple, population order, and seed `20261223`.

| Method | Experiment 07 implementation |
| --- | --- |
| A | Unchanged Experiment 06 independent rational reference |
| B | Counter of distinct input words, decomposition per distinct word, integer product and production rounding |
| C | Unchanged Experiment 06 grouped exponent convolution reconstruction |
| D | Same grouped convolution, followed by global canonical-product consolidation and one rounding per key |

B/C/D use the same imported Experiment 06 decomposition and rounding
semantics: nearest, ties-to-even, gradual underflow, signed zeros and
infinities, and canonical NaN `0x7FC0`. NaN inputs and zero-times-infinity
produce canonical NaN. B and D share a small aggregated category/sign
exception helper; C retains its original implementation with identical
conventions. Exceptional input pairs are partitioned and counted once.
There are no persistent B/C/D caches or precomputed intermediates supplied
to timed calls; each call includes its complete preprocessing.

`methods.py` appends the sibling Experiment 06 path derived from `__file__`
for its existing flat imports. The benchmark loads the old `benchmark.py`
as `conn06_benchmark` using `importlib`, avoiding the filename collision.
No existing BF16 arithmetic implementation is copied or changed.

## Identities and rounding-call bound

For finite nonzero inputs, `x = (-1)^s*a*2^q`, `y = (-1)^t*b*2^r`, hence
`xy = (-1)^sigma*p*2^k` with `sigma = s XOR t`, `p = a*b > 0`, `k = q+r`.
Writing `p = odd * 2^r2` gives the canonical key
`(sigma, p >> r2, k+r2)`, where `r2 = (p & -p).bit_length()-1`.
Factoring powers of two preserves the exact value, yields an odd positive
significand, and is idempotent. Uniqueness follows because two distinct
odd positive integers cannot differ by a nontrivial power of two.
Zero, infinity, and NaN are excluded from canonicalization.

The existing production rounding routine accepts integer magnitudes and
scaling exponents without requiring the original eight-bit significand
form. Its leading-bit normalization supports the odd canonical form
unchanged. Exact rational identities, sampled reference products, and
boundary tests check that normalization preserves rounding.

Let `d_u,d_v` be distinct finite nonzero input-word counts, `P = d_u*d_v`.
For finite sign/significand groups `i,j`, let `E_i,F_j` be their occupied
exponent sets, and define their sumset `E_i+F_j = {q+r}`. Then:

```text
K = sum_(i,j) |E_i+F_j|
K_canonical = number of distinct signed canonical exact product keys
Z_f = number of rounded output words arising from finite nonzero inputs
Z_f <= K_canonical <= K <= P
R_C = P/K; R_D = P/K_canonical; R_improvement = K/K_canonical
```

A rounding map cannot increase the number of distinct canonical keys,
proving the first bound. Canonicalization maps the K occupied group/sum
states to keys, proving the second. Each sumset has at most
`|E_i|*|F_j|` members; summing this bound equals `d_u*d_v`, proving the
third. `Z_f` can include underflow zeros or overflow infinities, but excludes
exceptional-input contributions. Zero denominators are reported as N/A.
Predicted finite-product rounding calls are B=P, C=K, D=K_canonical.
Separate instrumented calls temporarily wrap the real imported rounding
bindings; context managers restore them. Neither timing nor memory runs
contain this instrumentation.

The classroom example `[2,2,4]` times `[2,4,4]` gives frequencies
`{0x4080:2, 0x4100:5, 0x4180:2}`, entropy approximately
`1.4355205042826666`, and `(P,K,K_canonical,Z_f) = (4,3,3,3)`.
For one shared significand and 128 consecutive valid exponents per vector,
`P=16384`, `K=K_canonical=255`, a 64.250980392 rounding-call reduction.
That count ratio is not a guaranteed runtime speedup.

## Execution and environment

Only Python 3.9+ and the standard library are required. Files are
`methods.py`, `benchmark.py`, `test_methods.py`, and this README.
From `conn_experiment_07` on Windows:

```powershell
..\.venv\Scripts\python.exe -B -m unittest -v test_methods.py
..\.venv\Scripts\python.exe -B benchmark.py
```

On Linux use `python3 -B -m unittest -v test_methods.py` and
`python3 -B benchmark.py`. Afterward, from `conn_experiment_06`, rerun
`..\.venv\Scripts\python.exe -B -m unittest -v test_bf16.py`.
The benchmark verifies the Windows caption with PowerShell CIM; restrictive
execution environments must permit this read-only query.

Measured environment: Python 3.11.1, MSC v.1934, 64-bit AMD64;
`C:\Users\ghost\Desktop\conn_experiment\.venv\Scripts\python.exe`.
PowerShell `Get-CimInstance Win32_OperatingSystem` verified **Microsoft
Windows 11 Pro**, version `10.0.26300`, build `26300`, 64-bit. Processor:
Intel Core i9-10900KF @ 3.70 GHz; Intel64 Family 6 Model 165 Stepping 5.
The Windows internal major version must not be read as the product name.

The benchmark reuses all 48 Experiment 06 vector cases. Generation is
outside timing. One correctness/reference phase precedes one warmup per
method and five timed repetitions, with rotating order per repetition and
case. It uses `perf_counter_ns`, reports min/median/max and inclusive
`statistics.quantiles` Q1/Q3/IQR in milliseconds, and verifies every returned
histogram outside the timer. Independent `tracemalloc` runs measure peak
Python allocations. Printing, validation, instrumentation, and input
generation are excluded from timing. All method-specific preprocessing
and output construction are included. A's existing rational decode cache
is warm; B/C/D have no persistent caches. Traced peaks exclude already
resident reference-cache storage and are not process resident memory.

Per benchmark case: one A ground truth, three B/C/D initial checks,
four warmups, twenty timed calls, four allocation calls, and three
instrumented calls: 35 method executions and 34 full histogram comparisons.
The independent ground truth is not compared with itself. Pure metric
construction inside instrumentation is separate from these executions.

## Unit validation

All 12 Experiment 07 tests passed. They completed 10,000 sampled finite
nonzero product canonicalizations with zero mismatches, 42 rational
rounding boundary checks, and 110 four-method vector cases, including
100 randomized cases. Exact identity, idempotence, both signs, empty
inputs, exceptional inputs, underflow, overflow, carry, permutation,
symmetry, conservation, and rounding-call bounds passed.
The 428 unit entropy checks had maximum formula difference `8.88e-16`
against absolute tolerance `1e-12`. Actual and predicted instrumented
B/C/D call totals matched: `18,283 / 2,153 / 2,137`.

## Controlled benchmark results

All 48 cases passed, with 1,680 method executions (A:384; B/C/D:432 each)
and 1,632 full dictionary comparisons. There were zero histogram,
conservation, or entropy discrepancies above tolerance; maximum observed
entropy-formula difference was `8.88e-16`. All inequalities held, and actual
rounding calls equaled predictions in every case. Aggregate instrumented
B/C/D calls were `164,461 / 128,471 / 107,516`.

At 256 x 256, the measured medians below are milliseconds.
Speedups are explicitly **B-time/C-time**, **B-time/D-time**, and
**C-time/D-time**; values greater than one mean improvement by C or D.

| Population | A ms | B ms | C ms | D ms | P | K | K_canonical | R_C | R_D | C over B | D over B | D over C |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Constant | 846.754 | 0.089 | 0.490 | 0.490 | 1 | 1 | 1 | 1.000 | 1.000 | 0.182 | 0.182 | 1.000 |
| Repeated | 838.910 | 0.115 | 0.517 | 0.521 | 16 | 12 | 9 | 1.333 | 1.778 | 0.222 | 0.220 | 0.993 |
| Shared significand | 933.190 | 23.424 | 5.222 | 5.571 | 24,138 | 505 | 505 | 47.798 | 47.798 | 4.486 | 4.204 | 0.937 |
| Random finite | 1,012.852 | 72.415 | 137.080 | 193.729 | 65,280 | 65,185 | 64,702 | 1.001 | 1.009 | 0.528 | 0.374 | 0.708 |
| Mixed signs | 851.618 | 0.157 | 0.592 | 0.586 | 36 | 32 | 12 | 1.125 | 3.000 | 0.264 | 0.267 | 1.011 |
| Sparse zeros | 622.704 | 0.117 | 0.309 | 0.303 | 4 | 4 | 3 | 1.000 | 1.333 | 0.377 | 0.385 | 1.021 |
| Subnormal-heavy | 870.012 | 22.593 | 66.121 | 70.224 | 23,373 | 23,373 | 8,447 | 1.000 | 2.767 | 0.342 | 0.322 | 0.942 |
| Exceptional | 226.521 | 0.146 | 0.374 | 0.384 | 9 | 9 | 6 | 1.000 | 1.500 | 0.391 | 0.381 | 0.974 |

Timing spread and allocation for those same 256 x 256 cases:

| Population | A/B/C/D IQR, ms | A/B/C/D peak Python bytes |
| --- | --- | --- |
| Constant | 11.449 / 0.014 / 0.011 / 0.009 | 1,360 / 1,288 / 2,712 / 2,504 |
| Repeated | 3.388 / 0.002 / 0.011 / 0.004 | 2,000 / 2,216 / 4,104 / 4,152 |
| Shared significand | 5.715 / 0.168 / 0.024 / 0.060 | 19,832 / 27,760 / 62,096 / 76,176 |
| Random finite | 7.711 / 0.358 / 0.980 / 2.607 | 2,597,208 / 2,609,744 / 2,695,904 / 12,433,160 |
| Mixed signs | 11.110 / 0.015 / 0.003 / 0.008 | 2,472 / 2,880 / 5,600 / 6,056 |
| Sparse zeros | 2.114 / 0.003 / 0.012 / 0.001 | 1,552 / 1,800 / 4,176 / 4,032 |
| Subnormal-heavy | 10.301 / 0.409 / 2.577 / 0.468 | 1,328 / 8,584 / 86,968 / 1,285,976 |
| Exceptional | 0.255 / 0.005 / 0.004 / 0.005 | 1,968 / 2,472 / 5,472 / 5,872 |

The console additionally records min/max/Q1/Q3 for every method and case.
For example, random-finite 256 x 256 min–max ranges were A 1008.003–1023.890,
B 72.121–73.024, C 135.774–139.759, D 190.824–208.721 ms.

B was uniquely fastest in 44 cases. C was uniquely fastest for shared
significands at lengths 32, 64, 128, and 256. D won none, and there were
no ties for the fastest measured median. Display rounding can make
different medians look identical. D reduced calls relative to C in 28
cases, but 23 of those showed no runtime benefit. The five small observed
benefits were mixed signs at 16/64/256 and sparse zeros at 128/256; none
made D faster than B. D's peak allocation exceeded C's in 32/48 cases:
repeated at 64/128/256; shared significands at 16–256; all random-finite,
mixed-sign and subnormal-heavy sizes; sparse zeros at 8; and exceptional
mixtures at 16–256.

Controlled arithmetic materially changes the Experiment 06 interpretation:
its rational distinct-value baseline overstated the broad benefit of
grouping. Here B beats C on random finite values and most other populations.
The larger shared-significand cases still show a grouping benefit after
controlling arithmetic (4.486x for C over B at 256), so both arithmetic
implementation and input structure matter. Canonical consolidation did
not offset its costs sufficiently to win any tested case. Even the
subnormal-heavy reduction from 23,373 to 8,447 calls left D slower than C
and much slower than B. All products in that population underflow to
signed zero, a limitation of its output diversity.

No implementation defect was discovered in the executed Experiment 07
validation. The original 18 Experiment 06 tests were rerun afterward to
check preservation; final repository checks cover all tracked files.

## Interpretation and limitations

Exact canonicalization and the call-count inequalities are mathematical
identities and derived bounds. Runtime, spread, and allocation are local
experimental observations. A's rational runtime is a correctness baseline,
not the primary evidence of a grouping advantage. The competitive comparison
is B/C/D with identical arithmetic. Distinct counting/decomposition and
per-element grouping have inherent preprocessing differences; their costs
are included. D also incurs global key normalization, hashing, and storage.

Sparse convolution still visits occupied exponent pairs and can have the
same worst-case pair-count complexity as distinct-value pairing. D adds
storage proportional to its distinct canonical keys. Fewer rounding calls
do not guarantee faster execution or lower allocation. Five repetitions
do not establish statistical significance. Multiplication validation is
sampled, not exhaustive over all 2^32 pairs; no cross-platform reproduction
was performed. Histogram counts are exact; entropy logarithms use floating
point. Gradual underflow semantics may differ from hardware configured to
flush subnormals to zero.

No scientific originality, universal superiority, asymptotic acceleration,
guaranteed memory saving, or successful neural-network compression is
established. Open questions include which input structures offset grouping
and normalization overhead, and whether results hold with optimized exact
baselines, other platforms, and larger repeated measurements.
