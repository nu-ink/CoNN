# Experiment 06: Exact BF16 outer-product frequencies and empirical entropy

CONN-006-001 through CONN-006-008 ask whether correctly rounded BF16
outer-product frequencies can be recovered exactly from grouped inputs,
without constructing the matrix or visiting individual element pairs.
The mathematical hypothesis is the convolution identity below; its proof
is a counting argument. Runtime benefit is a separate empirical question.

## Representation and theorem

A raw BF16 encoding is an integer in `[0, 65535]`: bit 15 is sign `s`,
bits 14–7 encode exponent `E`, and bits 6–0 encode fraction `f`.
Finite nonzero values have `x = (-1)^s * a * 2^q`, where `a` is the
integer significand and `q` the scaling exponent:

| Encoding | Classification | `a` | `q` |
| --- | --- | --- | --- |
| `1 <= E <= 254` | normal | `128 + f` | `E - 134` |
| `E = 0, f != 0` | subnormal | `f` | `-133` |
| `E = 0, f = 0` | signed zero | `0` | `0` |
| `E = 255, f = 0` | infinity | `None` | `None` |
| `E = 255, f != 0` | NaN | `None` | `None` |

All classifications preserve the input sign. For `12.0 = 0x4140`,
`s = 0`, `E = 130`, `f = 64`, hence `a = 192`, `q = -4`,
and `12 = 192 * 2^-4`. Decomposition rejects invalid types, including
booleans, and out-of-range integers. Finite reconstruction accepts only
canonical decomposed tuples and preserves both zero encodings.

For finite nonzero `x = (-1)^s*a*2^q` and `y = (-1)^t*b*2^r`,
`xy = (-1)^(s XOR t)*(a*b)*2^(q+r)` exactly. Define:

```text
A[s,a][q] = number of inputs in u with components (s,a,q)
B[t,b][r] = number of inputs in v with components (t,b,r)
D[s,a,t,b][k] = sum_q A[s,a][q] * B[t,b][k-q]
C(z) = sum_(s,a,t,b) sum_k D[s,a,t,b][k]
       * I[round_bf16(s XOR t, a*b, k) == z] + C_exceptional(z)
sum_z C(z) = len(u) * len(v)
```

Here `I` is an indicator, `k = q+r`, and `z` is a raw output encoding.
Proof: each finite nonzero element pair belongs to exactly one pair of
sign/significand groups and exponent bins. Multiplying their counts
counts that Cartesian block exactly; sparse convolution gathers blocks
with the same exponent sum. Every such block has the same exact product
and deterministic rounded output. Summing the block counts into that
output therefore gives its exact frequency. The disjoint exceptional
cases complete the partition, proving conservation and the identity.

Rounding uses integer normalization and discarded-bit comparison for
round-to-nearest, ties-to-even. It includes gradual underflow, signed
zero, carry, and overflow. No binary32 rounding intermediate is used.
The independent reference instead multiplies `fractions.Fraction`
values and searches adjacent BF16 encodings, comparing exact midpoints.
A virtual successor `2^128` supplies the maximum-finite overflow midpoint.

`build_histogram` returns `groups` mapping `(sign,a)` to exponent Counters,
`zeros` and `infinities` as sign Counters, plus `nans` and `length`.
NaNs are aggregated without payloads. Left NaN pairs and right NaN with
non-NaN left pairs are disjoint. Remaining exceptional pairs use aggregated
category/sign counts: zero times infinity produces canonical `0x7FC0`;
infinity times nonzero produces signed infinity; zero times finite
produces signed zero. Applicable signs use XOR. All NaN results are
canonical, including signaling NaN inputs. Empty vectors give an empty
output Counter. Output counts are arbitrary-precision positive integers.

## Entropy and classroom example

For positive counts, `N = sum_z C(z)` and `p(z) = C(z)/N`:

```text
H = -sum_z p(z)*log2(p(z))
H = log2(N) - sum_z C(z)*log2(C(z))/N
```

Both functions use `math.log2` and `math.fsum`, reject negative or
noninteger frequencies, ignore zeros, and reject empty/zero-total inputs.
The histogram is exact; logarithms and probability evaluation use floating
point. Ordinary tests allow absolute error `1e-12` between formulas and
for the bound `0 <= H <= 16`. Very large or imbalanced counts can exceed
this floating-point accuracy regime.

The original example is `u = [2,2,4]`, `v = [2,4,4]`, encoded as
`[0x4000,0x4000,0x4080]` and `[0x4000,0x4080,0x4080]`.
Its outer product, shown only for explanation, is:

```text
4   8   8
4   8   8
8  16  16
```

Both groups have key `(0,128)`, with exponent histograms
`A = {-6:2,-5:1}`, `B = {-6:1,-5:2}`. Their convolution is
`D = {-12:2,-11:5,-10:2}`. All three implementations return
`{0x4080:2, 0x4100:5, 0x4180:2}`, totaling nine outputs;
`H = 1.4355205042826666` bits per output, to floating-point precision.

## Files and execution

| Task | File | Responsibility |
| --- | --- | --- |
| 001 | `bf16.py` | Preserved decomposition and finite reconstruction |
| 002 | `reference.py` | Rational multiplication, explicit and distinct-value baselines |
| 003 | `histogram.py` | Sign/significand groups and exceptional counts |
| 004 | `convolution.py` | Direct sparse integer convolution |
| 005 | `rounding.py` | Integer BF16 rounding |
| 006 | `reconstruction.py` | Main theorem and exceptional frequencies |
| 007 | `entropy.py` | Two entropy formulas |
| 008 | `benchmark.py` | Reproducible three-method timing/allocation comparison |
| All | `test_bf16.py` | Standard-library unittest validation |

Python 3.9 or later; standard library only. From this directory on Windows:

```powershell
..\.venv\Scripts\python.exe -B -m unittest -v test_bf16.py
..\.venv\Scripts\python.exe -B benchmark.py
```

On Linux, use `python3 -B -m unittest -v test_bf16.py` and
`python3 -B benchmark.py`. Local measurements use Python 3.11.1 on
Windows 10 (`Windows-10-10.0.26300-SP0`), seed `20261223`.

## Measured validation

All 18 unit tests passed, with zero final failures:

| Measurement | Actual result |
| --- | ---: |
| Exhaustive single-input encodings | 65,536 |
| Normal / subnormal / zero / infinity / NaN | 65,024 / 254 / 2 / 2 / 254 |
| Exact finite reconstruction and numerical checks, each | 65,280 |
| Finite nonzero decomposition checks | 65,278 |
| Exact finite production rounding checks | 65,280 |
| Independent halfway boundary checks, both signs | 42 |
| Randomized multiplication pairs | 10,000 |
| Known directed reference products, including reversed operands | 36 |
| Randomized three-method vector comparisons | 100 |
| Reference element pairs in those random vectors | 4,221 |
| Other three-method vector comparisons | 6 |
| Classification, reconstruction, numerical, product or histogram mismatches | 0 |
| Conservation, permutation, symmetry or entropy failures | 0 |

Single-input classification/numerical validation independently widens with
`struct.unpack(">f", struct.pack(">I", bits << 16))[0]`, uses `math.isnan`,
`math.isinf`, and threshold `2^-126`, and requires exact `math.ldexp`
equality. Signed zeros are checked separately. Multiplication and vectors
are sampled, not exhaustive over all 2^32 multiplication pairs.
Three new normal midpoint fixtures initially had incorrect numerators;
correcting their exact rational inputs preserved all intended expected
outputs. No production arithmetic defects were found in executed tests.

## Measured benchmark observations

All 48 cases (eight populations, lengths 8, 16, 32, 64, 128, 256 for
each vector) passed: 720 full histogram comparisons, zero mismatches,
zero conservation failures, and zero entropy discrepancies over `1e-12`.
The maximum observed entropy-formula difference was `8.88e-16`.
The console records dimensions, theoretical entry counts, distinct input
counts, occupied groups, output support, entropy, agreement, and each
method's median runtime and separate peak traced Python allocation.

A is explicit rational pairing, B distinct-value rational pairing, and C
grouped convolution. Each runtime is the median of three untraced runs,
after correctness runs warm the reference decoder cache. Allocation is
measured in another untimed run. Representative measured results at
`m = n = 256` (65,536 theoretical matrix entries):

| Population | A ms | B ms | C ms | A / B / C peak bytes |
| --- | ---: | ---: | ---: | ---: |
| Constant | 850.591 | 0.066 | 0.490 | 1,360 / 1,176 / 2,712 |
| Repeated | 853.920 | 0.295 | 0.516 | 2,000 / 1,976 / 4,104 |
| Shared significand | 958.201 | 370.603 | 5.210 | 19,832 / 29,552 / 62,096 |
| Random finite | 1,064.165 | 1,057.619 | 135.877 | 2,597,208 / 2,615,408 / 2,695,904 |
| Mixed signs | 865.086 | 0.618 | 0.588 | 2,472 / 2,768 / 5,600 |
| Sparse zeros | 637.005 | 0.256 | 0.301 | 1,552 / 1,592 / 4,176 |
| Subnormal-heavy | 877.543 | 315.242 | 63.791 | 1,328 / 12,152 / 86,968 |
| Exceptional mixture | 227.828 | 0.463 | 0.366 | 1,968 / 2,264 / 5,472 |

C was slower than B in 9/48 cases: constant inputs at every size,
repeated inputs at 128 and 256, and sparse-zero inputs at 256.
C was faster than A in all 48 measured cases. C's higher allocation
in these representative cases illustrates the cost of grouping and
temporary convolution Counters. Subnormal-only products underflow to
signed zeros; that population does not exercise varied output magnitudes.

## Complexity and limitations

Let `U,V` be distinct raw input counts, and `Q_g,R_h` occupied exponent
counts per finite group. Explicit pairing takes `O(m*n)` products;
distinct-value pairing takes `O(m+n+U*V)`. Grouped reconstruction builds
histograms in `O(m+n)` and performs sparse convolution work
`sum_(g,h) Q_g*R_h`, then rounds once per occupied exponent sum for that
group pair. This can have the same worst-case pair-count complexity as
distinct-value pairing. Memory includes input groups, output support, and
one temporary convolution at a time, without a complete matrix. Python
big-integer and rational arithmetic costs also depend on operand size.

The rational reference has additional overhead: timing differences do not
isolate the benefit of convolution. Benchmark medians are local observations,
not proof of an asymptotic speedup. Peak traced allocations exclude already
warmed reference decode-cache storage and are not process resident memory.

Exhaustive single-input validation establishes decomposition correctness
across its complete input space. The proof establishes the counting identity
under the stated rounding policy; finite sampled tests support the complete
implementation without proving every multiplication case. No NaN payload or
signaling-exception semantics, spatial matrix arrangement, scientific
novelty, or complete lossless neural-network compression claim is made.
Independent platform reproduction, broader multiplication validation, and
comparison with an optimized exact baseline remain future research;
no future algorithms are implemented here.
