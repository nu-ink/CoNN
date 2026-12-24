# CONN-005-002 execution protocol

The baseline specifies a deterministic analytical study; it is not an independently
timestamped preregistration. Python 3.11, CPU float64, one intra-operation Torch thread,
and deterministic algorithms are required. Prior Torch thread/determinism settings are
restored after execution. Inter-operation threads are recorded without global alteration.
Configuration seed 42 is recorded only; no RNG is used by fixtures or decoder.
CONN-005-002-A retains the experiment identity and numerical baseline but adds explicit
functional/threshold measurement schema 2 and numerical stability policy 1. Legacy
runs without the schema field are read as schema 1 only with the recognized legacy
table contract. No old configuration or result is rewritten.

## Fixture population

| ID | Construction |
| --- | --- |
| M01 | All-zero matrix |
| M02 | Square identity |
| M03 | Dense DCT-basis outer product, singular value 4 |
| M04 | Dense DCT-basis rank at most 2, singular values 4,2 |
| M05 | Rectangular diagonal embedding of p,p-1,...,1 |
| M06 | Diagonal spectrum 1,1/2,1/4,... |
| M07 | Diagonal spectrum 1,1/2,1/3,... |
| M08 | Diagonal repeated pairs 4,4,2,2,4/3,4/3,... |
| M09 | Rectangular dense DCT left/right bases with spectrum p,...,1 |
| M10 | Diagonal log-spaced spectrum from 1 to 1e-14 |
| M11 | Dense DCT-basis rank at most 3, singular values 4,2,4/3 |
| M12A/B | Fixed 2x2 collision pair diag(4,1), diag(4,2) |

DCT columns are deterministic orthonormal trigonometric constructions, subject to
float64 roundoff. They supply dense fixtures without randomness. Square and rectangular
shapes are specified in baseline.yaml; only compatible families are applied. M12A/B
is one fixture family with two variants. Numerical rank can differ from intended
algebraic rank for tiny components in M06/M10.

## Retained ranks and evaluation populations

For p<=8, evaluate every k from zero through p. Otherwise map fractions f to
floor(p*f+0.5), round half up, deduplicate, and sort. Endpoints zero/full are required.
This makes small controls exhaustive and larger curves sampled.

Evaluate independently: standard basis, normalized ones, normalized alternating signs,
retained right singular directions, nonretained reduced right singular directions,
and the predefined span of the first max(1,floor(n/4)) coordinate vectors. With n>m,
the reduced decomposition does not include every right-null-space direction; the
standard basis still spans the complete input space. No probe is passed to decode.

Rank-derived populations change with k and have no samples at an empty endpoint.
Threshold summaries label them diagnostic rather than minima for a fixed population.
For fixed populations, choose the least total representation bytes among observed
ranks meeting the aggregate relative functional tolerance. Distinguish exhaustive
rank enumeration from sampled-rank minima; neither is a universal encoding minimum.
Near-zero source outputs can make relative errors sensitive. Schema 2 records the
reference norm and tolerance directly, preserves raw ratios, and excludes zero/near-zero
and empty populations from relative decisions. No eligible rows means
`no_eligible_measurements`, no minimum, and `threshold_met=false`; eligible failures
are `not_met`. Eligible successes are `met`. Exact absolute recovery remains separate.

## Mandatory controls and validation

- A: diag(4,2,1), all four ranks. Expected Frobenius errors sqrt(21),sqrt(5),1,0;
  spectral errors 4,2,1,0; energy fractions 0,16/21,20/21,1.
- B: diag(10,1), rank one. Errors on e1/e2 are 0/1; original/recovered ranks 2/1.
- C: M12 pair, same collapsed operator and one explicitly shared state. Artificial
  full rank diag(4,99) does not recover either original.
- D: full SVD of a 3x3 matrix stores 21 float64 scalars, exceeding the original nine.

Each observed rank is checked against Frobenius and spectral tail identities with
the declared dimension/magnitude-scaled tolerance. Each case checks monotonic theoretical
Frobenius truncation error. A failed control or identity raises an exception; it does
not produce a successful completion report. Full-retention measured error is not
rounded to theoretical zero.

## Artifacts and lineage

Each invocation creates a UTC timestamp plus UUID run directory. It contains the
unchanged input config, manifest, four CSV tables, validation, summary, report,
checksum manifest, `stability_breakdowns.json`, and six PNG figures when plots are enabled. CSV/JSON/Markdown
outputs are mandatory; plots can be disabled only for small verification runs.

The manifest records branch/commit and full working-tree status, hashes of new source,
tests/docs/config, Python executable/version, library versions, OS/CPU/backend,
Torch settings, fixture IDs, and exact configuration hash. It references checksums.sha256,
which hashes every other run file, including the manifest. The checksum file excludes
itself, preventing circular dependencies. `verify_artifacts` checks hashes and complete
coverage. Checksums identify bytes, not external authorship or freeze time.

Figures show one representative per family (32x32 when available, otherwise the
first case in lexical order), with all case identities recorded in the manifest.
Complete tables retain every case. Family colors are consistent across plots.
Symlog error axes use a linear region of 1e-14 and preserve zeros; undefined quantities
are omitted and negative storage savings remain visible. Plots are explanatory subsets,
not pooled estimates or independent statistical evidence.
The two functional baseline plots show eligible ratios only and say so in their titles.
The additional stability figure displays all positive-reference raw ratios, distinguishing
near-zero exclusions, plus counts for exact zeros and empty populations. Raw unfavorable
values are preserved in tables and the diagnostic plot.

The manifest additionally records policy/schema versions, formula, safety factor,
epsilon, and environment thread settings. Ten new numerical controls cover zero and
near-zero references, small/large scales, the seven reported null-space cases, adjacent
representable boundary values, genuine weak signals, fixed versus SVD probes, and
49 operator/input scale pairs. See [policy freeze](relative_error_stability.md).

## Independent verification

On Ubuntu, use a separately documented Python 3.11 CPU environment with available
Torch/PyYAML/Matplotlib. Record actual versions/builds; do not silently upgrade historical
environments. From the repository root run:

```bash
PYTHONDONTWRITEBYTECODE=1 python -B -m pytest conn_experiment_05/tests -v -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 python -B -m pytest conn_experiment_01/tests/test_gates.py conn_experiment_01/tests/test_schedules.py -v -p no:cacheprovider
PYTHONDONTWRITEBYTECODE=1 python -B -m conn_experiment_05.experiments.run_svd_baseline --config conn_experiment_05/config/baseline.yaml
```

Verify artifact hashes independently. Compare keyed numerical/functional tables with
the declared roundoff allowances, handling rank-threshold boundaries and repeated-SVD
subspaces explicitly. Do not require identical factor bytes, plots, timestamps, or
environment manifests across systems. Investigate discrepancies; do not relax tolerances
solely to obtain passes. Fresh local repeated runs test repeatability, not Ubuntu
reproduction. No population inference or uncertainty interval is justified by these
fixed fixtures. Training, recursive cycles, quantization, and custom recovery are out of scope.

Corrected Ubuntu execution is pending until new evidence exists. The user's original
Ubuntu evidence is context, not execution performed by this correction task. Follow
the [exact handoff and comparison procedure](cross_platform_validation.md). Do not use
an unexplained large relative delta on a near-zero denominator as a reproduction failure,
and do not silently treat different SVD-derived probe arrays as the same population.
