# Experiment 05: matrix-only SVD reference baseline

CONN-005-002 implements a conventional, deterministic CPU `torch.float64` baseline.
It separates numerical rank, matrix reconstruction, linear-map functionality, and
bytes retained. It establishes neither mathematical novelty nor a universal minimum
information requirement. No neural network, optimizer, dataset, GPU, quantization,
learned reconstruction, or recursive cycle is used.

Use Python 3.11 from the repository root. No installation or dependency change is needed:

```powershell
$env:PYTHONDONTWRITEBYTECODE = '1'
.\.venv\Scripts\python.exe -B -m pytest conn_experiment_05/tests -v -p no:cacheprovider
.\.venv\Scripts\python.exe -B -m pytest conn_experiment_01/tests/test_gates.py conn_experiment_01/tests/test_schedules.py -v -p no:cacheprovider
.\.venv\Scripts\python.exe -B -m conn_experiment_05.experiments.run_svd_baseline --config conn_experiment_05/config/baseline.yaml
```

Each invocation creates a unique local run under `results/`. The output root can be
changed explicitly with `--output-root`. Existing runs are never reused or overwritten.
Run artifacts are ignored by Git; preserve them separately for independent verification.
An interrupted run remains present without a valid complete checksum manifest.

## Architecture and boundaries

- `core/svd_codec.py`: input/state validation, compact encoding, decoding, explicit binary format.
- `core/metrics.py`: evaluator-only structural, numerical, and functional measurements.
- `core/information_budget.py`: payload, metadata, and serialization accounting.
- `core/fixtures.py`: analytical matrices and evaluator-only input populations.
- `experiments/run_svd_baseline.py`: validated configuration, orchestration, controls,
  provenance, tables, threshold summaries, plots, and artifact verification.
- `tests/`: analytical and negative controls, retained-state independence, serialization,
  and repeated-run verification.

The top-level `conn_experiment_05/` follows this task's explicit requested layout.
It is independent of the older `experiments/experiment_04/` package. No historical
imports, `sys.path` modifications, migrations, root dependency changes, or future
repository-wide architecture are introduced. A test-local `conftest.py` is added to
bound numerical testing to one CPU thread and restore the prior setting afterward.

The core imports only the standard library and existing PyTorch. The runner also uses
existing PyYAML and Matplotlib; NumPy is recorded as an installed PyTorch/plotting
environment dependency. It does not use the unavailable `psutil` package.

## Reading the results

Read each run's `report.md`, `validation.json`, `summary.json`, and CSV files. Empty
CSV fields correspond to undefined quantities (`null` in JSON), not failed measurements
silently replaced with successful values. Empty direction populations are marked explicitly.
`threshold_summary.csv` distinguishes exhaustive rank enumeration from sampled ranks,
and identifies populations that themselves change with rank.

CONN-005-002-A adds functional/threshold measurement schema 2 and frozen numerical
stability policy 1. Positive references at or below the scale-aware tolerance keep
their raw ratios but have undefined validated ratios and are excluded from relative
thresholds. Exact zero references also have undefined relative ratios, including exact
absolute recovery. All absolute measurements remain available. Legacy artifacts are
read under schema 1 without being rewritten. The codec, fixtures, matrix-level metrics,
and information accounting retain their original behavior.

The runner now writes `stability_breakdowns.json` and a sixth figure,
`reference_norm_vs_relative_error.png`, preserving the five original figure types.
Breakdowns reconcile every observation by family, shape, rank, population and status.

Compare runs without modifying either input:

```powershell
.\.venv\Scripts\python.exe -B -m conn_experiment_05.experiments.compare_runs --run-a <first-run> --run-b <second-run> --output <new-comparison-directory>
```

Exit statuses: 0 passed; 1 failed validation; 2 incomplete due to nonidentical corrected
SVD-derived input populations. Output must be new and outside both input run directories.
Legacy comparisons explicitly disclose missing input fingerprints and reference norms.
Byte equality is reported separately from tolerance-based numerical agreement.

Full SVD factors can expand storage. Rank-zero retention still incurs metadata and framing.
Rank percentage is not information percentage. Basis-input error and Frobenius error
are mathematically linked; spectral error and worst-case unit-input error are identical.

See [mathematics](docs/mathematical_foundation.md), [retained-state contract](docs/retained_state_contract.md),
and [experimental protocol](docs/experimental_protocol.md). Independent Ubuntu execution
is required before scientific closure; local determinism is not external reproduction.
See also the [stability policy review](docs/relative_error_stability.md) and
[cross-platform validation/handoff](docs/cross_platform_validation.md).
