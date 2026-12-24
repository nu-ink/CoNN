# CONN-005-002-A cross-platform validation and handoff

## Comparison policy

`python -m conn_experiment_05.experiments.compare_runs --run-a A --run-b B --output NEW`
opens source runs read-only. It validates full checksum coverage and required artifacts,
strict JSON/CSV finite values, configuration identity, measurement schema, row identities,
duplicate/missing/unexpected rows, summary/identity counts, and threshold recomputation.
Outputs are comparison_summary.json, comparison_report.md, measurement_differences.csv,
classification_differences.csv, threshold_differences.csv, and checksums.sha256.
Existing output directories and outputs within a source run are refused.

Keys are (case_id,retained_rank) for matrix/budget records,
(case_id,retained_rank,population) for functional records, and
(case_id,population,relative_error_threshold) for thresholds. Row position is irrelevant.
Discrete identities, dimensions, ranks, budgets, and comparable threshold decisions
are exact comparisons. Corrected source hash maps must match; commit differences are
reported and matching source hashes can substantiate an uncommitted Windows execution.
During schema migration, immutable codec, fixture, and information-budget source hashes
must still match. Mutable source differences remain listed, not concealed.

Matrix absolute differences use the larger recorded original validation allowance;
relative/energy differences use 64*eps64*max(m,n), without changing baseline identity
test tolerances. Functional absolute and reference-norm comparison allowances are the
matrix allowance times ||X||F (legacy unit-column populations use sqrt(input_count)).
Eligible relative differences propagate that absolute allowance through the smaller
measured positive reference denominator, plus the same dimension-scaled relative margin.
This can be permissive for poorly conditioned ratios close to eligibility; the actual
delta and tolerance are recorded. It is not a new recovery acceptance threshold.

Near-zero raw ratios remain diagnostic differences and do not fail eligible-relative
comparison. Classification differences between corrected runs require investigation,
including boundary or probe variation. Fingerprints distinguish changed source matrices,
input arrays, and computed outputs. They do not prove which backend operation caused
a historical difference. Norm variation with identical output bytes points to norm
evaluation; different output bytes with identical inputs still requires operator/backend
investigation. Actual historical intermediates were not stored and cannot be recovered.

For corrected SVD-derived populations, different input fingerprints cause an incomplete
comparison (exit 2), not a false equivalence claim or automatically a recovery failure.
Per-input metrics are compared only for comparable inputs. Fixed-probe fingerprint
differences fail verification. A future independently justified subspace comparison
could resolve nonunique-basis cases; it is not presumed here. Exit 1 indicates invalid
artifacts or a validation failure. Exit 0 means the declared comparison scope passed.

Schema 1 artifacts are read explicitly: reference norms and probe hashes remain absent.
Old positive raw ratios are preserved; old zero-valued 0/0 functional ratios become
undefined under schema 2. Changed classifications, validated ratios, and threshold
decisions are recorded as migration differences. A passed migration does not certify
identical legacy SVD probes or fill missing source information. Old artifacts are never
regenerated or upgraded. The original reported Ubuntu deltas are not evidence of the
underlying cause, which remains unresolved.

## Windows commands

From the repository root, use the existing interpreter and no new packages:

```powershell
$env:OMP_NUM_THREADS='1'
$env:MKL_NUM_THREADS='1'
$env:OPENBLAS_NUM_THREADS='1'
$env:MPLBACKEND='Agg'
$env:PYTHONDONTWRITEBYTECODE='1'
.\.venv\Scripts\python.exe -m pip check
.\.venv\Scripts\python.exe -B -m pytest conn_experiment_05/tests/ -v --tb=short --durations=10 -p no:cacheprovider
.\.venv\Scripts\python.exe -B -m pytest conn_experiment_01/tests/test_gates.py conn_experiment_01/tests/test_schedules.py -v --tb=short -p no:cacheprovider
.\.venv\Scripts\python.exe -B -m conn_experiment_05.experiments.run_svd_baseline --config conn_experiment_05/config/baseline.yaml
.\.venv\Scripts\python.exe -B -m conn_experiment_05.experiments.run_svd_baseline --config conn_experiment_05/config/baseline.yaml
```

Use the returned paths in `compare_runs`. Compare corrected pair and each corresponding
preserved Windows run. Record actual output directories in the completion evidence.

## Ubuntu commands, after user commit/push

No authorized remote execution connection is available in this Windows task. Corrected
Ubuntu validation remains pending. On I-exist, preserve a clean working tree before
checkout; do not reset/stash or overwrite local changes. First inspect:

```bash
cd /home/sicada/projects/CoNN
git status --short --branch
git fetch origin refs/heads/fix/conn-005-002-a-relative-error-stability:refs/remotes/origin/fix/conn-005-002-a-relative-error-stability
git branch --list fix/conn-005-002-a-relative-error-stability
```

If the local correction branch does not exist, use:

```bash
git switch --track origin/fix/conn-005-002-a-relative-error-stability
```

If it exists, inspect its HEAD, status and divergence first; choose an update only
after preserving existing user work. Confirm the intended corrected revision/source:

```bash
git rev-parse HEAD
source .venv/bin/activate
python --version
python -m pip check
export OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MPLBACKEND=Agg PYTHONDONTWRITEBYTECODE=1
python -B -m pytest conn_experiment_05/tests/ -v --tb=short --durations=10 -p no:cacheprovider
python -B -m pytest conn_experiment_01/tests/test_gates.py conn_experiment_01/tests/test_schedules.py -v --tb=short -p no:cacheprovider
python -B -m conn_experiment_05.experiments.run_svd_baseline --config conn_experiment_05/config/baseline.yaml
python -B -m conn_experiment_05.experiments.run_svd_baseline --config conn_experiment_05/config/baseline.yaml
```

Set the two new returned directories explicitly, plus imported Windows artifact paths:

```bash
U1=/absolute/path/to/corrected_ubuntu_run_1
U2=/absolute/path/to/corrected_ubuntu_run_2
W1=/absolute/path/to/imported_corrected_windows_run_1
W2=/absolute/path/to/imported_corrected_windows_run_2
OUT=/absolute/path/to/a_new_comparison_parent
mkdir "$OUT"
python -B -m conn_experiment_05.experiments.compare_runs --run-a "$U1" --run-b "$U2" --output "$OUT/ubuntu_pair"
python -B -m conn_experiment_05.experiments.compare_runs --run-a conn_experiment_05/results/20261220T042803775336Z_40df19ab740f --run-b "$U1" --output "$OUT/ubuntu_migration_1"
python -B -m conn_experiment_05.experiments.compare_runs --run-a conn_experiment_05/results/20261220T042813043243Z_baa4a4a718b8 --run-b "$U2" --output "$OUT/ubuntu_migration_2"
python -B -m conn_experiment_05.experiments.compare_runs --run-a "$W1" --run-b "$U1" --output "$OUT/cross_platform_1"
python -B -m conn_experiment_05.experiments.compare_runs --run-a "$W2" --run-b "$U2" --output "$OUT/cross_platform_2"
```

Exit 1/2 requires inspection, not a claim of successful closure. Verify checksums with
`verify_artifacts` or `sha256sum -c checksums.sha256` from each artifact directory.
Matching corrected source hash maps are required for the cross-platform comparisons.
Windows dirty-state manifests are legitimate provenance; do not rewrite their commit
fields after the user commits. Re-execute Windows from that commit if source hashes
cannot establish identity.

## Artifact transfer without Git

Transfer complete run folders, including config, manifest, tables, figures and checksums,
through the user's authorized file-transfer mechanism. Optionally archive each complete
folder first. Preserve names and bytes; extract/copy only into a new empty import
directory, refusing existing destinations. Keep originals in place. Verify every
checksum at the receiver before comparison and retain transfer/archive identity with
the comparison evidence. Generated results remain Git-ignored and are never committed.
This task does not upload artifacts or obtain new network access.
