import csv
import json
from pathlib import Path
import shutil

import pytest
import yaml

from conn_experiment_05.experiments.compare_runs import compare, load_run, read_table
from conn_experiment_05.experiments.run_svd_baseline import run_baseline, sha, verify_artifacts

CONFIG = Path(__file__).resolve().parents[1] / "config" / "baseline.yaml"


def rehash(run):
    lines = [f"{sha(p.read_bytes())}  {p.relative_to(run).as_posix()}" for p in sorted(run.rglob("*"))
             if p.is_file() and p != run / "checksums.sha256"]
    (run / "checksums.sha256").write_text("\n".join(lines) + "\n", encoding="utf-8")


def edit_table(run, filename, transform):
    path = run / filename
    with path.open(newline="", encoding="utf-8") as stream:
        reader = csv.DictReader(stream)
        rows = list(reader)
        fields = reader.fieldnames
    transform(rows)
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


@pytest.fixture(scope="module")
def small_runs(tmp_path_factory):
    root = tmp_path_factory.mktemp("comparison_contract")
    cfg = yaml.safe_load(CONFIG.read_bytes())
    cfg["matrix_shapes"] = [[2, 2]]
    cfg["output"]["plots"] = False
    path = root / "config.yaml"
    path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    return run_baseline(path, root / "runs"), run_baseline(path, root / "runs")


def test_keyed_comparison_and_strict_csv_roundtrip(small_runs, tmp_path):
    a, b = small_runs
    result = compare(a, b, tmp_path / "comparison")
    assert result["exit_code"] == 0 and result["status"] == "passed"
    assert all(result["bitwise_table_equality"].values())
    assert verify_artifacts(tmp_path / "comparison") == 5
    rows = read_table(a / "functional_metrics.csv")
    assert any(r["relative_functional_error"] is None for r in rows.values())
    assert all(type(r["relative_error_eligible"]) is bool for r in rows.values())
    json.dumps(list(rows.values()), allow_nan=False)


@pytest.mark.parametrize("corruption", ["duplicate", "missing_row", "unexpected_row", "nan", "classification",
    "threshold", "source_identity", "checksum", "missing_file", "schema", "configuration"])
def test_negative_comparisons_fail(small_runs, tmp_path, corruption):
    original, _ = small_runs
    damaged = tmp_path / "damaged"
    shutil.copytree(original, damaged)
    if corruption == "duplicate":
        edit_table(damaged, "functional_metrics.csv", lambda rows: rows.append(dict(rows[0])))
    elif corruption == "missing_row":
        edit_table(damaged, "functional_metrics.csv", lambda rows: rows.pop())
    elif corruption == "unexpected_row":
        edit_table(damaged, "matrix_metrics.csv", lambda rows: rows[0].update(case_id="unexpected"))
    elif corruption == "nan":
        edit_table(damaged, "functional_metrics.csv", lambda rows: rows[0].update(absolute_functional_error="nan"))
    elif corruption == "classification":
        edit_table(damaged, "functional_metrics.csv", lambda rows: rows[0].update(relative_error_eligible="True"))
    elif corruption == "threshold":
        edit_table(damaged, "threshold_summary.csv", lambda rows: rows[0].update(threshold_met="True"))
    elif corruption in ("source_identity", "schema"):
        path = damaged / "manifest.json"
        data = json.loads(path.read_text())
        if corruption == "source_identity":
            data["source_file_sha256"]["conn_experiment_05/core/metrics.py"] = "0" * 64
        else:
            data["measurement_schema_version"] = 3
        path.write_text(json.dumps(data))
    elif corruption == "configuration":
        (damaged / "config.yaml").write_text("bad: configuration\n")
    elif corruption == "missing_file":
        (damaged / "matrix_metrics.csv").unlink()  # Synthetic temporary fixture only.
    else:
        (damaged / "report.md").write_text("changed")
    if corruption != "checksum":
        rehash(damaged)
    result = compare(original, damaged, tmp_path / "comparison")
    assert result["exit_code"] == 1 and result["failures"]


def test_different_svd_probes_are_incomplete_not_silently_equivalent(small_runs, tmp_path):
    original, _ = small_runs
    altered = tmp_path / "altered"
    shutil.copytree(original, altered)
    def mutate(rows):
        row = next(r for r in rows if r["population"] == "discarded_reduced_right_directions" and int(r["input_count"]) > 0)
        row["input_sha256"] = "0" * 64
    edit_table(altered, "functional_metrics.csv", mutate)
    rehash(altered)
    result = compare(original, altered, tmp_path / "comparison")
    assert result["exit_code"] == 2 and result["incomplete_basis_comparisons"]


def test_schema_aware_legacy_reading_and_threshold_migration(small_runs, tmp_path):
    original, _ = small_runs
    legacy = tmp_path / "legacy"
    shutil.copytree(original, legacy)
    current = load_run(original)
    from conn_experiment_05.experiments.compare_runs import FUNCTIONAL_V1, legacy_thresholds
    rows = []
    for row in current["tables"]["functional_metrics.csv"].values():
        old = {k: v for k, v in row.items() if k in FUNCTIONAL_V1}
        if row["relative_error_status"] == "near_zero_reference":
            old["relative_error_status"] = "defined"
        old["relative_functional_error"] = (0. if old["relative_error_status"] == "zero_reference_exact"
                                             else row["raw_relative_functional_error"])
        rows.append(old)
    from conn_experiment_05.experiments.run_svd_baseline import write_csv
    (legacy / "functional_metrics.csv").unlink()
    write_csv(legacy / "functional_metrics.csv", rows)
    cfg = dict(current["config"])
    cfg.pop("numerical_stability")
    (legacy / "config.yaml").write_text(yaml.safe_dump(cfg))
    thresholds = current["tables"]["threshold_summary.csv"]
    old_minima = legacy_thresholds(rows, list(current["tables"]["information_budget.csv"].values()), cfg)
    old_thresholds = []
    extras = {"measurement_schema_version", "eligible_measurement_count", "excluded_measurement_count",
              "near_zero_reference_count", "zero_reference_count", "empty_population_count", "threshold_evaluation_status"}
    for key, row in thresholds.items():
        old_thresholds.append({**{k: v for k, v in row.items() if k not in extras}, **old_minima[key]})
    (legacy / "threshold_summary.csv").unlink()
    write_csv(legacy / "threshold_summary.csv", old_thresholds)
    manifest = dict(current["manifest"])
    manifest.pop("measurement_schema_version")
    manifest["configuration_sha256"] = sha((legacy / "config.yaml").read_bytes())
    (legacy / "manifest.json").write_text(json.dumps(manifest))
    rehash(legacy)
    result = compare(legacy, original, tmp_path / "comparison")
    assert result["exit_code"] == 0 and result["schema_migration"]
    assert result["threshold_decision_change_count"] > 0
    # Schema 1 vs schema 1 remains readable, without inventing reference norms.
    assert compare(legacy, legacy, tmp_path / "legacy_pair")["exit_code"] == 0


def test_refuses_overwrite_or_source_run_output(small_runs, tmp_path):
    a, b = small_runs
    with pytest.raises(ValueError, match="outside"):
        compare(a, b, a / "forbidden")
    existing = tmp_path / "existing"
    existing.mkdir()
    with pytest.raises(FileExistsError):
        compare(a, b, existing)
