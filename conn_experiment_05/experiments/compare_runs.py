"""Read-only, keyed schema-aware comparison. Source runs are never modified."""
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
import sys

import yaml

from ..core.fixtures import compatible_families
from ..core.stability import EPS, stability_policy, validate_functional_record
from .run_svd_baseline import sampled_ranks, sha, threshold_rows, verify_artifacts, write_json
from .stability_reporting import stability_summary

TABLES = {"matrix_metrics.csv": ("case_id", "retained_rank"),
          "functional_metrics.csv": ("case_id", "retained_rank", "population"),
          "information_budget.csv": ("case_id", "retained_rank"),
          "threshold_summary.csv": ("case_id", "population", "relative_error_threshold")}
POPULATIONS = ("standard_basis", "normalized_ones", "alternating_signs", "retained_right_directions",
               "discarded_reduced_right_directions", "restricted_first_coordinates")
DERIVED = {"retained_right_directions", "discarded_reduced_right_directions"}
IDENTITY = {"case_id", "family_id", "rows", "columns", "retained_rank"}
FUNCTIONAL_V1 = IDENTITY | {"population", "input_count", "per_input_absolute_errors", "absolute_functional_error",
                            "relative_functional_error", "relative_error_status"}
FUNCTIONAL_V2 = FUNCTIONAL_V1 | {"measurement_schema_version", "reference_output_norm", "input_frobenius_norm",
    "operator_frobenius_norm", "reference_tolerance", "raw_relative_functional_error", "relative_error_eligible",
    "operator_sha256", "input_sha256", "reference_output_sha256", "reconstructed_output_sha256"}
MATRIX_FIELDS = IDENTITY | {"original_numerical_rank", "requested_retained_rank", "reconstructed_numerical_rank",
    "rank_difference", "rank_recovery_ratio", "rank_ratio_status", "rank_absolute_tolerance", "frobenius_error",
    "relative_frobenius_error", "relative_error_status", "spectral_error", "worst_case_unit_input_error",
    "retained_spectral_energy", "energy_status", "theoretical_frobenius_error", "theoretical_spectral_error",
    "validation_absolute_tolerance", "frobenius_identity_passed", "spectral_identity_passed"}
BUDGET_FIELDS = IDENTITY | {"original_scalar_count", "retained_scalar_count", "original_payload_bytes",
    "retained_payload_bytes", "metadata_bytes", "additional_retained_bytes", "total_retained_bytes",
    "serialization_overhead_bytes", "serialized_bytes", "equivalent_dense_serialized_bytes",
    "retained_storage_percent", "storage_reduction_percent", "serialized_storage_reduction_percent"}
THRESHOLD_V1 = {"case_id", "population", "relative_error_threshold", "minimum_observed_retained_rank",
    "minimum_observed_total_bytes", "all_integer_ranks_evaluated", "population_changes_with_rank", "minimum_scope", "criterion", "threshold_met"}
THRESHOLD_V2 = THRESHOLD_V1 | {"measurement_schema_version", "eligible_measurement_count", "excluded_measurement_count",
    "near_zero_reference_count", "zero_reference_count", "empty_population_count", "threshold_evaluation_status"}
INT_FIELDS = {"rows", "columns", "retained_rank", "requested_retained_rank", "original_numerical_rank",
    "reconstructed_numerical_rank", "rank_difference", "input_count", "measurement_schema_version",
    "original_scalar_count", "retained_scalar_count", "minimum_observed_retained_rank"}
BOOL_FIELDS = {"frobenius_identity_passed", "spectral_identity_passed", "relative_error_eligible", "threshold_met",
               "all_integer_ranks_evaluated", "population_changes_with_rank"}
TEXT_FIELDS = {"case_id", "family_id", "population", "relative_error_status", "relative_error_status",
               "rank_ratio_status", "energy_status", "minimum_scope", "criterion", "threshold_evaluation_status"}


def strict_json(data: str) -> object:
    def invalid(value):
        raise ValueError(f"invalid JSON numerical constant: {value}")
    result = json.loads(data, parse_constant=invalid)
    def check(value):
        if isinstance(value, float) and not math.isfinite(value):
            raise ValueError("nonfinite JSON number")
        if isinstance(value, dict):
            for part in value.values():
                check(part)
        if isinstance(value, list):
            for part in value:
                check(part)
    check(result)
    return result


def read_table(path: Path) -> dict[tuple, dict]:
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream)
        headers = reader.fieldnames
        if not headers or len(set(headers)) != len(headers) or not set(TABLES[path.name]) <= set(headers):
            raise ValueError(f"invalid table header: {path.name}")
        rows = {}
        for raw in reader:
            if None in raw or any(v is None for v in raw.values()):
                raise ValueError(f"malformed table row: {path.name}")
            row = {}
            for key, value in raw.items():
                if value == "":
                    parsed = None
                elif key in TEXT_FIELDS or key.endswith("_sha256"):
                    parsed = value
                elif key in BOOL_FIELDS:
                    if value not in ("True", "False"):
                        raise ValueError(f"invalid Boolean: {key}")
                    parsed = value == "True"
                elif key == "per_input_absolute_errors":
                    parsed = strict_json(value)
                elif key in INT_FIELDS or key.endswith("_bytes") or key.endswith("_count"):
                    parsed = int(value)
                else:
                    parsed = float(value)
                    if not math.isfinite(parsed):
                        raise ValueError(f"nonfinite CSV value: {key}")
                row[key] = parsed
            identity = tuple(row[k] for k in TABLES[path.name])
            if any(v is None for v in identity) or identity in rows:
                raise ValueError(f"missing or duplicate measurement key: {path.name}, {identity}")
            rows[identity] = row
    if not rows:
        raise ValueError(f"empty measurement table: {path.name}")
    return rows


def legacy_thresholds(functions: list[dict], budgets: list[dict], cfg: dict) -> dict:
    groups = {}
    sizes = {(b["case_id"], b["retained_rank"]): b["total_retained_bytes"] for b in budgets}
    for row in functions:
        groups.setdefault((row["case_id"], row["population"]), []).append(row)
    result = {}
    for (case, population), rows in groups.items():
        for threshold in cfg["functional_error_thresholds"]:
            eligible = [r for r in rows if r["relative_error_status"] != "empty_population"
                        and r["relative_functional_error"] is not None and r["relative_functional_error"] <= threshold]
            best = min(eligible, key=lambda r: sizes[case, r["retained_rank"]]) if eligible else None
            result[case, population, threshold] = {"threshold_met": best is not None,
                "minimum_observed_retained_rank": best["retained_rank"] if best else None,
                "minimum_observed_total_bytes": sizes[case, best["retained_rank"]] if best else None}
    return result


def load_run(path: Path) -> dict:
    if not path.is_dir():
        raise ValueError(f"missing run directory: {path}")
    for filename in (*TABLES, "manifest.json", "summary.json", "validation.json", "config.yaml", "report.md", "checksums.sha256"):
        if not (path / filename).is_file():
            raise ValueError(f"missing artifact: {filename}")
    verify_artifacts(path)
    manifest = strict_json((path / "manifest.json").read_text(encoding="utf-8"))
    summary = strict_json((path / "summary.json").read_text(encoding="utf-8"))
    validation = strict_json((path / "validation.json").read_text(encoding="utf-8"))
    config = yaml.safe_load((path / "config.yaml").read_bytes())
    version = manifest.get("measurement_schema_version", 1)
    if type(version) is not int or version not in (1, 2):
        raise ValueError("unsupported measurement schema")
    if sha((path / "config.yaml").read_bytes()) != manifest["configuration_sha256"]:
        raise ValueError("configuration identity mismatch")
    if version == 2 and (manifest["numerical_stability_policy"] != stability_policy()
                        or config["numerical_stability"] != stability_policy()
                        or summary["measurement_schema_version"] != 2):
        raise ValueError("inconsistent schema/policy identification")
    tables = {filename: read_table(path / filename) for filename in TABLES}
    field_schemas = {"matrix_metrics.csv": MATRIX_FIELDS, "information_budget.csv": BUDGET_FIELDS,
                    "threshold_summary.csv": THRESHOLD_V2 if version == 2 else THRESHOLD_V1}
    for name, fields in field_schemas.items():
        if any(set(row) != fields for row in tables[name].values()):
            raise ValueError(f"columns inconsistent with declared schema: {name}")
    expected = {}
    for shape in config["matrix_shapes"]:
        for family in compatible_families(tuple(shape)):
            for rank in sampled_ranks(min(shape), config["retention"]["rank_fractions"]):
                expected[f"{family}_{shape[0]}x{shape[1]}", rank] = (family, *shape)
    if set(tables["matrix_metrics.csv"]) != set(expected) or set(tables["information_budget.csv"]) != set(expected):
        raise ValueError("missing or unexpected matrix/budget measurements")
    expected_functional = {(case, rank, pop) for case, rank in expected for pop in POPULATIONS}
    if set(tables["functional_metrics.csv"]) != expected_functional:
        raise ValueError("missing or unexpected functional measurements")
    for name in ("matrix_metrics.csv", "information_budget.csv", "functional_metrics.csv"):
        for key, row in tables[name].items():
            if (row["family_id"], row["rows"], row["columns"]) != expected[key[:2]]:
                raise ValueError("inconsistent measurement dimensions or family")
    for row in tables["functional_metrics.csv"].values():
        if set(row) != (FUNCTIONAL_V2 if version == 2 else FUNCTIONAL_V1):
            raise ValueError("functional columns inconsistent with declared schema")
        if version == 2:
            validate_functional_record(row)
        else:
            status = row["relative_error_status"]
            relative = row["relative_functional_error"]
            if status not in ("defined", "zero_reference_exact", "zero_reference_nonzero_error", "empty_population"):
                raise ValueError("invalid legacy classification")
            if (status == "defined" and (relative is None or relative < 0)
                    or status == "zero_reference_exact" and (relative != 0 or row["absolute_functional_error"] != 0)
                    or status in ("zero_reference_nonzero_error", "empty_population") and relative is not None):
                raise ValueError("invalid legacy functional semantics")
        count = {"standard_basis": row["columns"], "normalized_ones": 1, "alternating_signs": 1,
                 "retained_right_directions": row["retained_rank"],
                 "discarded_reduced_right_directions": min(row["rows"], row["columns"]) - row["retained_rank"],
                 "restricted_first_coordinates": max(1, row["columns"] // 4)}[row["population"]]
        if row["input_count"] != count or len(row["per_input_absolute_errors"]) != count:
            raise ValueError("input count inconsistent with population")
        if any(type(v) not in (int, float) or not math.isfinite(v) or v < 0 for v in row["per_input_absolute_errors"]):
            raise ValueError("invalid per-input measurement")
        if row["absolute_functional_error"] is not None and row["absolute_functional_error"] < 0:
            raise ValueError("negative absolute functional error")
    for row in tables["matrix_metrics.csv"].values():
        for field in ("frobenius_error", "spectral_error", "theoretical_frobenius_error", "theoretical_spectral_error", "validation_absolute_tolerance"):
            if row[field] is None or row[field] < 0:
                raise ValueError("invalid matrix error/tolerance")
        for prefix in ("frobenius", "spectral"):
            valid = abs(row[prefix + "_error"] - row["theoretical_" + prefix + "_error"]) <= row["validation_absolute_tolerance"]
            if row[prefix + "_identity_passed"] is not True or not valid:
                raise ValueError("matrix identity outcome inconsistent with measurements")
    if version == 2:
        recalculated = threshold_rows(list(tables["functional_metrics.csv"].values()), list(tables["information_budget.csv"].values()), config)
        expected_thresholds = {tuple(r[k] for k in TABLES["threshold_summary.csv"]): r for r in recalculated}
    else:
        expected_thresholds = legacy_thresholds(list(tables["functional_metrics.csv"].values()), list(tables["information_budget.csv"].values()), config)
    if set(expected_thresholds) != set(tables["threshold_summary.csv"]):
        raise ValueError("missing or unexpected threshold rows")
    for key, expected_row in expected_thresholds.items():
        stored = tables["threshold_summary.csv"][key]
        if any(stored.get(k) != v for k, v in expected_row.items()):
            raise ValueError("threshold classification/minimum inconsistent with measurements")
    case_count = len({case for case, rank in expected})
    if (summary["matrix_cases"] != case_count or summary["matrix_measurements"] != len(expected) or summary["functional_measurements"] != len(expected_functional)
            or summary["threshold_records"] != len(expected_thresholds) or not validation["all_passed"]
            or not validation["analytical_controls"]["all_passed"]
            or validation["frobenius_identities_passed"] != len(expected)
            or validation["spectral_identities_passed"] != len(expected)
            or validation["monotonic_case_checks_passed"] != case_count):
        raise ValueError("summary/validation counts or analytical outcomes inconsistent")
    if version == 2:
        calculated_summary = stability_summary(list(tables["functional_metrics.csv"].values()))
        if any(summary.get(k) != v for k, v in calculated_summary.items()):
            raise ValueError("classification summary counts/statistics inconsistent")
        if not (path / "stability_breakdowns.json").is_file() or not validation["numerical_stability_controls"]["all_passed"]:
            raise ValueError("missing stability diagnostics or failed controls")
    if config["output"]["plots"]:
        names = ["rank_vs_reconstruction_error", "storage_vs_functional_error", "retained_energy_vs_rank",
                 "structural_vs_functional_recovery", "storage_reduction_vs_rank"]
        if version == 2:
            names.append("reference_norm_vs_relative_error")
        if any(not (path / "figures" / (n + ".png")).is_file() for n in names):
            raise ValueError("missing required figure")
    return {"path": path, "version": version, "manifest": manifest, "summary": summary,
            "validation": validation, "config": config, "tables": tables}


def compare(run_a: Path, run_b: Path, output: Path) -> dict:
    run_a, run_b, output = run_a.resolve(), run_b.resolve(), output.resolve()
    if output.is_relative_to(run_a) or output.is_relative_to(run_b):
        raise ValueError("comparison output must be outside both source runs")
    output.mkdir(parents=True, exist_ok=False)
    differences, classifications, thresholds, failures, incomplete = [], [], [], [], []
    summary = {"run_a": str(run_a), "run_b": str(run_b), "comparison_policy_version": 1}
    try:
        a, b = load_run(run_a), load_run(run_b)
        migration = a["version"] != b["version"]
        summary["schema_a"], summary["schema_b"] = a["version"], b["version"]
        summary["schema_migration"] = migration
        ca, cb = dict(a["config"]), dict(b["config"])
        if migration:
            ca.pop("numerical_stability", None)
            cb.pop("numerical_stability", None)
        if ca != cb:
            failures.append("configuration semantics differ")
        sources_a, sources_b = a["manifest"]["source_file_sha256"], b["manifest"]["source_file_sha256"]
        source_changes = sorted(k for k in set(sources_a) | set(sources_b) if sources_a.get(k) != sources_b.get(k))
        summary["source_identity_differences"] = source_changes
        if source_changes and not migration:
            failures.append("corrected source identities differ")
        if migration:
            for name in ("svd_codec.py", "fixtures.py", "information_budget.py"):
                key = "conn_experiment_05/core/" + name
                if sources_a.get(key) != sources_b.get(key):
                    failures.append(f"preserved core source identity differs: {name}")
        summary["git_commits"] = [a["manifest"]["git_commit"], b["manifest"]["git_commit"]]
        summary["bitwise_table_equality"] = {name: (run_a / name).read_bytes() == (run_b / name).read_bytes() for name in TABLES}

        def check_value(table, identity, field, va, vb, atol=0., rtol=0., diagnostic=False, reason=""):
            if va == vb:
                return
            delta = abs(va - vb) if type(va) in (float, int) and type(vb) in (float, int) else None
            close = delta is not None and math.isclose(va, vb, abs_tol=atol, rel_tol=rtol)
            outcome = "diagnostic" if diagnostic else "within_tolerance" if close else "failure"
            differences.append({"table": table, "measurement_key": json.dumps(identity), "field": field,
                                "value_a": va, "value_b": vb, "absolute_delta": delta,
                                "absolute_tolerance": atol, "relative_tolerance": rtol, "outcome": outcome, "reason": reason})
            if outcome == "failure":
                failures.append(f"{table} {identity} {field} differs")

        for table in ("matrix_metrics.csv", "information_budget.csv"):
            ta, tb = a["tables"][table], b["tables"][table]
            if set(ta) != set(tb):
                failures.append(f"measurement identities differ: {table}")
            for identity in sorted(set(ta) & set(tb)):
                ra, rb = ta[identity], tb[identity]
                if set(ra) != set(rb):
                    failures.append(f"column schema differs: {table}")
                ma, mb = a["tables"]["matrix_metrics.csv"][identity], b["tables"]["matrix_metrics.csv"][identity]
                atol = max(ma["validation_absolute_tolerance"], mb["validation_absolute_tolerance"])
                ratio_tol = 64 * EPS * max(ma["rows"], ma["columns"])
                for field in sorted(set(ra) & set(rb)):
                    exact = table == "information_budget.csv" or field in INT_FIELDS | BOOL_FIELDS | TEXT_FIELDS
                    ratio = field in ("relative_frobenius_error", "retained_spectral_energy", "rank_recovery_ratio")
                    check_value(table, identity, field, ra[field], rb[field], 0 if exact else ratio_tol if ratio else atol,
                                0 if exact else ratio_tol if ratio else 0)
        ta, tb = a["tables"]["functional_metrics.csv"], b["tables"]["functional_metrics.csv"]
        if set(ta) != set(tb):
            failures.append("functional measurement identities differ")
        legacy_basis = 0
        for identity in sorted(set(ta) & set(tb)):
            ra, rb = ta[identity], tb[identity]
            for field in IDENTITY | {"population", "input_count"}:
                check_value("functional_metrics.csv", identity, field, ra[field], rb[field])
            derived = ra["population"] in DERIVED
            probe_known = "input_sha256" in ra and "input_sha256" in rb
            probe_equal = probe_known and ra["input_sha256"] == rb["input_sha256"]
            basis_diagnostic = derived and not probe_equal
            if derived and not probe_known:
                legacy_basis += 1
            if probe_known and not probe_equal:
                if derived:
                    incomplete.append(f"nonidentical SVD-derived probes: {identity}")
                else:
                    failures.append(f"fixed input fingerprints differ: {identity}")
            for field in ("operator_sha256", "input_sha256", "reference_output_sha256", "reconstructed_output_sha256"):
                if field in ra and field in rb:
                    check_value("functional_metrics.csv", identity, field, ra[field], rb[field], diagnostic=True,
                                reason="stage fingerprint; differing SVD probes require separate population investigation")
            matrix_a = a["tables"]["matrix_metrics.csv"][identity[:2]]
            matrix_b = b["tables"]["matrix_metrics.csv"][identity[:2]]
            norm_x = max(ra.get("input_frobenius_norm") or math.sqrt(ra["input_count"]),
                         rb.get("input_frobenius_norm") or math.sqrt(rb["input_count"]))
            atol = max(matrix_a["validation_absolute_tolerance"], matrix_b["validation_absolute_tolerance"]) * norm_x
            for field in ("absolute_functional_error", "reference_output_norm"):
                if field in ra and field in rb:
                    check_value("functional_metrics.csv", identity, field, ra[field], rb[field], atol=atol,
                                diagnostic=basis_diagnostic, reason="basis-dependent inputs unverified" if basis_diagnostic else "matrix roundoff allowance times input norm")
            if not basis_diagnostic:
                if len(ra["per_input_absolute_errors"]) != len(rb["per_input_absolute_errors"]):
                    failures.append(f"individual input count mismatch: {identity}")
                for j, (va, vb) in enumerate(zip(ra["per_input_absolute_errors"], rb["per_input_absolute_errors"])):
                    check_value("functional_metrics.csv", identity, f"per_input_absolute_errors[{j}]", va, vb, atol=atol)
            status_a, status_b = ra["relative_error_status"], rb["relative_error_status"]
            if status_a != status_b:
                classifications.append({"case_id": identity[0], "retained_rank": identity[1], "population": identity[2],
                    "status_a": status_a, "status_b": status_b, "expected_schema_migration": migration,
                    "reference_a": ra.get("reference_output_norm"), "reference_b": rb.get("reference_output_norm"),
                    "tolerance_a": ra.get("reference_tolerance"), "tolerance_b": rb.get("reference_tolerance")})
                if not migration:
                    failures.append(f"classification differs; inspect boundary/input uncertainty: {identity}")
            raw_a = ra.get("raw_relative_functional_error") if a["version"] == 2 else ra["relative_functional_error"] if status_a == "defined" else None
            raw_b = rb.get("raw_relative_functional_error") if b["version"] == 2 else rb["relative_functional_error"] if status_b == "defined" else None
            check_value("functional_metrics.csv", identity, "raw_relative_functional_error", raw_a, raw_b,
                        diagnostic=True, reason="raw ratios remain visible without controlling eligible-relative acceptance")
            eligible_a = ra.get("relative_error_eligible", status_a == "defined")
            eligible_b = rb.get("relative_error_eligible", status_b == "defined")
            if migration and not (eligible_a and eligible_b):
                check_value("functional_metrics.csv", identity, "validated_relative_functional_error",
                            ra["relative_functional_error"], rb["relative_functional_error"], diagnostic=True,
                            reason="schema migration retires zero/near-zero validated relative ratios; absolute recovery is separate")
            references = [r for r in (ra.get("reference_output_norm"), rb.get("reference_output_norm")) if r is not None and r > 0]
            if eligible_a and eligible_b and not basis_diagnostic and references:
                reference = min(references)
                rtol = 64 * EPS * max(ra["rows"], ra["columns"])
                check_value("functional_metrics.csv", identity, "eligible_relative_functional_error",
                            ra["relative_functional_error"], rb["relative_functional_error"],
                            atol=atol / reference, rtol=rtol, reason="absolute comparison allowance propagated through measured reference denominator")
        summary["legacy_basis_measurements_without_probe_fingerprints"] = legacy_basis
        for identity in sorted(set(a["tables"]["threshold_summary.csv"]) | set(b["tables"]["threshold_summary.csv"])):
            ra = a["tables"]["threshold_summary.csv"].get(identity)
            rb = b["tables"]["threshold_summary.csv"].get(identity)
            if ra is None or rb is None:
                failures.append(f"threshold identity missing: {identity}")
                continue
            fields = ("threshold_met", "minimum_observed_retained_rank", "minimum_observed_total_bytes")
            changed = any(ra[f] != rb[f] for f in fields)
            if changed:
                thresholds.append({"case_id": identity[0], "population": identity[1], "relative_error_threshold": identity[2],
                    "threshold_met_a": ra["threshold_met"], "threshold_met_b": rb["threshold_met"],
                    "minimum_rank_a": ra["minimum_observed_retained_rank"], "minimum_rank_b": rb["minimum_observed_retained_rank"],
                    "minimum_bytes_a": ra["minimum_observed_total_bytes"], "minimum_bytes_b": rb["minimum_observed_total_bytes"],
                    "reason": "schema 2 excludes zero/near-zero/empty relative measurements" if migration else "unexpected comparable threshold change"})
                if not migration:
                    failures.append(f"threshold decision differs: {identity}")
        summary["artifact_checksums_verified"] = True
    except (ValueError, KeyError, TypeError, OSError, ArithmeticError) as exc:
        failures.append(f"invalid or incomplete input run: {exc}")
    summary.update({"status": "failed" if failures else "incomplete" if incomplete else "passed",
        "exit_code": 1 if failures else 2 if incomplete else 0, "failures": failures,
        "incomplete_basis_comparisons": incomplete, "classification_difference_count": len(classifications),
        "threshold_decision_change_count": len(thresholds), "measurement_difference_count": len(differences),
        "comparison_policy": "matrix tolerances unchanged; absolute functional allowance is matrix allowance times input norm; eligible ratios propagate that allowance through measured denominator",
        "scope": "source manifests identify recorded bytes; missing legacy probe arrays/norms are not reconstructed; nonidentical corrected SVD probes require investigation"})
    write_json(output / "comparison_summary.json", summary)
    for name, rows, empty_header in (("measurement_differences.csv", differences, "table"),
            ("classification_differences.csv", classifications, "case_id"),
            ("threshold_differences.csv", thresholds, "case_id")):
        with (output / name).open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]) if rows else [empty_header])
            writer.writeheader()
            writer.writerows(rows)
    report = ("# Run comparison\n\n" + json.dumps(summary, indent=2, allow_nan=False)
              + "\n\nExpected schema migration is reported separately. Raw near-zero ratio deltas remain diagnostic. "
              "A passed legacy comparison does not certify identical SVD-derived probes: old artifacts did not store them. "
              "Corrected comparisons with differing probe fingerprints return incomplete (2), not population equivalence. "
              "Fixed-input fingerprints and individual errors are checked where comparable. "
              "No original artifacts were modified.\n")
    with (output / "comparison_report.md").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(report)
    with (output / "checksums.sha256").open("x", encoding="utf-8", newline="\n") as stream:
        stream.write("\n".join(f"{sha(p.read_bytes())}  {p.name}" for p in sorted(output.iterdir()) if p.is_file() and p.name != "checksums.sha256") + "\n")
    verify_artifacts(output)
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-a", type=Path, required=True)
    parser.add_argument("--run-b", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    try:
        summary = compare(args.run_a, args.run_b, args.output)
    except (ValueError, OSError) as exc:
        parser.exit(1, str(exc) + "\n")
    print(json.dumps(summary, indent=2, allow_nan=False))
    sys.exit(summary["exit_code"])


if __name__ == "__main__":
    main()
