"""Run the analytical baseline. No training, datasets, GPU, or historical imports."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from datetime import datetime, timezone
import hashlib
import importlib.metadata
import json
import math
import os
from pathlib import Path
import platform
import subprocess
import sys
import uuid

import torch
import yaml

from ..core.fixtures import FAMILIES, compatible_families, input_populations, make_fixture
from ..core.information_budget import information_budget
from ..core.metrics import EPS, error_tolerance, functional_metrics, numerical_metrics
from ..core.svd_codec import decode, deserialize, encode, serialize
from ..core.stability import MEASUREMENT_SCHEMA_VERSION, stability_policy, validate_functional_record
from .stability_reporting import breakdowns, diagnostic_figure, stability_controls, stability_summary

PACKAGE = Path(__file__).resolve().parents[1]
REPOSITORY = PACKAGE.parent


def sha(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def write_json(path: Path, value: object) -> None:
    with path.open("x", encoding="utf-8", newline="\n") as stream:
        stream.write(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def write_csv(path: Path, rows: list[dict]) -> None:
    if not rows:
        raise ValueError("cannot write empty result table")
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, separators=(",", ":"), allow_nan=False)
                             if isinstance(v, (list, dict)) else v for k, v in row.items()})


def load_config(path: Path) -> tuple[dict, bytes]:
    data = path.read_bytes()
    cfg = yaml.safe_load(data)
    if not isinstance(cfg, dict) or set(cfg) != {"experiment", "runtime", "svd", "matrix_shapes",
                                                   "retention", "functional_error_thresholds", "output", "numerical_stability"}:
        raise ValueError("configuration keys do not match baseline schema")
    if json.dumps(cfg["numerical_stability"], sort_keys=True, allow_nan=False) != json.dumps(stability_policy(), sort_keys=True):
        raise ValueError("configuration must select the frozen numerical stability policy exactly")
    if (cfg["experiment"] != {"id": "CONN-005-002", "name": "svd_reference_baseline", "version": 1}
            or type(cfg["experiment"]["version"]) is not int):
        raise ValueError("unsupported experiment identity")
    runtime = cfg["runtime"]
    if (not isinstance(runtime, dict) or set(runtime) != {"device", "dtype", "deterministic", "threads", "training", "seed"}
            or runtime["device"] != "cpu" or runtime["dtype"] != "float64"
            or runtime["deterministic"] is not True or runtime["training"] is not False
            or type(runtime["threads"]) is not int or runtime["threads"] != 1
            or type(runtime["seed"]) is not int):
        raise ValueError("runtime must be deterministic single-thread CPU float64, without training")
    if cfg["svd"] != {"full_matrices": False} or cfg["svd"]["full_matrices"] is not False:
        raise ValueError("only reduced SVD is supported")
    shapes = cfg["matrix_shapes"]
    if not isinstance(shapes, list) or not shapes or any(
            not isinstance(s, list) or len(s) != 2 or any(type(d) is not int or not 1 <= d <= 128 for d in s)
            for s in shapes):
        raise ValueError("matrix shapes must contain positive integer dimensions <=128")
    if len({tuple(s) for s in shapes}) != len(shapes):
        raise ValueError("duplicate matrix shapes")
    if not isinstance(cfg["retention"], dict) or set(cfg["retention"]) != {"rank_fractions"}:
        raise ValueError("invalid retention configuration")
    fractions = cfg["retention"]["rank_fractions"]
    if (not isinstance(fractions, list) or not fractions or any(type(f) not in (int, float)
            or not math.isfinite(f) or not 0 <= f <= 1 for f in fractions)
            or 0 not in fractions or 1 not in fractions):
        raise ValueError("finite fractions in [0,1], including both endpoints, required")
    thresholds = cfg["functional_error_thresholds"]
    if (not isinstance(thresholds, list) or not thresholds or any(type(t) not in (int, float)
            or not math.isfinite(t) or t <= 0 for t in thresholds) or len(set(thresholds)) != len(thresholds)):
        raise ValueError("distinct finite positive functional thresholds required")
    output = cfg["output"]
    if (not isinstance(output, dict) or set(output) != {"csv", "json", "markdown", "plots"}
            or any(type(v) is not bool for v in output.values())
            or not all(output[k] for k in ("csv", "json", "markdown"))):
        raise ValueError("CSV, JSON, Markdown are required; plots may be disabled for small verification runs")
    return cfg, data


def sampled_ranks(p: int, fractions: list[float]) -> list[int]:
    """All ranks for p<=8; otherwise round half up and deduplicate."""
    if p <= 8:
        return list(range(p + 1))
    return sorted({int(math.floor(p * f + .5)) for f in fractions})


def analytical_controls() -> dict:
    a = torch.diag(torch.tensor([4., 2., 1.], dtype=torch.float64))
    expected = [(math.sqrt(21), 4., 0.), (math.sqrt(5), 2., 16 / 21),
                (1., 1., 20 / 21), (0., 0., 1.)]
    exact = []
    for k, (fro, spec, energy) in enumerate(expected):
        measured = numerical_metrics(a, decode(encode(a, k)), k)
        passed = (abs(measured["frobenius_error"] - fro) <= error_tolerance(a)
                  and abs(measured["spectral_error"] - spec) <= error_tolerance(a)
                  and abs(measured["retained_spectral_energy"] - energy) <= 64 * EPS)
        exact.append({"rank": k, "frobenius_error": measured["frobenius_error"],
                      "spectral_error": measured["spectral_error"],
                      "energy_retained": measured["retained_spectral_energy"], "passed": passed})
    b = torch.diag(torch.tensor([10., 1.], dtype=torch.float64))
    recovered = decode(encode(b, 1))
    functional = functional_metrics(b, recovered, torch.eye(2, dtype=torch.float64))
    structure = numerical_metrics(b, recovered, 1)
    functional["original_rank"] = structure["original_numerical_rank"]
    functional["reconstructed_rank"] = structure["reconstructed_numerical_rank"]
    functional["passed"] = (functional["per_input_absolute_errors"] == [0., 1.]
                            and functional["original_rank"] == 2 and functional["reconstructed_rank"] == 1)
    c = make_fixture("M12A", (2, 2))
    d = make_fixture("M12B", (2, 2))
    shared = encode(c, 1)
    collision_matrix = decode(deserialize(serialize(shared)))
    other_matrix = decode(encode(d, 1))
    false_recovery = torch.diag(torch.tensor([4., 99.], dtype=torch.float64))
    collision = {"shared_state_bytes": len(serialize(shared)),
                 "equal_collapsed_operators": bool(torch.equal(collision_matrix, other_matrix)),
                 "originals_differ": not bool(torch.equal(c, d)),
                 "distance_to_original_a": float(torch.linalg.matrix_norm(c - collision_matrix)),
                 "distance_to_original_b": float(torch.linalg.matrix_norm(d - collision_matrix)),
                 "artificial_full_rank": int(torch.linalg.matrix_rank(false_recovery)),
                 "artificial_recovery_error_a": float(torch.linalg.matrix_norm(c - false_recovery)),
                 "artificial_recovery_error_b": float(torch.linalg.matrix_norm(d - false_recovery))}
    collision["passed"] = (collision["equal_collapsed_operators"] and collision["originals_differ"]
                            and collision["artificial_full_rank"] == 2
                            and collision["artificial_recovery_error_a"] > 0
                            and collision["artificial_recovery_error_b"] > 0)
    expansion = information_budget(encode(a, 3))
    expansion["passed"] = expansion["retained_payload_bytes"] > expansion["original_payload_bytes"]
    result = {"control_a": exact, "control_b": functional, "control_c": collision, "control_d": expansion}
    result["all_passed"] = all(r["passed"] for r in exact) and all(result[c]["passed"] for c in ("control_b", "control_c", "control_d"))
    if not result["all_passed"]:
        raise ArithmeticError("analytical control failure")
    return result


def threshold_rows(functional: list[dict], budgets: list[dict], cfg: dict) -> list[dict]:
    by_case = {}
    sizes = {(b["case_id"], b["retained_rank"]): b["total_retained_bytes"] for b in budgets}
    if len(sizes) != len(budgets):
        raise ValueError("duplicate information-budget keys")
    seen = set()
    for row in functional:
        validate_functional_record(row)
        key = (row["case_id"], row["retained_rank"], row["population"])
        if key in seen:
            raise ValueError("duplicate functional measurement")
        seen.add(key)
        by_case.setdefault((row["case_id"], row["population"]), []).append(row)
    result = []
    for (case, population), rows in by_case.items():
        rows.sort(key=lambda r: r["retained_rank"])
        p = min(rows[0]["rows"], rows[0]["columns"])
        exhaustive = {r["retained_rank"] for r in rows} == set(range(p + 1))
        for threshold in cfg["functional_error_thresholds"]:
            eligible = [r for r in rows if r["relative_error_eligible"]]
            qualifying = [r for r in eligible if r["relative_functional_error"] <= threshold]
            best = min(qualifying, key=lambda r: sizes[case, r["retained_rank"]]) if qualifying else None
            counts = Counter(r["relative_error_status"] for r in rows)
            # Retained/discarded populations change with k; never call their comparison
            # a minimum for a single fixed population.
            changing = population in ("retained_right_directions", "discarded_reduced_right_directions")
            result.append({"measurement_schema_version": MEASUREMENT_SCHEMA_VERSION,
                           "case_id": case, "population": population, "relative_error_threshold": threshold,
                           "minimum_observed_retained_rank": best["retained_rank"] if best else None,
                           "minimum_observed_total_bytes": sizes[case, best["retained_rank"]] if best else None,
                           "all_integer_ranks_evaluated": exhaustive,
                           "population_changes_with_rank": changing,
                           "minimum_scope": "diagnostic_rank_dependent_population" if changing else (
                               "all_ranks_of_this_svd_encoding" if exhaustive else "sampled_ranks_of_this_svd_encoding"),
                           "criterion": "aggregate_relative_functional_error", "threshold_met": best is not None,
                           "eligible_measurement_count": len(eligible), "excluded_measurement_count": len(rows) - len(eligible),
                           "near_zero_reference_count": counts["near_zero_reference"],
                           "zero_reference_count": counts["zero_reference_exact"] + counts["zero_reference_nonzero_error"],
                           "empty_population_count": counts["empty_population"],
                           "threshold_evaluation_status": "met" if best else "not_met" if eligible else "no_eligible_measurements"})
    return result


def make_figures(run: Path, matrices: list[dict], budgets: list[dict], functions: list[dict]) -> list[str]:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    groups = {}
    for row in matrices:
        groups.setdefault(row["case_id"], []).append(row)
    # One representative per family. Complete results remain in the CSVs.
    chosen = {}
    for case, rows in sorted(groups.items()):
        family = rows[0]["family_id"]
        if family not in chosen or (rows[0]["rows"], rows[0]["columns"]) == (32, 32):
            chosen[family] = case
    budget_lookup = {(r["case_id"], r["retained_rank"]): r for r in budgets}
    func_lookup = {(r["case_id"], r["retained_rank"]): r for r in functions if r["population"] == "standard_basis"}
    specs = [
        ("rank_vs_reconstruction_error", "SVD truncation: reconstruction error", "Retained rank / min(m,n)", "Relative Frobenius error", "rank", "reconstruction"),
        ("storage_vs_functional_error", "Storage and basis-input functionality", "Retained representation / original payload (%)", "Aggregate relative functional error", "storage", "functional"),
        ("retained_energy_vs_rank", "Retained spectral energy", "Retained rank / min(m,n)", "Retained spectral energy (%)", "rank", "energy"),
        ("structural_vs_functional_recovery", "Structural and basis-input recovery", "Reconstructed rank / original numerical rank", "Aggregate relative functional error", "structure", "functional"),
        ("storage_reduction_vs_rank", "SVD storage savings, including metadata", "Retained rank / min(m,n)", "Storage reduction (%)", "rank", "reduction")]
    directory = run / "figures"
    directory.mkdir()
    selected = [chosen[f] for f in sorted(chosen)]
    for name, title, xlabel, ylabel, xkind, ykind in specs:
        fig, ax = plt.subplots(figsize=(10, 6), constrained_layout=True)
        for index, case in enumerate(selected):
            rows = sorted(groups[case], key=lambda r: r["retained_rank"])
            xs, ys = [], []
            for r in rows:
                budget = budget_lookup[case, r["retained_rank"]]
                function = func_lookup[case, r["retained_rank"]]
                x = {"rank": r["retained_rank"] / min(r["rows"], r["columns"]),
                     "storage": budget["retained_storage_percent"], "structure": r["rank_recovery_ratio"]}[xkind]
                y = {"reconstruction": r["relative_frobenius_error"],
                     "functional": function["relative_functional_error"],
                     "energy": 100 * r["retained_spectral_energy"] if r["retained_spectral_energy"] is not None else None,
                     "reduction": budget["storage_reduction_percent"]}[ykind]
                if x is not None and y is not None:
                    xs.append(x)
                    ys.append(y)
            if xs:
                label = f'{rows[0]["family_id"]} {FAMILIES[rows[0]["family_id"]]} ({rows[0]["rows"]}x{rows[0]["columns"]})'
                ax.plot(xs, ys, ".-", lw=1.3, ms=3, color=plt.get_cmap("tab20")(index), label=label)
        if ykind in ("reconstruction", "functional"):
            ax.set_yscale("symlog", linthresh=1e-14)
        if ykind == "reduction":
            ax.axhline(0, color="black", lw=.8)
        if ykind == "functional":
            title += "\nEligible ratios only; all raw ratios in stability diagnostic"
        ax.set(title=title, xlabel=xlabel, ylabel=ylabel)
        ax.grid(True, alpha=.25)
        ax.legend(fontsize=7, loc="center left", bbox_to_anchor=(1.01, .5))
        fig.savefig(directory / f"{name}.png", dpi=200)
        plt.close(fig)
    return selected


def git(*arguments: str) -> str:
    return subprocess.check_output(["git", *arguments], cwd=REPOSITORY, text=True).strip()


def verify_artifacts(run: Path) -> int:
    listed = set()
    for line in (run / "checksums.sha256").read_text(encoding="utf-8").splitlines():
        expected, name = line.split("  ", 1)
        target = (run / name).resolve()
        if not target.is_relative_to(run.resolve()) or name in listed:
            raise ValueError("unsafe or duplicate checksum path")
        if sha(target.read_bytes()) != expected:
            raise ValueError(f"artifact checksum mismatch: {name}")
        listed.add(name)
    actual = {p.relative_to(run).as_posix() for p in run.rglob("*") if p.is_file() and p != run / "checksums.sha256"}
    if listed != actual:
        raise ValueError("checksum manifest does not cover every artifact")
    return len(listed)


def run_baseline(config_path: Path, output_root: Path | None = None) -> Path:
    if sys.version_info[:2] != (3, 11):
        raise RuntimeError("this baseline requires Python 3.11")
    cfg, config_data = load_config(config_path)
    root = output_root if output_root is not None else PACKAGE / "results"
    root = Path(root)
    root.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc)
    run_id = stamp.strftime("%Y%m%dT%H%M%S%fZ") + "_" + uuid.uuid4().hex[:12]
    run = root / run_id
    run.mkdir(exist_ok=False)
    (run / "config.yaml").write_bytes(config_data)
    old_threads = torch.get_num_threads()
    old_deterministic = torch.are_deterministic_algorithms_enabled()
    old_warn_only = torch.is_deterministic_algorithms_warn_only_enabled()
    try:
        torch.set_num_threads(1)
        torch.use_deterministic_algorithms(True)
        controls = analytical_controls()
        numerical_controls = stability_controls()
        matrices, functions, budgets = [], [], []
        monotonic_passes = 0
        for dimensions in cfg["matrix_shapes"]:
            shape = tuple(dimensions)
            for family in compatible_families(shape):
                matrix = make_fixture(family, shape)
                case = f"{family}_{shape[0]}x{shape[1]}"
                previous = math.inf
                for k in sampled_ranks(min(shape), cfg["retention"]["rank_fractions"]):
                    state = encode(matrix, k)
                    reconstructed = decode(state)
                    meta = {"case_id": case, "family_id": family, "rows": shape[0], "columns": shape[1], "retained_rank": k}
                    measured = numerical_metrics(matrix, reconstructed, k)
                    if not measured["frobenius_identity_passed"] or not measured["spectral_identity_passed"]:
                        raise ArithmeticError(f"SVD error identity failed: {case}, rank {k}")
                    if measured["theoretical_frobenius_error"] > previous + error_tolerance(matrix):
                        raise ArithmeticError("nonmonotonic theoretical truncation error")
                    previous = measured["theoretical_frobenius_error"]
                    matrices.append({**meta, **measured})
                    budgets.append({**meta, **information_budget(state)})
                    for population, inputs in input_populations(matrix, k).items():
                        functions.append({**meta, "population": population,
                                          **functional_metrics(matrix, reconstructed, inputs)})
                monotonic_passes += 1
        thresholds = threshold_rows(functions, budgets, cfg)
        write_csv(run / "matrix_metrics.csv", matrices)
        write_csv(run / "functional_metrics.csv", functions)
        write_csv(run / "information_budget.csv", budgets)
        write_csv(run / "threshold_summary.csv", thresholds)
        validation = {"analytical_controls": controls, "numerical_stability_controls": numerical_controls,
                      "measurement_schema_version": MEASUREMENT_SCHEMA_VERSION,
                      "matrix_measurements_checked": len(matrices),
                      "frobenius_identities_passed": sum(r["frobenius_identity_passed"] for r in matrices),
                      "spectral_identities_passed": sum(r["spectral_identity_passed"] for r in matrices),
                      "monotonic_case_checks_passed": monotonic_passes, "all_passed": True,
                      "error_tolerance_policy": "64*float64_eps*max(m,n)*||A||F; zero for zero operator",
                      "rank_tolerance_policy": "8*float64_eps*max(m,n)*sigma1(A); same threshold for A and recovered"}
        write_json(run / "validation.json", validation)
        write_json(run / "stability_breakdowns.json", breakdowns(functions))
        representative_cases = make_figures(run, matrices, budgets, functions) if cfg["output"]["plots"] else []
        if cfg["output"]["plots"]:
            diagnostic_figure(run, functions)
        source_hashes = {p.relative_to(REPOSITORY).as_posix(): sha(p.read_bytes())
                         for p in sorted(PACKAGE.rglob("*"))
                         if p.is_file() and p.suffix in (".py", ".md", ".yaml") and "results" not in p.relative_to(PACKAGE).parts}
        manifest = {"experiment_id": cfg["experiment"]["id"], "correction_task_id": "CONN-005-002-A", "run_id": run_id,
                    "measurement_schema_version": MEASUREMENT_SCHEMA_VERSION,
                    "numerical_stability_policy": stability_policy(), "float64_machine_epsilon": EPS,
                    "reference_tolerance_formula": "64 * eps64 * max(m,n) * ||A||F * ||X||F",
                    "timestamp_utc": stamp.isoformat(), "git_branch": git("branch", "--show-current"),
                    "git_commit": git("rev-parse", "HEAD"),
                    "working_tree_status": git("status", "--porcelain=v1", "--untracked-files=all"),
                    "source_file_sha256": source_hashes, "python_version": sys.version,
                    "python_executable": sys.executable, "pytorch_version": torch.__version__,
                    "operating_system": platform.platform(),
                    "cpu": platform.processor() or os.environ.get("PROCESSOR_IDENTIFIER", platform.machine()),
                    "logical_cpu_count": os.cpu_count(), "numerical_backend": torch.__config__.show(),
                    "threads": torch.get_num_threads(), "interop_threads": torch.get_num_interop_threads(),
                    "precision": "torch.float64", "device": "cpu", "training": False,
                    "deterministic_algorithms": torch.are_deterministic_algorithms_enabled(),
                    "seed_usage": "configured seed recorded only; fixtures/codec use no RNG",
                    "dependencies": {n: importlib.metadata.version(n) for n in ("torch", "numpy", "PyYAML", "matplotlib")},
                    "configuration_sha256": sha(config_data),
                    "fixture_identifiers": sorted({r["case_id"] for r in matrices}),
                    "figure_representative_cases": representative_cases,
                    "artifact_hash_manifest": "checksums.sha256",
                    "checksum_policy": "all run files except checksums.sha256 itself; no circular hashes"}
        write_json(run / "manifest.json", manifest)
        summary = {"status": "completed", "experiment_id": cfg["experiment"]["id"],
                   "run_id": run_id, "matrix_cases": monotonic_passes, "matrix_measurements": len(matrices),
                   "functional_measurements": len(functions), "threshold_records": len(thresholds),
                   "all_analytical_controls_passed": controls["all_passed"],
                   "storage_expansion_measurements": sum(b["storage_reduction_percent"] < 0 for b in budgets),
                   "storage_reduction_percent_range": [min(b["storage_reduction_percent"] for b in budgets), max(b["storage_reduction_percent"] for b in budgets)],
                   "maximum_full_retention_frobenius_error": max(r["frobenius_error"] for r in matrices if r["retained_rank"] == min(r["rows"], r["columns"])),
                   "measurement_schema_version": MEASUREMENT_SCHEMA_VERSION, **stability_summary(functions),
                   "scope": "deterministic analytical CPU float64 baseline; no training, universal information bound, or corrected independent Ubuntu verification"}
        write_json(run / "summary.json", summary)
        report = (f"# CONN-005-002 measured baseline\n\nRun: `{run_id}`.\n\n"
                  f"{monotonic_passes} matrix cases; {len(matrices)} rank measurements; {len(functions)} functional population measurements.\n\n"
                  f"All four analytical controls and {len(matrices)} Frobenius/spectral identity pairs passed.\n\n"
                  f"Storage expanded in {summary['storage_expansion_measurements']} measurements. Reduction range: "
                  f"{summary['storage_reduction_percent_range'][0]:.6g}% to {summary['storage_reduction_percent_range'][1]:.6g}%.\n\n"
                  f"Maximum measured full-retention Frobenius error: {summary['maximum_full_retention_frobenius_error']:.9g}. "
                  "Theoretical truncation error at full retention is zero; measured residuals are floating-point error.\n\n"
                  "Control A measured (rank, Frobenius error, spectral error, energy fraction):\n\n"
                  + "\n".join(f"- {r['rank']}: {r['frobenius_error']:.9g}, {r['spectral_error']:.9g}, {r['energy_retained']:.9g}" for r in controls["control_a"])
                  + "\n\nControl B measured errors on e1/e2: " + str(controls["control_b"]["per_input_absolute_errors"])
                  + ". Control C maps distinct originals to the same collapsed operator; artificial full rank has nonzero reconstruction error.\n\n"
                  "Threshold summaries are minima within the sampled SVD encoding only. All ranks are evaluated when min(m,n)<=8. "
                  "Rank-dependent direction populations are diagnostics, not minima for a fixed population. "
                  "Zero-energy fractions and zero-rank ratios are undefined (blank CSV/JSON null). "
                  "Schema 2 functional relative ratios are undefined for every zero/near-zero reference, including exact absolute recovery.\n\n"
                  "Plots show one identified representative per family; full tables include every case. "
                  "Error axes use symlog with linear threshold 1e-14, preserving exact zeros. Undefined quantities are omitted.\n\n"
                  "Basis-input relative functional error equals relative Frobenius error. Worst-case unit-input error equals spectral error. "
                  "These equalities are not independent scientific evidence. Metadata bytes and serialization framing are separate; "
                  "serialized comparisons use equivalent dense framing. Python object overhead and compute costs are not measured.\n\n"
                  "See validation.json for controls and policies, manifest.json for source/environment identity, "
                  "and checksums.sha256 for artifact integrity. Corrected independent Ubuntu verification remains outstanding.\n\n"
                  "## Numerical stability policy and classifications\n\n"
                  "Policy 1: tau=64*eps64*max(m,n)*||A||F*||X||F, inclusive near-zero boundary. "
                  "Raw ratios and absolute errors remain available; only eligible ratios influence thresholds. "
                  "This conservative normwise screen can exclude genuine weak signals; it does not prove exact zero.\n\n"
                  + json.dumps(stability_summary(functions), indent=2, allow_nan=False)
                  + "\n\nBreakdowns by family, shape, retained rank, population, classification, and safety-factor sensitivity "
                  "are in stability_breakdowns.json. Eligible-only functional plots omit undefined ratios explicitly; "
                  "reference_norm_vs_relative_error.png displays positive-reference raw ratios and excluded counts. "
                  "The ten numerical stability controls, including all seven reported ranks, are in validation.json.\n")
        with (run / "report.md").open("x", encoding="utf-8", newline="\n") as stream:
            stream.write(report)
        lines = [f"{sha(p.read_bytes())}  {p.relative_to(run).as_posix()}" for p in sorted(run.rglob("*")) if p.is_file()]
        with (run / "checksums.sha256").open("x", encoding="utf-8", newline="\n") as stream:
            stream.write("\n".join(lines) + "\n")
        verify_artifacts(run)
        return run
    finally:
        torch.set_num_threads(old_threads)
        torch.use_deterministic_algorithms(old_deterministic, warn_only=old_warn_only)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, default=None)
    args = parser.parse_args()
    run = run_baseline(args.config, args.output_root)
    print(json.dumps({"run_directory": str(run), "verified_artifact_count": verify_artifacts(run)}))


if __name__ == "__main__":
    main()
