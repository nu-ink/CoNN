"""Explicit numerical controls and reporting for functional measurement schema 2."""
from collections import Counter
import math

import torch

from ..core.fixtures import input_populations, make_fixture
from ..core.metrics import functional_metrics
from ..core.stability import EPS, classify_relative, reference_tolerance, stability_policy
from ..core.svd_codec import decode, encode


def stability_summary(rows: list[dict]) -> dict:
    counts = Counter(r["relative_error_status"] for r in rows)
    eligible = [r["relative_functional_error"] for r in rows if r["relative_error_eligible"]]
    raw = [r["raw_relative_functional_error"] for r in rows if r["raw_relative_functional_error"] is not None]
    assert sum(counts.values()) == len(rows)
    return {"relative_error_status_counts": dict(sorted(counts.items())),
            "eligible_relative_measurements": len(eligible), "excluded_relative_measurements": len(rows) - len(eligible),
            "near_zero_reference_measurements": counts["near_zero_reference"],
            "zero_reference_exact_measurements": counts["zero_reference_exact"],
            "zero_reference_nonzero_error_measurements": counts["zero_reference_nonzero_error"],
            "empty_population_measurements": counts["empty_population"],
            "maximum_eligible_relative_error": max(eligible, default=None),
            "maximum_raw_relative_error": max(raw, default=None), "numerical_stability_policy": stability_policy()}


def breakdowns(rows: list[dict]) -> dict:
    result = {}
    for dimension in ("family_id", "shape", "retained_rank", "population", "relative_error_status"):
        groups = {}
        for row in rows:
            value = f'{row["rows"]}x{row["columns"]}' if dimension == "shape" else str(row[dimension])
            groups.setdefault(value, []).append(row)
        result[dimension] = {key: {"measurement_count": len(group), **stability_summary(group)}
                             for key, group in sorted(groups.items())}
    sensitivity = {}
    for factor in (1, 8, 32, 64, 128):
        counts = Counter()
        for row in rows:
            if row["input_count"] == 0:
                status = "empty_population"
            else:
                tolerance = reference_tolerance(row["operator_frobenius_norm"], row["input_frobenius_norm"],
                                                row["rows"], row["columns"], factor)
                status = classify_relative(row["absolute_functional_error"], row["reference_output_norm"], tolerance)["relative_error_status"]
            counts[status] += 1
        sensitivity[str(factor)] = dict(sorted(counts.items()))
    result["safety_multiplier_sensitivity"] = sensitivity
    return result


def stability_controls() -> dict:
    identity = torch.eye(2, dtype=torch.float64)
    zero = torch.zeros_like(identity)
    results = {"A_exact_zero": functional_metrics(zero, zero, identity),
               "B_zero_nonzero_error": functional_metrics(zero, identity, identity)}
    weak = torch.diag(torch.tensor([1., 1e-16], dtype=torch.float64))
    results["C_near_zero"] = functional_metrics(weak, zero, identity[:, 1:])
    results["H_genuine_weak_signal"] = {"small_singular_value": 1e-16,
        "measurement": functional_metrics(weak, weak, identity[:, 1:]),
        "arithmetic_gamma_n_componentwise_bound": (2 * EPS / 2) / (1 - 2 * EPS / 2) * 1e-16,
        "interpretation": "nonzero exact signal conservatively excluded; no claim that arithmetic destroyed it"}
    results["D_small_operator"] = functional_metrics(1e-100 * identity, zero, identity)
    results["E_large_operator"] = functional_metrics(1e100 * identity, zero, identity)
    matrix = make_fixture("M04", (64, 32))
    null_rows = []
    for rank in (2, 3, 6, 8, 16, 24, 30):
        inputs = input_populations(matrix, rank)["discarded_reduced_right_directions"]
        record = functional_metrics(matrix, decode(encode(matrix, rank)), inputs)
        null_rows.append({"retained_rank": rank, **record})
    results["F_seven_nullspace_controls"] = null_rows
    boundary = reference_tolerance(1., 1., 2, 2)
    results["G_boundary"] = [{"reference": r, **classify_relative(0., r, boundary)}
                             for r in (0., math.nextafter(boundary, 0.), boundary,
                                       math.nextafter(boundary, math.inf), boundary * 100)]
    fixed = functional_metrics(matrix, decode(encode(matrix, 2)), torch.eye(32, dtype=torch.float64))
    results["I_fixed_vs_svd_inputs"] = {"fixed": fixed, "svd_derived": null_rows[0],
        "localization": "input/output fingerprints recorded; original Ubuntu intermediates unavailable, cause unresolved"}
    scales = (1e-100, 1e-50, 1e-10, 1., 1e10, 1e50, 1e100)
    results["J_scale_invariance"] = []
    for a_scale in scales:
        for x_scale in scales:
            metric = functional_metrics(a_scale * identity, .5 * a_scale * identity, x_scale * identity)
            if metric["relative_error_status"] != "defined" or not math.isclose(metric["relative_functional_error"], .5, rel_tol=64 * EPS):
                raise ArithmeticError("scale-invariance control failed")
            results["J_scale_invariance"].append({"operator_scale": a_scale, "input_scale": x_scale,
                                                 "status": metric["relative_error_status"],
                                                 "raw_ratio": metric["raw_relative_functional_error"]})
    passed = (results["A_exact_zero"]["relative_error_status"] == "zero_reference_exact"
        and results["B_zero_nonzero_error"]["relative_error_status"] == "zero_reference_nonzero_error"
        and results["C_near_zero"]["relative_error_status"] == "near_zero_reference"
        and results["D_small_operator"]["relative_error_eligible"] and results["E_large_operator"]["relative_error_eligible"]
        and all(r["relative_error_status"] in ("near_zero_reference", "zero_reference_exact", "zero_reference_nonzero_error") for r in null_rows)
        and [r["relative_error_status"] for r in results["G_boundary"]] == ["zero_reference_exact", "near_zero_reference", "near_zero_reference", "defined", "defined"])
    results["all_passed"] = passed
    if not passed:
        raise ArithmeticError("numerical stability control failed")
    return results


def diagnostic_figure(run, rows):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, axes = plt.subplots(1, 2, figsize=(12, 5), constrained_layout=True)
    for status, color in (("defined", "#0072B2"), ("near_zero_reference", "#D55E00")):
        group = [r for r in rows if r["relative_error_status"] == status]
        axes[0].scatter([r["reference_output_norm"] for r in group],
                        [r["raw_relative_functional_error"] for r in group], s=12, alpha=.55,
                        color=color, label=f"{status} (n={len(group)})")
    axes[0].set_xscale("log")
    axes[0].set_yscale("symlog", linthresh=1e-14)
    axes[0].set(title="Positive references: raw ratios remain visible", xlabel="Reference output Frobenius norm", ylabel="Raw relative functional error")
    axes[0].legend(fontsize=8)
    counts = Counter(r["relative_error_status"] for r in rows if not r["relative_error_eligible"])
    axes[1].bar(range(len(counts)), list(counts.values()), color="#999999")
    axes[1].set_xticks(range(len(counts)), list(counts), rotation=30, ha="right", fontsize=8)
    axes[1].set(title="Excluded measurements, including undefined ratios", ylabel="Measurement count")
    fig.suptitle("Reference magnitude and relative-error eligibility (all families and shapes)")
    fig.savefig(run / "figures" / "reference_norm_vs_relative_error.png", dpi=200)
    plt.close(fig)
