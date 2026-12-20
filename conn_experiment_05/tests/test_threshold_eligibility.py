import copy

import pytest
import torch

from conn_experiment_05.core.metrics import functional_metrics
from conn_experiment_05.experiments.run_svd_baseline import threshold_rows


def record(a, ahat, k):
    return {"case_id": "control", "family_id": "validation", "rows": 2, "columns": 2,
            "retained_rank": k, "population": "standard_basis",
            **functional_metrics(a, ahat, torch.eye(2, dtype=torch.float64))}


def test_no_eligible_exact_absolute_recovery_has_no_relative_minimum():
    zero = torch.zeros((2, 2), dtype=torch.float64)
    rows = [record(zero, zero, k) for k in range(3)]
    budgets = [{"case_id": "control", "retained_rank": k, "total_retained_bytes": 10 + k} for k in range(3)]
    result = threshold_rows(rows, budgets, {"functional_error_thresholds": [.1]})[0]
    assert result["threshold_evaluation_status"] == "no_eligible_measurements"
    assert not result["threshold_met"] and result["minimum_observed_retained_rank"] is None
    assert result["minimum_observed_total_bytes"] is None
    assert result["eligible_measurement_count"] == 0 and result["excluded_measurement_count"] == 3
    assert result["zero_reference_count"] == 3


def test_mixed_group_minimum_recalculated_from_eligible_only():
    eye, zero = torch.eye(2, dtype=torch.float64), torch.zeros((2, 2), dtype=torch.float64)
    rows = [record(zero, zero, 0), record(eye, .5 * eye, 1), record(eye, eye, 2)]
    budgets = [{"case_id": "control", "retained_rank": k, "total_retained_bytes": 10 + k} for k in range(3)]
    results = threshold_rows(rows, budgets, {"functional_error_thresholds": [.1, .6]})
    assert [r["minimum_observed_retained_rank"] for r in results] == [2, 1]
    assert all(r["eligible_measurement_count"] == 2 and r["excluded_measurement_count"] == 1 for r in results)
    failed = threshold_rows(rows[1:2], budgets, {"functional_error_thresholds": [.1]})[0]
    assert failed["threshold_evaluation_status"] == "not_met" and not failed["threshold_met"]


def test_inconsistent_eligibility_and_duplicates_rejected():
    eye = torch.eye(2, dtype=torch.float64)
    row = record(eye, eye, 1)
    budgets = [{"case_id": "control", "retained_rank": 1, "total_retained_bytes": 100}]
    cfg = {"functional_error_thresholds": [.1]}
    bad = copy.deepcopy(row)
    bad["relative_error_eligible"] = False
    with pytest.raises(ValueError, match="inconsistent"):
        threshold_rows([bad], budgets, cfg)
    with pytest.raises(ValueError, match="duplicate"):
        threshold_rows([row, row], budgets, cfg)
