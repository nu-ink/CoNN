import json
import math

import pytest
import torch

from conn_experiment_05.core.fixtures import input_populations, make_fixture
from conn_experiment_05.core.metrics import functional_metrics
from conn_experiment_05.core.stability import classify_relative
from conn_experiment_05.core.svd_codec import decode, encode


def test_exact_zero_nonzero_and_zero_inputs():
    eye = torch.eye(2, dtype=torch.float64)
    zero = torch.zeros_like(eye)
    for a, ahat, inputs, status in ((zero, zero, eye, "zero_reference_exact"),
            (zero, eye, eye, "zero_reference_nonzero_error"), (eye, eye, zero, "zero_reference_exact")):
        row = functional_metrics(a, ahat, inputs)
        assert row["relative_error_status"] == status
        assert row["relative_functional_error"] is None and row["raw_relative_functional_error"] is None
        assert not row["relative_error_eligible"]
        assert row["reference_output_norm"] == 0
        json.dumps(row, allow_nan=False)


def test_near_zero_and_genuine_weak_signal_preserve_raw_ratio():
    a = torch.diag(torch.tensor([1., 1e-16], dtype=torch.float64))
    x = torch.eye(2, dtype=torch.float64)[:, 1:]
    row = functional_metrics(a, torch.zeros_like(a), x)
    assert row["relative_error_status"] == "near_zero_reference"
    assert 0 < row["reference_output_norm"] <= row["reference_tolerance"]
    assert row["absolute_functional_error"] == 1e-16
    assert row["raw_relative_functional_error"] == 1
    assert row["relative_functional_error"] is None and not row["relative_error_eligible"]
    exact = functional_metrics(a, a, x)
    assert exact["raw_relative_functional_error"] == 0 and exact["absolute_functional_error"] == 0
    assert exact["relative_functional_error"] is None


@pytest.mark.parametrize("rank", [2, 3, 6, 8, 16, 24, 30])
def test_seven_original_nullspace_cases(rank):
    a = make_fixture("M04", (64, 32))
    x = input_populations(a, rank)["discarded_reduced_right_directions"]
    row = functional_metrics(a, decode(encode(a, rank)), x)
    assert row["relative_error_status"] in ("near_zero_reference", "zero_reference_exact", "zero_reference_nonzero_error")
    assert not row["relative_error_eligible"] and row["relative_functional_error"] is None
    assert row["absolute_functional_error"] >= 0


def test_empty_population_all_undefined():
    a = torch.eye(2, dtype=torch.float64)
    row = functional_metrics(a, a, torch.empty((2, 0), dtype=torch.float64))
    assert row["relative_error_status"] == "empty_population" and row["input_count"] == 0
    for key in ("reference_output_norm", "reference_tolerance", "absolute_functional_error",
                "raw_relative_functional_error", "relative_functional_error"):
        assert row[key] is None


@pytest.mark.parametrize("kind", ["product", "difference", "ratio_overflow", "ratio_underflow", "tolerance_underflow"])
def test_unrepresentable_intermediates_rejected(kind):
    if kind == "ratio_overflow":
        with pytest.raises(FloatingPointError):
            classify_relative(1e308, 1e-308, 0)
    elif kind == "ratio_underflow":
        with pytest.raises(FloatingPointError):
            classify_relative(1e-308, 1e308, 0)
    else:
        eye = torch.eye(2, dtype=torch.float64)
        with pytest.raises(FloatingPointError):
            if kind == "product":
                functional_metrics(1e308 * eye, eye, 2 * eye)
            elif kind == "difference":
                functional_metrics(1e308 * eye, -1e308 * eye, eye)
            else:
                functional_metrics(1e-200 * eye, 1e-200 * eye, 1e-200 * eye)


@pytest.mark.parametrize("a_scale", [1e-100, 1e-50, 1e-10, 1., 1e10, 1e50, 1e100])
@pytest.mark.parametrize("x_scale", [1e-100, 1e-50, 1e-10, 1., 1e10, 1e50, 1e100])
def test_scaling_invariance_including_large_small_norm_range(a_scale, x_scale):
    a = a_scale * torch.eye(2, dtype=torch.float64)
    x = x_scale * torch.eye(2, dtype=torch.float64)
    row = functional_metrics(a, .5 * a, x)
    assert row["relative_error_status"] == "defined" and row["relative_error_eligible"]
    assert math.isclose(row["relative_functional_error"], .5, rel_tol=64 * torch.finfo(torch.float64).eps)
    assert row["reference_output_norm"] > 0 and math.isfinite(row["absolute_functional_error"])


@pytest.mark.parametrize("scale", [1e-100, 1e-50, 1e-10, 1., 1e10, 1e50, 1e100])
def test_weak_signal_classification_scales_with_both_operands(scale):
    a = scale * torch.diag(torch.tensor([1., 1e-16], dtype=torch.float64))
    x = scale * torch.eye(2, dtype=torch.float64)[:, 1:]
    row = functional_metrics(a, torch.zeros_like(a), x)
    assert row["relative_error_status"] == "near_zero_reference"
    assert row["raw_relative_functional_error"] == 1 and not row["relative_error_eligible"]
