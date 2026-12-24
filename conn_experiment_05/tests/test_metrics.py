import math

import pytest
import torch

from conn_experiment_05.core.fixtures import input_populations, make_fixture
from conn_experiment_05.core.metrics import EPS, error_tolerance, functional_metrics, numerical_metrics
from conn_experiment_05.core.svd_codec import decode, encode


@pytest.mark.parametrize("k,fro,spectral,energy", [
    (0, math.sqrt(21), 4, 0), (1, math.sqrt(5), 2, 16 / 21), (2, 1, 1, 20 / 21), (3, 0, 0, 1)])
def test_control_a_analytical_identities(k, fro, spectral, energy):
    a = torch.diag(torch.tensor([4., 2., 1.], dtype=torch.float64))
    m = numerical_metrics(a, decode(encode(a, k)), k)
    assert abs(m["frobenius_error"] - fro) <= error_tolerance(a)
    assert abs(m["spectral_error"] - spectral) <= error_tolerance(a)
    assert abs(m["retained_spectral_energy"] - energy) <= 64 * EPS
    assert m["frobenius_identity_passed"] and m["spectral_identity_passed"]
    assert abs(m["frobenius_error"] ** 2 - fro ** 2) <= error_tolerance(a) * max(1, fro * 2)


def test_retained_discarded_and_restricted_inputs_control_b():
    a = torch.diag(torch.tensor([10., 1.], dtype=torch.float64))
    recovered = decode(encode(a, 1))
    pops = input_populations(a, 1)
    basis = functional_metrics(a, recovered, pops["standard_basis"])
    assert basis["per_input_absolute_errors"] == [0., 1.]
    assert functional_metrics(a, recovered, pops["retained_right_directions"])["absolute_functional_error"] == 0
    assert functional_metrics(a, recovered, pops["discarded_reduced_right_directions"])["absolute_functional_error"] == 1
    assert functional_metrics(a, recovered, pops["restricted_first_coordinates"])["absolute_functional_error"] == 0
    structural = numerical_metrics(a, recovered, 1)
    assert structural["original_numerical_rank"] == 2
    assert structural["reconstructed_numerical_rank"] == 1
    assert structural["rank_difference"] == -1 and structural["rank_recovery_ratio"] == .5


def test_worst_case_spectral_equivalence_and_basis_equivalence():
    a = make_fixture("M09", (4, 7))
    recovered = decode(encode(a, 2))
    m = numerical_metrics(a, recovered, 2)
    _, _, vh = torch.linalg.svd(a - recovered, full_matrices=False)
    worst = functional_metrics(a, recovered, vh[:1].T)
    assert abs(worst["absolute_functional_error"] - m["worst_case_unit_input_error"]) <= error_tolerance(a)
    basis = functional_metrics(a, recovered, torch.eye(7, dtype=torch.float64))
    assert abs(basis["relative_functional_error"] - m["relative_frobenius_error"]) <= 64 * EPS


def test_zero_denominator_policies_and_empty_population():
    zero = torch.zeros((2, 2), dtype=torch.float64)
    eye = torch.eye(2, dtype=torch.float64)
    m = numerical_metrics(zero, zero, 0)
    assert m["rank_recovery_ratio"] is None and m["retained_spectral_energy"] is None
    assert m["relative_frobenius_error"] == 0 and m["rank_ratio_status"] == "zero_original_rank"
    # Functional schema 2: exact absolute recovery does not define a 0/0 ratio.
    exact = functional_metrics(zero, zero, eye)
    assert exact["relative_functional_error"] is None and not exact["relative_error_eligible"]
    result = functional_metrics(zero, eye, eye)
    assert result["relative_functional_error"] is None and result["relative_error_status"] == "zero_reference_nonzero_error"
    result = functional_metrics(eye, eye, torch.empty((2, 0), dtype=torch.float64))
    assert result["input_count"] == 0 and result["relative_error_status"] == "empty_population"


@pytest.mark.parametrize("scale", [1e-100, 1., 1e100])
def test_scale_aware_identities(scale):
    a = scale * torch.diag(torch.tensor([4., 2., 1.], dtype=torch.float64))
    m = numerical_metrics(a, decode(encode(a, 1)), 1)
    assert m["frobenius_identity_passed"] and m["spectral_identity_passed"]
    assert abs(m["relative_frobenius_error"] - math.sqrt(5 / 21)) < 1e-14


@pytest.mark.parametrize("inputs", [torch.ones((3, 1), dtype=torch.float64), torch.ones((2, 1)),
    torch.tensor([[float("nan")], [1.]], dtype=torch.float64), torch.ones(2, dtype=torch.float64)])
def test_invalid_functional_inputs(inputs):
    a = torch.eye(2, dtype=torch.float64)
    with pytest.raises(ValueError):
        functional_metrics(a, a, inputs)


def test_shape_mismatch_and_invalid_rank():
    a = torch.eye(2, dtype=torch.float64)
    with pytest.raises(ValueError):
        numerical_metrics(a, torch.eye(3, dtype=torch.float64), 1)
    with pytest.raises(ValueError):
        numerical_metrics(a, a, 3)
