import pytest
import torch

from conn_experiment_05.core.fixtures import FAMILIES, compatible_families, make_fixture, orthogonal_basis
from conn_experiment_05.core.metrics import error_tolerance, numerical_metrics
from conn_experiment_05.core.svd_codec import decode, encode


@pytest.mark.parametrize("family", list(FAMILIES))
def test_deterministic_fixture_without_rng(family):
    shape = (3, 5) if family == "M09" else (2, 2) if family.startswith("M12") else (8, 8)
    before = torch.get_rng_state().clone()
    a = make_fixture(family, shape)
    b = make_fixture(family, shape)
    assert torch.equal(a, b) and torch.equal(before, torch.get_rng_state())
    assert a.shape == shape and a.dtype == torch.float64 and a.device.type == "cpu"


@pytest.mark.parametrize("shape", [(4, 4), (4, 7), (7, 4)])
def test_all_families_svd_identities_and_monotonicity(shape):
    for family in compatible_families(shape):
        a = make_fixture(family, shape)
        previous_error, previous_energy = float("inf"), 0.
        for k in range(min(shape) + 1):
            m = numerical_metrics(a, decode(encode(a, k)), k)
            assert m["frobenius_identity_passed"] and m["spectral_identity_passed"]
            assert m["theoretical_frobenius_error"] <= previous_error + error_tolerance(a)
            previous_error = m["theoretical_frobenius_error"]
            if m["retained_spectral_energy"] is not None:
                assert previous_energy <= m["retained_spectral_energy"] + 1e-14
                previous_energy = m["retained_spectral_energy"]


@pytest.mark.parametrize("family,rank", [("M03", 1), ("M04", 2), ("M11", 3)])
def test_dense_low_rank_exact_recovery(family, rank):
    a = make_fixture(family, (8, 12))
    m = numerical_metrics(a, decode(encode(a, rank)), rank)
    assert m["original_numerical_rank"] == rank
    assert m["frobenius_error"] <= error_tolerance(a)


def test_orthogonal_basis_and_repeated_spectrum():
    q = orthogonal_basis(16)
    assert float(torch.linalg.matrix_norm(q.T @ q - torch.eye(16, dtype=torch.float64))) < 1e-13
    a = make_fixture("M08", (8, 8))
    assert torch.equal(torch.linalg.svdvals(a)[:2], torch.tensor([4., 4.], dtype=torch.float64))
    assert numerical_metrics(a, decode(encode(a, 1)), 1)["spectral_error"] == 4


def test_ill_conditioned_matrix_and_null_case():
    a = make_fixture("M10", (16, 16))
    assert float(torch.linalg.svdvals(a)[-1]) == pytest.approx(1e-14)
    assert numerical_metrics(a, decode(encode(a, 16)), 16)["frobenius_identity_passed"]
    zero = make_fixture("M01", (3, 5))
    assert torch.equal(decode(encode(zero, 3)), zero)


@pytest.mark.parametrize("family,shape", [("unknown", (2, 2)), ("M02", (2, 3)),
    ("M09", (2, 2)), ("M12A", (3, 3)), ("M01", (0, 2))])
def test_incompatible_shapes(family, shape):
    with pytest.raises(ValueError):
        make_fixture(family, shape)
