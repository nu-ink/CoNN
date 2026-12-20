import math

import pytest
import torch

from conn_experiment_05.core.stability import EPS, classify_relative, reference_tolerance


def test_reference_tolerance_formula_and_arithmetic_bound_comparison():
    a, x, m, n = 4., 3., 64, 32
    tau = reference_tolerance(a, x, m, n)
    assert tau == 64 * EPS * max(m, n) * a * x
    gamma = n * (EPS / 2) / (1 - n * EPS / 2)
    assert tau > gamma * a * x


def test_inclusive_boundary_with_adjacent_representable_values():
    tau = reference_tolerance(1., 1., 2, 2)
    refs = [0., math.nextafter(tau, 0), tau, math.nextafter(tau, math.inf), 100 * tau]
    statuses = [classify_relative(0., ref, tau)["relative_error_status"] for ref in refs]
    assert statuses == ["zero_reference_exact", "near_zero_reference", "near_zero_reference", "defined", "defined"]


def test_no_absolute_floor_and_avoidable_overflow():
    assert reference_tolerance(1e-100, 1., 2, 2) < 1e-100
    # The norm product overflows naively, but the final tolerance is representable.
    assert math.isfinite(reference_tolerance(1e160, 1e160, 2, 2))


@pytest.mark.parametrize("values", [(float("nan"), 1), (float("inf"), 1), (-1, 1), (1e-200, 1e-200)])
def test_invalid_or_unrepresentable_tolerance(values):
    with pytest.raises(FloatingPointError):
        reference_tolerance(*values, 2, 2)


@pytest.mark.parametrize("error,reference,tolerance", [(-1, 1, 1), (1, -1, 1), (1, 1, -1), (1, float("inf"), 1)])
def test_classifier_rejects_invalid_scalars(error, reference, tolerance):
    with pytest.raises(FloatingPointError):
        classify_relative(error, reference, tolerance)
