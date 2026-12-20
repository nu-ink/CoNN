"""Evaluation may inspect both operators. The codec decoder never calls this module."""
import torch

from .svd_codec import validate_matrix
from .stability import (MEASUREMENT_SCHEMA_VERSION, checked_norm, classify_relative,
                        reference_tolerance, tensor_fingerprint)

EPS = torch.finfo(torch.float64).eps


def error_tolerance(matrix: torch.Tensor) -> float:
    """64 eps * largest dimension * Frobenius magnitude (zero for the zero operator)."""
    return 64 * EPS * max(matrix.shape) * float(torch.linalg.matrix_norm(matrix, ord="fro"))


def relative_error(error: float, reference: float) -> tuple[float | None, str]:
    if reference == 0:
        return (0.0, "zero_reference_exact") if error == 0 else (None, "zero_reference_nonzero_error")
    return error / reference, "defined"


def numerical_metrics(original: torch.Tensor, recovered: torch.Tensor, retained_rank: int) -> dict:
    validate_matrix(original)
    validate_matrix(recovered)
    if original.shape != recovered.shape:
        raise ValueError("operator shape mismatch")
    if type(retained_rank) is not int or not 0 <= retained_rank <= min(original.shape):
        raise ValueError("invalid retained rank")
    s = torch.linalg.svdvals(original)
    sr = torch.linalg.svdvals(recovered)
    # The SAME absolute threshold is applied to both operators.
    rank_tol = 8 * EPS * max(original.shape) * float(s[0])
    rank_a = int((s > rank_tol).sum())
    rank_r = int((sr > rank_tol).sum())
    difference = original - recovered
    fro = float(torch.linalg.matrix_norm(difference, ord="fro"))
    spectral = float(torch.linalg.matrix_norm(difference, ord=2))
    norm = float(torch.linalg.matrix_norm(original, ord="fro"))
    rel, rel_status = relative_error(fro, norm)
    energy = float((s / s[0]).square().sum()) if float(s[0]) else 0.0
    retained_energy = float((s[:retained_rank] / s[0]).square().sum()) / energy if energy else None
    theoretical_fro = float(torch.linalg.vector_norm(s[retained_rank:]))
    theoretical_spectral = float(s[retained_rank]) if retained_rank < len(s) else 0.0
    tol = error_tolerance(original)
    return {"original_numerical_rank": rank_a, "requested_retained_rank": retained_rank,
            "reconstructed_numerical_rank": rank_r, "rank_difference": rank_r - rank_a,
            "rank_recovery_ratio": rank_r / rank_a if rank_a else None,
            "rank_ratio_status": "defined" if rank_a else "zero_original_rank",
            "rank_absolute_tolerance": rank_tol, "frobenius_error": fro,
            "relative_frobenius_error": rel, "relative_error_status": rel_status,
            "spectral_error": spectral, "worst_case_unit_input_error": spectral,
            "retained_spectral_energy": retained_energy,
            "energy_status": "defined" if energy else "zero_original_energy",
            "theoretical_frobenius_error": theoretical_fro,
            "theoretical_spectral_error": theoretical_spectral,
            "validation_absolute_tolerance": tol,
            "frobenius_identity_passed": abs(fro - theoretical_fro) <= tol,
            "spectral_identity_passed": abs(spectral - theoretical_spectral) <= tol}


def functional_metrics(original: torch.Tensor, recovered: torch.Tensor, inputs: torch.Tensor) -> dict:
    validate_matrix(original)
    validate_matrix(recovered)
    if original.shape != recovered.shape:
        raise ValueError("operator shape mismatch")
    if (not isinstance(inputs, torch.Tensor) or inputs.ndim != 2
            or inputs.shape[0] != original.shape[1] or inputs.dtype != torch.float64
            or inputs.device.type != "cpu" or inputs.layout != torch.strided
            or not bool(torch.isfinite(inputs).all())):
        raise ValueError("inputs must be finite CPU float64 columns with matching dimension")
    if inputs.shape[1] == 0:
        return {"measurement_schema_version": MEASUREMENT_SCHEMA_VERSION,
                "input_count": 0, "per_input_absolute_errors": [], "absolute_functional_error": None,
                "reference_output_norm": None, "input_frobenius_norm": None,
                "operator_frobenius_norm": None, "reference_tolerance": None,
                "raw_relative_functional_error": None, "relative_functional_error": None,
                "relative_error_status": "empty_population", "relative_error_eligible": False,
                "operator_sha256": tensor_fingerprint(original),
                "input_sha256": tensor_fingerprint(inputs), "reference_output_sha256": None,
                "reconstructed_output_sha256": None}
    outputs = original @ inputs
    reconstructed_outputs = recovered @ inputs
    difference = outputs - reconstructed_outputs
    # Validate outputs separately: subtraction must not mask an invalid intermediate.
    if not bool(torch.isfinite(outputs).all()) or not bool(torch.isfinite(reconstructed_outputs).all()):
        raise FloatingPointError("nonfinite functional output")
    errors = checked_norm(difference, dim=0)
    error = float(checked_norm(difference))
    reference = float(checked_norm(outputs))
    operator_norm = float(checked_norm(original))
    input_norm = float(checked_norm(inputs))
    tolerance = reference_tolerance(operator_norm, input_norm, *original.shape)
    return {"measurement_schema_version": MEASUREMENT_SCHEMA_VERSION,
            "input_count": inputs.shape[1], "per_input_absolute_errors": errors.tolist(),
            "absolute_functional_error": error, "reference_output_norm": reference,
            "input_frobenius_norm": input_norm, "operator_frobenius_norm": operator_norm,
            "reference_tolerance": tolerance, **classify_relative(error, reference, tolerance),
            "operator_sha256": tensor_fingerprint(original), "input_sha256": tensor_fingerprint(inputs),
            "reference_output_sha256": tensor_fingerprint(outputs),
            "reconstructed_output_sha256": tensor_fingerprint(reconstructed_outputs)}
