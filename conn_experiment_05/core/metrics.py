"""Evaluation may inspect both operators. The codec decoder never calls this module."""
import torch

from .svd_codec import validate_matrix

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
        return {"input_count": 0, "per_input_absolute_errors": [], "absolute_functional_error": None,
                "relative_functional_error": None, "relative_error_status": "empty_population"}
    outputs = original @ inputs
    difference = outputs - recovered @ inputs
    errors = torch.linalg.vector_norm(difference, dim=0)
    error = float(torch.linalg.matrix_norm(difference, ord="fro"))
    reference = float(torch.linalg.matrix_norm(outputs, ord="fro"))
    relative, status = relative_error(error, reference)
    return {"input_count": inputs.shape[1], "per_input_absolute_errors": errors.tolist(),
            "absolute_functional_error": error, "relative_functional_error": relative,
            "relative_error_status": status}
