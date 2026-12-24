"""Frozen functional measurement policy; independent of any recovery algorithm."""
import hashlib
import math

import torch

EPS = torch.finfo(torch.float64).eps
MEASUREMENT_SCHEMA_VERSION = 2


def stability_policy() -> dict:
    return {"policy_version": 1,
            "reference_tolerance": {"method": "scale_aware_frobenius", "safety_factor": 64,
                                    "dtype": "float64", "boundary": "inclusive"},
            "preserve_raw_relative_error": True,
            "exclude_near_zero_from_relative_thresholds": True,
            "record_reference_norm": True, "record_reference_tolerance": True}


def checked_norm(tensor: torch.Tensor, dim=None) -> torch.Tensor:
    """Preserve ordinary results; recover norm range only when ordinary norm loses it."""
    if not bool(torch.isfinite(tensor).all()):
        raise FloatingPointError("nonfinite functional intermediate")
    result = (torch.linalg.matrix_norm(tensor, ord="fro") if dim is None and tensor.ndim == 2
              else torch.linalg.vector_norm(tensor, dim=dim))
    magnitude = tensor.abs().amax(dim=dim) if dim is not None else tensor.abs().max()
    bad = (~torch.isfinite(result)) | ((result == 0) & (magnitude > 0))
    if bool(bad.any()):
        scale = torch.where(magnitude == 0, torch.ones_like(magnitude), magnitude)
        divisor = scale.unsqueeze(dim) if dim is not None else scale
        fallback = torch.linalg.vector_norm(tensor / divisor, dim=dim) * scale
        result = torch.where(bad, fallback, result)
    if not bool(torch.isfinite(result).all()) or bool(((result == 0) & (magnitude > 0)).any()):
        raise FloatingPointError("unrepresentable functional norm")
    return result


def positive_product(*values: float) -> float:
    if any(not math.isfinite(v) or v < 0 for v in values):
        raise FloatingPointError("invalid tolerance operands")
    if any(v == 0 for v in values):
        return 0.0
    mantissa, exponent = 1.0, 0
    for value in values:
        part, shift = math.frexp(value)
        mantissa *= part
        exponent += shift
    try:
        result = math.ldexp(mantissa, exponent)
    except OverflowError as exc:
        raise FloatingPointError("reference tolerance overflow") from exc
    if result == 0 or not math.isfinite(result):
        raise FloatingPointError("reference tolerance outside float64 range")
    return result


def reference_tolerance(operator_norm: float, input_norm: float, m: int, n: int,
                        safety_factor: float = 64) -> float:
    """Other multipliers are for explicit sensitivity analysis, never runner configuration."""
    if type(m) is not int or type(n) is not int or min(m, n) < 1:
        raise ValueError("positive operator dimensions required")
    if not math.isfinite(safety_factor) or safety_factor <= 0:
        raise ValueError("positive finite safety factor required")
    return positive_product(safety_factor * EPS * max(m, n), operator_norm, input_norm)


def classify_relative(error: float, reference: float, tolerance: float) -> dict:
    if any(not math.isfinite(v) or v < 0 for v in (error, reference, tolerance)):
        raise FloatingPointError("invalid functional scalar intermediate")
    raw = None
    if reference == 0:
        status = "zero_reference_exact" if error == 0 else "zero_reference_nonzero_error"
    else:
        raw = error / reference
        if not math.isfinite(raw) or (error > 0 and raw == 0):
            raise FloatingPointError("relative ratio outside float64 range")
        status = "near_zero_reference" if reference <= tolerance else "defined"
    eligible = status == "defined"
    return {"raw_relative_functional_error": raw,
            "relative_functional_error": raw if eligible else None,
            "relative_error_status": status, "relative_error_eligible": eligible}


def tensor_fingerprint(tensor: torch.Tensor) -> str:
    """Evaluator provenance only; never supplied to the decoder or charged as retained state."""
    # Explicit little-endian bytes for comparable fingerprints on little/big-endian hosts.
    data = tensor.detach().contiguous().numpy().astype("<f8", copy=False).tobytes()
    return hashlib.sha256(str(tuple(tensor.shape)).encode() + b":float64:" + data).hexdigest()


def validate_functional_record(row: dict) -> None:
    """Validate schema semantics when consuming tables, not only when producing them."""
    if row["measurement_schema_version"] != MEASUREMENT_SCHEMA_VERSION or type(row["relative_error_eligible"]) is not bool:
        raise ValueError("unsupported functional schema or invalid eligibility")
    if type(row["input_count"]) is not int or row["input_count"] < 0:
        raise ValueError("invalid input count")
    errors = row["per_input_absolute_errors"]
    if not isinstance(errors, list) or len(errors) != row["input_count"] or any(
            type(e) not in (float, int) or not math.isfinite(e) or e < 0 for e in errors):
        raise ValueError("invalid individual functional errors")
    if row["input_count"] == 0:
        if (row["relative_error_status"] != "empty_population" or row["relative_error_eligible"]
                or any(row[k] is not None for k in ("absolute_functional_error", "reference_output_norm",
                    "input_frobenius_norm", "operator_frobenius_norm", "reference_tolerance",
                    "raw_relative_functional_error", "relative_functional_error"))):
            raise ValueError("inconsistent empty population")
        return
    expected = classify_relative(row["absolute_functional_error"], row["reference_output_norm"], row["reference_tolerance"])
    if any(row[key] != value for key, value in expected.items()):
        raise ValueError("inconsistent functional classification/eligibility/ratio")
    if any(not math.isfinite(row[k]) or row[k] < 0 for k in ("operator_frobenius_norm", "input_frobenius_norm")):
        raise ValueError("invalid recorded norms")
    tolerance = reference_tolerance(row["operator_frobenius_norm"], row["input_frobenius_norm"], row["rows"], row["columns"])
    if tolerance != row["reference_tolerance"]:
        raise ValueError("recorded reference tolerance disagrees with frozen policy")
