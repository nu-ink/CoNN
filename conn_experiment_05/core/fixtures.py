"""Analytical fixtures and evaluation populations; no RNG or source regeneration keys."""
import math

import torch

FAMILIES = {"M01": "zero", "M02": "identity", "M03": "rank_one", "M04": "rank_two",
            "M05": "diagonal", "M06": "geometric_spectrum", "M07": "slow_spectrum",
            "M08": "repeated_spectrum", "M09": "rectangular", "M10": "ill_conditioned",
            "M11": "dense_low_rank", "M12A": "collision_a", "M12B": "collision_b"}


def orthogonal_basis(n: int) -> torch.Tensor:
    """Orthonormal DCT-II columns; deterministic and dense, with no RNG."""
    i = torch.arange(n, dtype=torch.float64)[:, None]
    j = torch.arange(n, dtype=torch.float64)[None, :]
    q = math.sqrt(2 / n) * torch.cos(math.pi * (i + .5) * j / n)
    q[:, 0] /= math.sqrt(2)
    return q


def make_fixture(family: str, shape: tuple[int, int]) -> torch.Tensor:
    if family not in FAMILIES:
        raise ValueError("unknown fixture family")
    if len(shape) != 2 or any(type(d) is not int or d < 1 for d in shape):
        raise ValueError("positive matrix shape required")
    m, n = shape
    p = min(shape)
    if family == "M02" and m != n:
        raise ValueError("identity fixture requires square shape")
    if family == "M09" and m == n:
        raise ValueError("rectangular fixture requires unequal dimensions")
    if family.startswith("M12"):
        if shape != (2, 2):
            raise ValueError("collision fixtures require shape (2, 2)")
        return torch.diag(torch.tensor([4., 1. if family == "M12A" else 2.], dtype=torch.float64))
    t = torch.arange(p, dtype=torch.float64)
    if family == "M01":
        s = torch.zeros(p, dtype=torch.float64)
    elif family == "M02":
        s = torch.ones(p, dtype=torch.float64)
    elif family in ("M03", "M04", "M11"):
        r = min(p, {"M03": 1, "M04": 2, "M11": 3}[family])
        s = torch.zeros(p, dtype=torch.float64)
        s[:r] = 4 / (torch.arange(r, dtype=torch.float64) + 1)
    elif family == "M06":
        s = .5 ** t
    elif family == "M07":
        s = 1 / (t + 1)
    elif family == "M08":
        s = 4 / (torch.floor(t / 2) + 1)
    elif family == "M10":
        s = torch.logspace(0, -14, p, dtype=torch.float64)
    else:
        s = p - t
    if family in ("M03", "M04", "M09", "M11"):
        return (orthogonal_basis(m)[:, :p] * s) @ orthogonal_basis(n)[:, :p].T
    matrix = torch.zeros((m, n), dtype=torch.float64)
    matrix[torch.arange(p), torch.arange(p)] = s
    return matrix


def compatible_families(shape: tuple[int, int]) -> list[str]:
    return [f for f in FAMILIES if not (f == "M02" and shape[0] != shape[1])
            and not (f == "M09" and shape[0] == shape[1])
            and not (f.startswith("M12") and shape != (2, 2))]


def input_populations(matrix: torch.Tensor, rank: int) -> dict[str, torch.Tensor]:
    """Source-derived directions are evaluator-only and never passed to decode."""
    n = matrix.shape[1]
    basis = torch.eye(n, dtype=torch.float64)
    _, _, vh = torch.linalg.svd(matrix, full_matrices=False)
    alternating = 1 - 2 * (torch.arange(n, dtype=torch.float64) % 2)
    return {"standard_basis": basis,
            "normalized_ones": torch.ones((n, 1), dtype=torch.float64) / math.sqrt(n),
            "alternating_signs": alternating[:, None] / math.sqrt(n),
            "retained_right_directions": vh[:rank].T.contiguous(),
            "discarded_reduced_right_directions": vh[rank:].T.contiguous(),
            "restricted_first_coordinates": basis[:, :max(1, n // 4)]}
