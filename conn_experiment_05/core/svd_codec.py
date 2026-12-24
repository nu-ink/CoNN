"""A decoder whose sole input is compact retained factors and public shape metadata."""
from __future__ import annotations

from dataclasses import dataclass
import json
import math
import struct

import torch

MAGIC = b"CONNSVD1"
DTYPE = "float64"
VERSION = 1


def validate_matrix(matrix: torch.Tensor) -> None:
    if not isinstance(matrix, torch.Tensor):
        raise TypeError("matrix must be a torch.Tensor")
    if matrix.layout != torch.strided or matrix.device.type != "cpu" or matrix.dtype != torch.float64:
        raise ValueError("only strided CPU float64 tensors are supported")
    if matrix.ndim != 2 or min(matrix.shape) < 1:
        raise ValueError("matrix must be nonempty and two-dimensional")
    if not bool(torch.isfinite(matrix).all()):
        raise ValueError("matrix must contain only finite values")


@dataclass(frozen=True)
class RetainedState:
    """Frozen fields, mutable tensors. Validate again at every consumption boundary.

    No original, residual, discarded components, seed, or source identifier is stored.
    The encoder owns compact detached copies; callers must not mutate those tensors
    during decoding/serialization. This is an API boundary, not a Python sandbox.
    """

    u: torch.Tensor
    s: torch.Tensor
    vh: torch.Tensor
    original_shape: tuple[int, int]
    retained_rank: int
    dtype: str = DTYPE
    format_version: int = VERSION

    def __post_init__(self) -> None:
        validate_state(self)


def validate_state(state: RetainedState) -> None:
    if not isinstance(state, RetainedState):
        raise TypeError("expected RetainedState")
    shape, k = state.original_shape, state.retained_rank
    if (not isinstance(shape, tuple) or len(shape) != 2
            or any(type(v) is not int or v < 1 for v in shape)):
        raise ValueError("original_shape must be a positive integer pair")
    if type(k) is not int or not 0 <= k <= min(shape):
        raise ValueError("retained_rank outside [0, min(shape)]")
    if state.dtype != DTYPE or type(state.format_version) is not int or state.format_version != VERSION:
        raise ValueError("unsupported dtype or format version")
    expected = ((shape[0], k), (k,), (k, shape[1]))
    pointers = []
    for tensor, dimensions in zip((state.u, state.s, state.vh), expected):
        if not isinstance(tensor, torch.Tensor):
            raise TypeError("retained factors must be tensors")
        if (tensor.layout != torch.strided or tensor.device.type != "cpu"
                or tensor.dtype != torch.float64 or tuple(tensor.shape) != dimensions):
            raise ValueError("factor shape/device/dtype mismatch")
        if tensor.requires_grad or tensor.grad_fn is not None:
            raise ValueError("retained factors must be detached")
        if (not tensor.is_contiguous() or tensor.storage_offset() != 0
                or tensor.untyped_storage().nbytes() != tensor.numel() * 8):
            raise ValueError("retained factors must have compact backing storage")
        if not bool(torch.isfinite(tensor).all()):
            raise ValueError("nonfinite retained factor")
        if tensor.numel():
            pointers.append(tensor.untyped_storage().data_ptr())
    if len(set(pointers)) != len(pointers):
        raise ValueError("retained factors must own separate storage")
    if bool((state.s < 0).any()) or bool((state.s[1:] > state.s[:-1]).any()):
        raise ValueError("singular values must be nonnegative and descending")


def encode(matrix: torch.Tensor, retained_rank: int) -> RetainedState:
    validate_matrix(matrix)
    if type(retained_rank) is not int or not 0 <= retained_rank <= min(matrix.shape):
        raise ValueError("retained_rank must be an integer in [0, min(shape)]")
    m, n = matrix.shape
    k = retained_rank
    with torch.no_grad():
        if k == 0:
            return RetainedState(torch.empty((m, 0), dtype=torch.float64),
                                 torch.empty(0, dtype=torch.float64),
                                 torch.empty((0, n), dtype=torch.float64), (m, n), 0)
        u, s, vh = torch.linalg.svd(matrix.detach(), full_matrices=False)
        # clone AFTER slicing: no discarded backing storage survives.
        return RetainedState(u[:, :k].contiguous().clone(), s[:k].contiguous().clone(),
                             vh[:k, :].contiguous().clone(), (m, n), k)


def decode(state: RetainedState) -> torch.Tensor:
    validate_state(state)
    with torch.no_grad():
        return (state.u * state.s) @ state.vh


def metadata_bytes(state: RetainedState) -> bytes:
    validate_state(state)
    metadata = {"dtype": state.dtype, "format_version": state.format_version,
                "original_shape": list(state.original_shape), "retained_rank": state.retained_rank}
    return json.dumps(metadata, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")


def serialize(state: RetainedState) -> bytes:
    """Magic (8 bytes), uint64 LE metadata length, canonical JSON, then LE doubles."""
    metadata = metadata_bytes(state)
    pieces = [MAGIC, struct.pack("<Q", len(metadata)), metadata]
    for tensor in (state.u, state.s, state.vh):
        values = tensor.reshape(-1).tolist()
        pieces.append(struct.pack(f"<{len(values)}d", *values))
    return b"".join(pieces)


def deserialize(data: bytes) -> RetainedState:
    if not isinstance(data, bytes):
        raise TypeError("serialized state must be bytes")
    if len(data) < 16 or data[:8] != MAGIC:
        raise ValueError("invalid state header")
    length = struct.unpack("<Q", data[8:16])[0]
    if length > len(data) - 16:
        raise ValueError("truncated metadata")
    try:
        metadata = json.loads(data[16:16 + length])
        if set(metadata) != {"dtype", "format_version", "original_shape", "retained_rank"}:
            raise ValueError("unexpected metadata keys")
        shape, k = metadata["original_shape"], metadata["retained_rank"]
        if (not isinstance(shape, list) or len(shape) != 2
                or any(type(v) is not int or v < 1 for v in shape)
                or type(k) is not int or not 0 <= k <= min(shape)):
            raise ValueError("invalid shape or rank metadata")
        dimensions = ((shape[0], k), (k,), (k, shape[1]))
        counts = [math.prod(d) for d in dimensions]
        if len(data) != 16 + length + 8 * sum(counts):
            raise ValueError("incorrect serialized payload length")
        tensors = []
        offset = 16 + length
        for count, dims in zip(counts, dimensions):
            values = struct.unpack_from(f"<{count}d", data, offset)
            tensors.append(torch.tensor(values, dtype=torch.float64).reshape(dims))
            offset += count * 8
        return RetainedState(*tensors, tuple(shape), k, metadata["dtype"], metadata["format_version"])
    except (KeyError, TypeError, UnicodeDecodeError, json.JSONDecodeError, struct.error) as exc:
        raise ValueError("invalid serialized state") from exc
