"""Storage of this explicit encoding, not a minimum-information theorem."""
import json

from .svd_codec import RetainedState, metadata_bytes, serialize


def information_budget(state: RetainedState) -> dict:
    metadata = metadata_bytes(state)
    m, n = state.original_shape
    count = sum(t.numel() for t in (state.u, state.s, state.vh))
    payload = sum(t.untyped_storage().nbytes() for t in (state.u, state.s, state.vh))
    assert count == state.retained_rank * (m + n + 1)
    assert payload == count * 8
    total = payload + len(metadata)
    serialized = len(serialize(state))
    # Equivalent dense envelope: same 16-byte framing, canonical JSON, LE float64 payload.
    dense_metadata = json.dumps({"dtype": "float64", "format_version": 1,
                                 "original_shape": [m, n]}, sort_keys=True,
                                separators=(",", ":")).encode("utf-8")
    original = 8 * m * n
    return {"original_scalar_count": m * n, "retained_scalar_count": count,
            "original_payload_bytes": original, "retained_payload_bytes": payload,
            "metadata_bytes": len(metadata), "additional_retained_bytes": 0,
            "total_retained_bytes": total, "serialization_overhead_bytes": serialized - total,
            "serialized_bytes": serialized, "equivalent_dense_serialized_bytes": original + len(dense_metadata) + 16,
            "retained_storage_percent": 100 * total / original,
            "storage_reduction_percent": 100 * (1 - total / original),
            "serialized_storage_reduction_percent": 100 * (1 - serialized / (original + len(dense_metadata) + 16))}
