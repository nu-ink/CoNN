import struct

import pytest
import torch

from conn_experiment_05.core.information_budget import information_budget
from conn_experiment_05.core.svd_codec import decode, deserialize, encode, metadata_bytes, serialize


@pytest.mark.parametrize("shape,k", [((2, 2), 0), ((3, 5), 1), ((5, 3), 3), ((4, 4), 4)])
def test_complete_accounting_and_serialized_roundtrip(shape, k):
    a = torch.arange(shape[0] * shape[1], dtype=torch.float64).reshape(shape)
    state = encode(a, k)
    budget = information_budget(state)
    data = serialize(state)
    assert budget["original_scalar_count"] == shape[0] * shape[1]
    assert budget["retained_scalar_count"] == k * (sum(shape) + 1)
    assert budget["retained_payload_bytes"] == 8 * budget["retained_scalar_count"]
    assert budget["original_payload_bytes"] == 8 * shape[0] * shape[1]
    assert budget["metadata_bytes"] == len(metadata_bytes(state))
    assert budget["additional_retained_bytes"] == 0
    assert budget["total_retained_bytes"] == budget["retained_payload_bytes"] + budget["metadata_bytes"]
    assert budget["serialized_bytes"] == len(data) == budget["total_retained_bytes"] + 16
    assert budget["serialization_overhead_bytes"] == 16
    roundtrip = deserialize(data)
    assert serialize(roundtrip) == data
    assert torch.equal(decode(roundtrip), decode(state))


def test_storage_expansion_and_rank_zero_metadata():
    a = torch.eye(3, dtype=torch.float64)
    full = information_budget(encode(a, 3))
    assert full["retained_payload_bytes"] == 168 > full["original_payload_bytes"] == 72
    assert full["storage_reduction_percent"] < 0
    assert full["serialized_storage_reduction_percent"] < 0
    zero = information_budget(encode(a, 0))
    assert zero["retained_payload_bytes"] == 0 and zero["total_retained_bytes"] > 0


@pytest.mark.parametrize("change", ["truncated", "trailing", "length", "nonfinite", "metadata"])
def test_corrupted_serialization(change):
    data = serialize(encode(torch.eye(2, dtype=torch.float64), 1))
    if change == "truncated":
        data = data[:-1]
    elif change == "trailing":
        data += b"x"
    elif change == "length":
        data = data[:8] + struct.pack("<Q", 10**9) + data[16:]
    elif change == "nonfinite":
        data = data[:-8] + struct.pack("<d", float("nan"))
    else:
        data = data.replace(b'"float64"', b'"float32"')
    with pytest.raises(ValueError):
        deserialize(data)
