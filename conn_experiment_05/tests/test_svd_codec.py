from dataclasses import fields, replace
import gc
import inspect
import json
import subprocess
import sys
import weakref

import pytest
import torch

from conn_experiment_05.core.fixtures import make_fixture
from conn_experiment_05.core.metrics import error_tolerance
from conn_experiment_05.core.svd_codec import RetainedState, decode, deserialize, encode, serialize


@pytest.mark.parametrize("shape", [(1, 1), (3, 3), (2, 5), (5, 2)])
def test_full_and_zero_reconstruction(shape):
    a = torch.arange(1, 1 + shape[0] * shape[1], dtype=torch.float64).reshape(shape)
    restored = decode(encode(a, min(shape)))
    assert restored.dtype == torch.float64 and restored.device.type == "cpu"
    assert float(torch.linalg.matrix_norm(a - restored)) <= error_tolerance(a)
    assert torch.equal(decode(encode(a, 0)), torch.zeros_like(a))


def test_truncated_diagonal():
    a = torch.diag(torch.tensor([4., 2., 1.], dtype=torch.float64))
    assert torch.equal(decode(encode(a, 2)), torch.diag(torch.tensor([4., 2., 0.], dtype=torch.float64)))


@pytest.mark.parametrize("rank", [-1, 4, .5, True, None])
def test_invalid_rank(rank):
    with pytest.raises(ValueError):
        encode(torch.eye(3, dtype=torch.float64), rank)


@pytest.mark.parametrize("matrix", [torch.ones(3, dtype=torch.float64),
    torch.ones((1, 2, 3), dtype=torch.float64), torch.ones((0, 2), dtype=torch.float64),
    torch.ones((2, 2), dtype=torch.float32), torch.ones((2, 2), dtype=torch.complex128),
    torch.tensor([[float("nan")]], dtype=torch.float64),
    torch.tensor([[float("inf")]], dtype=torch.float64), torch.eye(2, dtype=torch.float64).to_sparse()])
def test_invalid_matrix(matrix):
    with pytest.raises(ValueError):
        encode(matrix, 0)


def test_non_tensor():
    with pytest.raises(TypeError):
        encode([[1.]], 1)


@pytest.mark.parametrize("replacement", [
    {"original_shape": (3, 2)}, {"retained_rank": True}, {"dtype": "float32"},
    {"format_version": 2}, {"format_version": True},
    {"s": torch.tensor([-1.], dtype=torch.float64)},
    {"u": torch.ones((2, 1), dtype=torch.float64, requires_grad=True)},
    {"vh": torch.tensor([[float("inf"), 0.]], dtype=torch.float64)}])
def test_invalid_state_metadata_and_factors(replacement):
    state = encode(torch.eye(2, dtype=torch.float64), 1)
    with pytest.raises(ValueError):
        replace(state, **replacement)


def test_noncompact_view_and_unsorted_singular_values_rejected():
    state = encode(torch.eye(3, dtype=torch.float64), 1)
    with pytest.raises(ValueError, match="compact"):
        replace(state, u=torch.ones((3, 4), dtype=torch.float64)[:, :1])
    full = encode(torch.eye(2, dtype=torch.float64), 2)
    with pytest.raises(ValueError, match="descending"):
        replace(full, s=torch.tensor([1., 2.], dtype=torch.float64))


def test_no_original_reference_compact_storage_and_autograd_independence():
    a = make_fixture("M11", (32, 64)).requires_grad_()
    reference = weakref.ref(a)
    source_pointer = a.untyped_storage().data_ptr()
    state = encode(a, 1)
    expected = decode(state).clone()
    for tensor in (state.u, state.s, state.vh):
        assert tensor.untyped_storage().nbytes() == tensor.numel() * 8
        assert tensor.untyped_storage().data_ptr() != source_pointer
        assert tensor.storage_offset() == 0
        assert tensor.is_contiguous() and not tensor.requires_grad and tensor.grad_fn is None
    with torch.no_grad():
        a.fill_(999)
    del a
    gc.collect()
    assert reference() is None
    assert torch.equal(decode(state), expected)
    assert list(inspect.signature(decode).parameters) == ["state"]
    assert {f.name for f in fields(RetainedState)} == {"u", "s", "vh", "original_shape", "retained_rank", "dtype", "format_version"}


def test_tensor_mutation_revalidated():
    state = encode(torch.eye(2, dtype=torch.float64), 1)
    state.u[0, 0] = float("nan")
    with pytest.raises(ValueError, match="nonfinite"):
        decode(state)


def test_decode_in_fresh_process_from_bytes_only(tmp_path):
    original = torch.diag(torch.tensor([4., 2., 1.], dtype=torch.float64))
    path = tmp_path / "state.bin"
    path.write_bytes(serialize(encode(original, 1)))
    del original
    script = ("import json,sys; from pathlib import Path; "
              "from conn_experiment_05.core.svd_codec import deserialize,decode; "
              "print(json.dumps(decode(deserialize(Path(sys.argv[1]).read_bytes())).tolist()))")
    observed = json.loads(subprocess.check_output([sys.executable, "-B", "-c", script, str(path)], text=True))
    assert observed == [[4., 0., 0.], [0., 0., 0.], [0., 0., 0.]]


@pytest.mark.parametrize("data", [b"", b"invalid" * 3])
def test_bad_serialization_header(data):
    with pytest.raises(ValueError):
        deserialize(data)
