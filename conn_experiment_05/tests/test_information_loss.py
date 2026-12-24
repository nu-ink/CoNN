from dataclasses import replace

import torch

from conn_experiment_05.core.fixtures import make_fixture
from conn_experiment_05.core.metrics import numerical_metrics
from conn_experiment_05.core.svd_codec import decode, deserialize, encode, serialize
from conn_experiment_05.experiments.run_svd_baseline import analytical_controls


def test_all_mandatory_controls():
    controls = analytical_controls()
    assert controls["all_passed"]
    assert controls["control_c"]["artificial_recovery_error_a"] == 98
    assert controls["control_c"]["artificial_recovery_error_b"] == 97


def test_collision_uses_one_explicit_shared_state():
    a, b = make_fixture("M12A", (2, 2)), make_fixture("M12B", (2, 2))
    shared_bytes = serialize(encode(a, 1))
    shared = deserialize(shared_bytes)
    collapsed = decode(shared)
    assert torch.equal(collapsed, decode(encode(b, 1)))
    assert not torch.equal(a, b)
    assert float(torch.linalg.matrix_norm(a - collapsed)) == 1
    assert float(torch.linalg.matrix_norm(b - collapsed)) == 2


def test_sign_equivalent_factors_reconstruct_same_operator():
    state = encode(torch.diag(torch.tensor([4., 2., 1.], dtype=torch.float64)), 2)
    flipped = replace(state, u=-state.u, vh=-state.vh)
    assert torch.equal(decode(state), decode(flipped))


def test_artificial_rank_restoration_does_not_restore_values():
    a = make_fixture("M12A", (2, 2))
    false = torch.diag(torch.tensor([4., 99.], dtype=torch.float64))
    measured = numerical_metrics(a, false, 2)
    assert measured["rank_recovery_ratio"] == 1
    assert measured["frobenius_error"] == 98
    assert not measured["frobenius_identity_passed"]
