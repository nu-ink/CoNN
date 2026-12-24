import copy
import json
from pathlib import Path

import pytest
import torch
import yaml

from conn_experiment_05.experiments.run_svd_baseline import (
    load_config, run_baseline, sampled_ranks, verify_artifacts,
)

CONFIG = Path(__file__).resolve().parents[1] / "config" / "baseline.yaml"


def test_rank_rounding_and_deduplication():
    assert sampled_ranks(2, [0, .1, .5, 1]) == [0, 1, 2]
    assert sampled_ranks(10, [0, .01, .05, .1, .95, 1]) == [0, 1, 10]


def test_repeat_execution_preserves_config_and_isolates_results(tmp_path):
    cfg = yaml.safe_load(CONFIG.read_bytes())
    cfg["matrix_shapes"] = [[2, 2], [3, 3], [2, 3]]
    cfg["retention"]["rank_fractions"] = [0, .5, 1]
    cfg["output"]["plots"] = False
    path = tmp_path / "small.yaml"
    data = yaml.safe_dump(cfg, sort_keys=False).encode()
    path.write_bytes(data)
    before_rng = torch.get_rng_state().clone()
    before_threads = torch.get_num_threads()
    first = run_baseline(path, tmp_path / "runs")
    second = run_baseline(path, tmp_path / "runs")
    assert first != second and first.exists() and second.exists()
    assert first.joinpath("config.yaml").read_bytes() == data == second.joinpath("config.yaml").read_bytes()
    for name in ("matrix_metrics.csv", "functional_metrics.csv", "information_budget.csv", "threshold_summary.csv", "validation.json"):
        assert first.joinpath(name).read_bytes() == second.joinpath(name).read_bytes()
    assert torch.equal(before_rng, torch.get_rng_state())
    assert torch.get_num_threads() == before_threads
    assert verify_artifacts(first) == verify_artifacts(second) == 10  # Added stability breakdown artifact.
    manifest = json.loads(first.joinpath("manifest.json").read_text())
    assert manifest["device"] == "cpu" and manifest["precision"] == "torch.float64"
    assert manifest["threads"] == 1 and manifest["deterministic_algorithms"]
    assert manifest["source_file_sha256"]
    summary = json.loads(first.joinpath("summary.json").read_text())
    assert summary["status"] == "completed" and summary["all_analytical_controls_passed"]
    first.joinpath("matrix_metrics.csv").write_text("tampered")
    with pytest.raises(ValueError, match="checksum"):
        verify_artifacts(first)


@pytest.mark.parametrize("section,key,value", [("runtime", "device", "cuda"),
    ("runtime", "dtype", "float32"), ("runtime", "training", True),
    ("runtime", "threads", 2), ("retention", "rank_fractions", [0, float("nan"), 1]),
    ("retention", "rank_fractions", [.5]), ("output", "json", False)])
def test_invalid_config_rejected_before_output(tmp_path, section, key, value):
    cfg = copy.deepcopy(yaml.safe_load(CONFIG.read_bytes()))
    cfg[section][key] = value
    path = tmp_path / "invalid.yaml"
    path.write_text(yaml.safe_dump(cfg))
    with pytest.raises(ValueError):
        run_baseline(path, tmp_path / "must_not_exist")
    assert not (tmp_path / "must_not_exist").exists()


def test_checked_in_config_loads():
    cfg, data = load_config(CONFIG)
    assert cfg["runtime"]["seed"] == 42 and data == CONFIG.read_bytes()
