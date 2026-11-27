import json

import numpy as np
import pytest
import torch

from training.parallel_scorer.data import FIELDS, load_record
from training.parallel_scorer.stage3_inputs import (
    copy_archive_case,
    load_executor_batch,
    load_scorer_inputs,
)


@pytest.mark.parametrize("zip_format", [True, False])
def test_executor_batch_keeps_only_model_inputs(tmp_path, zip_format):
    path = tmp_path / "n0-batch.pt"
    raw = {"latents": torch.arange(8).reshape(1, 2, 1, 2, 2), "actions": torch.arange(4),
           "dense_dino_features": torch.ones(1, 1, 1, 16)}
    torch.save(raw, path, _use_new_zipfile_serialization=zip_format)
    batch = load_executor_batch({"n0_batch": path})
    assert set(batch) == {"latents", "actions"}
    for name, value in batch.items():
        assert torch.equal(value, raw[name])


def test_scorer_input_prefix_matches_bank(tmp_path):
    (tmp_path / "READY.json").write_text(json.dumps({"contract": "v1", "key": "ep"}))
    np.save(tmp_path / "frame_ids.npy", np.array([0, 12, 24]))
    np.save(tmp_path / "visual.npy", np.arange(3 * 2 * 64 * 1024, dtype=np.float32).reshape(3, 2, 64, 1024))
    torch.save(torch.arange(8), tmp_path / "text.pt")
    record = {"episode_id": "ep", "query_frame": 12, "scorer_bank": {
        "directory": str(tmp_path), "encoder_revision": "r1", "contract": "v1",
        "views": ["cam", "touch"], "sensors": [1, 2], "modalities": [0, 1], "fps": 30.0,
    }}
    baseline = load_record(record, "r1")
    candidate = load_scorer_inputs(record, "r1")
    for key in FIELDS:
        assert torch.equal(baseline[key], candidate[key])
    assert candidate["query_time"] == baseline["query_time"]
    with pytest.raises(ValueError, match="revision"):
        load_scorer_inputs(record, "r2")


def test_archive_query_isolates_mutable_inputs():
    local = torch.ones(1, 1, 2, 2, 2, 2)
    prepared = {"latent_dict": {"targets": torch.ones(1)},
                "action_dict": {"tactile_local_latent": local},
                "ikv_training": {"archive_execution": [], "retention": {"action_capacity": 512}}}
    case = copy_archive_case(prepared)
    assert case["latent_dict"]["targets"] is prepared["latent_dict"]["targets"]
    case["latent_dict"]["targets"] = None
    case["action_dict"]["tactile_local_latent"].zero_()
    case["ikv_training"]["retention"]["action_capacity"] = 1
    assert torch.all(local == 1)
    assert prepared["ikv_training"]["retention"]["action_capacity"] == 512
    assert prepared["latent_dict"]["targets"] is not None

def test_pruning_rejects_nonfinite_and_stale_shapes(tmp_path):
    path = tmp_path / "n0-batch.pt"
    r = {"n0_batch": path}
    for bad_field in (torch.full((1, 1, 1, 16), float("nan")), torch.ones(1, 1, 2, 16)):
        torch.save({"latents": torch.ones(1, 2, 1, 2, 2), "dino_features": bad_field}, path)
        with pytest.raises(ValueError, match="video metadata"):
            load_executor_batch(r)
