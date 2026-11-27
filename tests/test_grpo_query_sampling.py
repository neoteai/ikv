"""Dynamic query sampling: reproducibility, full coverage and causal alignment."""
import json
import random
from copy import deepcopy

import numpy as np
import pytest
import torch

from training.parallel_scorer.query_sampling import (
    load_query, prefix_batch, query_record, validate_manifest,
)
from training.parallel_scorer.train_rl import native_domain, partition_observation_slots


@pytest.fixture
def episode(tmp_path):
    anchors = [0, 2, 5, 8, 11, 14]
    views = ["head", "wrist", "tact_left", "tact_right"]
    source = np.arange(15)
    np.save(tmp_path / "frame_ids.npy", source)
    bank = np.zeros((len(source), 4, 64, 1024), dtype=np.float16)
    # Encode raw frame identity in each patch so prefix leakage is visible.
    bank[:] = source[:, None, None, None]
    np.save(tmp_path / "visual.npy", bank)
    torch.save(torch.ones(2, 8), tmp_path / "text.pt")
    (tmp_path / "READY.json").write_text(json.dumps(dict(key="episode", contract="test")))
    raw = dict(latents=torch.arange(6).reshape(1, 1, 6, 1, 1).expand(1, 2, 6, 16, 32),
               actions=torch.zeros(1, 3, 6, 1, 1), actions_mask=torch.ones(1, 3, 6, 1, 1),
               tactile_global_latent=torch.zeros(1, 2, 2, 6, 8, 8),
               tactile_local_latent=torch.zeros(1, 2, 2, 6, 8, 8),
               text_emb=torch.ones(1, 10, 8), task_reference_dino=torch.ones(1, 384),
               tactile_sensor_ids=torch.tensor([[2, 3]]), tactile_cond_drop=torch.tensor([False]),
               dino_features=torch.zeros(1, 6, 64, 8))
    torch.save(raw, tmp_path / "batch.pt")
    record = dict(id="episode", episode_id="episode", task="pick", n0_batch=str(tmp_path / "batch.pt"),
                  trajectory=dict(complete=True, anchors=anchors, video_keys=views[:2], tactile_keys=views[2:]),
                  scorer_bank=dict(directory=str(tmp_path), encoder_revision="r", contract="test",
                                   views=views, fps=25., sensors=[0, 1, 2, 3], modalities=[0, 0, 1, 1]))
    return record, raw, source


def config(minimum=2):
    return dict(query_sampling=dict(mode="uniform_trajectory", min_history_frames=minimum))


def test_dynamic_queries_are_reproducible_and_cover_all_eligible_times(episode):
    record, full, _ = episode
    validate_manifest([record], config())
    def sequence(seed):
        rng = random.Random(seed)
        return [load_query(record, "r", rng, config())[0]["query_target_index"] for _ in range(24)]
    a = sequence(42)
    assert a == sequence(42)
    assert a != sequence(43)
    assert set(a) == {2, 3, 4, 5}
    assert len(set(a)) > 1  # Same episode receives a fresh query on each visit.
    assert "query_frame" not in record
    assert full["latents"].shape[2] == 6


@pytest.mark.parametrize("target", [2, 3, 4, 5])
def test_native_maps_and_targets_share_the_same_causal_prefix(episode, target):
    record, full, source = episode
    class Pick:
        def randrange(self, lo, hi):
            assert (lo, hi) == (2, 6)
            return target
    r, packet, raw = load_query(record, "r", Pick(), config())
    assert r["query_frame"] == record["trajectory"]["anchors"][target-1]
    assert r["target_raw_frame"] == record["trajectory"]["anchors"][target]
    assert float(packet["features"].max()) == r["query_frame"]
    assert packet["times"].max() <= packet["query_time"]
    assert raw["latents"].shape[2] == target + 1
    assert raw["tactile_global_latent"].shape[3] == target + 1
    assert raw["latents"][0, 0, -1, 0, 0] == target
    for key in ("text_emb", "task_reference_dino", "tactile_sensor_ids", "tactile_cond_drop"):
        torch.testing.assert_close(raw[key], full[key])
    prepared = dict(latent_dict=dict(targets=raw["latents"]),
                    action_dict=dict(tactile_global_targets=raw["tactile_global_latent"]))
    index, modes, maps = native_domain(packet, r, prepared, (1, 2, 2))
    history, current, _ = partition_observation_slots(packet, index, modes, [256, 64])
    assert len(current[0]) == 128 and len(current[1]) == 32
    assert (packet["times"][index[history]] < packet["query_time"]).all()
    assert (maps[0][-128:] == -1).all()
    assert (maps[1].reshape(2, target+1, 16, 4)[:, -1] == -1).all()
    # Two cameras interleave by image row; touch uses sensor-major 2x2 areas.
    assert r["video_candidate_map"][8] == [64]*4
    assert r["video_candidate_map"][16] == [8]*4
    assert r["tactile_candidate_map"][0] == [128, 129, 136, 137]
    assert r["tactile_candidate_map"][(target+1)*16] == [192, 193, 200, 201]
    assert (packet["times"][index] == packet["times"][index[:, :1]]).all()


def test_partial_bank_and_duplicate_episode_fail_before_sampling(episode):
    record, _, _ = episode
    with pytest.raises(ValueError, match="exactly one"):
        validate_manifest([record, record], config())
    np.save(record["scorer_bank"]["directory"] + "/frame_ids.npy", np.arange(9))
    with pytest.raises(ValueError, match="incomplete feature bank"):
        load_query(record, "r", random.Random(1), config())


def test_fixed_mode_preserves_legacy_query_and_rng(episode):
    record, full, source = episode
    record = query_record(record, 3, source)
    record.pop("trajectory")
    rng = random.Random(7)
    before = rng.getstate()
    validate_manifest([record], {})
    r, _, raw = load_query(record, "r", rng, {})
    assert r is record and rng.getstate() == before
    torch.testing.assert_close(raw["latents"], full["latents"])


def test_manifest_and_batch_mismatches_are_rejected(episode):
    record, full, _ = episode
    with pytest.raises(ValueError, match="requires"):
        validate_manifest([record], {})
    with pytest.raises(ValueError, match="too few"):
        validate_manifest([record], config(6))
    with pytest.raises(ValueError, match="Unknown"):
        validate_manifest([record], dict(query_sampling=dict(mode="typo")))
    broken = deepcopy(record)
    broken.pop("trajectory")
    with pytest.raises(ValueError, match="complete trajectory"):
        validate_manifest([broken], config())
    torch.save(prefix_batch(full, 4, batched=True), record["n0_batch"])
    with pytest.raises(ValueError, match="batch and anchors"):
        load_query(record, "r", random.Random(1), config())


def test_calibration_uses_dynamic_queries_and_shares_them_across_noise_draws(episode):
    from types import SimpleNamespace
    from training.parallel_scorer.train_rl import calibrate_reward
    record, _, _ = episode
    seen = []
    class Reward:
        trainer = SimpleNamespace(patch_size=(1, 2, 2))
        def prepare(self, raw, seed, time):
            seen.append((raw["latents"].shape[2], seed, time))
            return dict(ikv_training={}, latent_dict=dict(targets=raw["latents"]),
                        action_dict=dict(tactile_global_targets=raw["tactile_global_latent"]))
        def evaluate(self, prepared, video, budgets, tactile):
            assert video[-128:].eq(0).all()
            assert tactile.reshape(2, -1, 16)[:, -1].eq(0).all()
            return 0., dict(video=2., action=4., tactile=6.), None
    cfg = dict(config(), calibration_queries_per_task=1, calibration_draws=3,
               budget_choices=[[256, 0, 64]], seed=42)
    result = calibrate_reward(Reward(), [record], "r", cfg)
    assert result["reward_scales"] == [2., 4., 6.]
    assert result["query_ids"][0].startswith("episode:t")
    assert len(seen) == 3 and len({x[0] for x in seen}) == 1
    assert len({x[1:] for x in seen}) == 3
