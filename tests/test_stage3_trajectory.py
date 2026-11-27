"""All-frame Stage 3 must preserve the native teacher-forced objective."""
from copy import deepcopy
import pytest
import torch

from n0_twam.models.mot import WanMoTTransformer3DModel
from n0_twam.models.scorer_support import apply_trajectory_support
from training.parallel_scorer.model import ParallelScorer, ScorerConfig
from training.parallel_scorer.stage3_trajectory import (
    build_trajectory_plan, trajectory_loss, validate_trajectory_records,
)
from test_ikv_training import training_input, original_loss, case


def example():
    data = training_input()
    budgets = [16, 8, 16]
    data["ikv_training"] = dict(capacity=sum(budgets), execution="masked",
        compact_attention=True, sample_capacity=False, retention=dict(
            version=2, video_capacity=16, action_capacity=8, tactile_capacity=16,
            persistence_weight=0., query_weight=0., action_query_weight=0.,
            tactile_query_weight=0.))
    data["action_dict"]["tactile_local_latent"] = torch.randn_like(
        data["action_dict"]["tactile_global_clean_latent"])
    scorer = ParallelScorer(ScorerConfig(vision_dim=8, text_dim=8, width=32,
                                        layers=1, heads=1)).eval().requires_grad_(False)
    packet = dict(features=torch.randn(24, 8), text=torch.randn(2, 8),
        times=torch.arange(3).float().repeat_interleave(4).repeat(2),
        modalities=torch.arange(2).repeat_interleave(12),
        sensors=torch.arange(2).repeat_interleave(12), xy=torch.rand(24, 2),
        query_time=2.)
    record = dict(id="full", episode_id="episode", supervision="trajectory", fps=1.,
        trajectory_frames=3, query_frame=2,
        alignment_provenance=dict(anchors=[0, 1, 2]),
        video_candidate_map=list(range(12)), tactile_candidate_map=list(range(12, 24)))
    return data, scorer, packet, record, budgets


@pytest.mark.parametrize("chunk", [1, 2, 3, 4])
def test_all_frame_losses_and_gradients_match_stage1_without_eviction(chunk):
    data, scorer, packet, record, budgets = example()
    data["chunk_size"] = chunk
    reference = WanMoTTransformer3DModel(
        patch_size=(1, 2, 2), num_attention_heads=1, attention_head_dim=4,
        in_channels=2, out_channels=2, action_dim=3, text_dim=8, freq_dim=4,
        ffn_dim=8, num_layers=2, rope_max_seq_len=32, attn_mode="torch",
        use_local_tactile=True).to(torch.bfloat16).train()
    with torch.no_grad():
        reference.local_tactile_cross_attn.to_out[0].weight.normal_(std=0.1)
    actual = deepcopy(reference)
    trainer = original_loss()
    trainer.device = torch.device("cpu")
    plan = build_trajectory_plan(scorer, packet, record, data, budgets, (1, 2, 2))
    expected = trainer.compute_loss(data, reference(deepcopy(data), train_mode=True))
    result = trajectory_loss(trainer, actual, deepcopy(data), plan, budgets)
    for key in expected:
        torch.testing.assert_close(result[key], expected[key])
    expected["total_loss"].backward()
    result["total_loss"].backward()
    for p, q in zip(reference.parameters(), actual.parameters()):
        torch.testing.assert_close(p.grad, q.grad)
    assert all(p.grad is None for p in scorer.parameters())


def test_full_manifest_rejects_duplicate_and_partial_episodes():
    _, _, _, record, _ = example()
    validate_trajectory_records([record])
    with pytest.raises(ValueError, match="one full record"):
        validate_trajectory_records([record, record])
    record["trajectory_frames"] = 4
    with pytest.raises(ValueError, match="anchors"):
        validate_trajectory_records([record])


def test_plan_rejects_temporally_misaligned_native_maps():
    data, scorer, packet, record, budgets = example()
    record["video_candidate_map"][0] = 4
    with pytest.raises(ValueError, match="align every frame"):
        build_trajectory_plan(scorer, packet, record, data, budgets, (1, 2, 2))


def test_scorer_decisions_are_causal_for_each_temporal_chunk():
    data, scorer, packet, record, budgets = example()
    before = build_trajectory_plan(scorer, packet, record, data, budgets, (1, 2, 2))
    changed = deepcopy(packet)
    changed["features"][packet["times"] == 2] += 10
    after = build_trajectory_plan(scorer, changed, record, data, budgets, (1, 2, 2))
    for chunk in range(1, 5):
        for frame in range(2 // chunk):
            for first, second in zip(before[chunk][frame], after[chunk][frame]):
                assert torch.equal(first, second)


def test_full_support_uses_observed_current_frame_for_action_and_rejects_future():
    *_, memory = case()
    memory["config"].update(capacity=8, retention=dict(
        video_capacity=4, action_capacity=2, tactile_capacity=2),
        scorer_trajectory=[
            (torch.tensor([0, 1, 4]), torch.tensor([0, 1, 4])),
            (torch.tensor([0, 1, 2, 3, 4, 5]), torch.tensor([0, 1, 2, 3, 4, 5])),
        ])
    support = apply_trajectory_support(memory)
    layout = memory["layout"]
    current = (layout["phase"] == 2) & layout["clean"] & (layout["kind"] != 1)
    assert not support["noisy"][2, current].any()
    assert support["noisy"][3, current].all()
    memory["config"]["scorer_trajectory"][0] = (torch.tensor([2]), torch.tensor([0, 1, 4]))
    with pytest.raises(ValueError, match="future"):
        apply_trajectory_support(memory)

def test_evicted_full_plan_reads_only_past_features():
    data, scorer, packet, record, budgets = example()
    data["latent_dict"]["targets"] = torch.empty(1, 2, 6, 4, 4)
    data["action_dict"]["tactile_global_targets"] = torch.empty(1, 1, 48, 6, 4, 4)
    packet.update(features=torch.randn(48, 8),
        times=torch.arange(6).float().repeat_interleave(4).repeat(2),
        modalities=torch.arange(2).repeat_interleave(24),
        sensors=torch.arange(2).repeat_interleave(24),
        xy=torch.rand(48, 2), query_time=5.)
    record.update(trajectory_frames=6, query_frame=5,
        alignment_provenance=dict(anchors=list(range(6))),
        video_candidate_map=list(range(24)), tactile_candidate_map=list(range(24, 48)))
    before = build_trajectory_plan(scorer, packet, record, data, budgets, (1, 2, 2))
    assert len(before[1][-1][1]) == budgets[0] + budgets[2]
    changed = deepcopy(packet)
    changed["features"][packet["times"] >= 4] += 50
    after = build_trajectory_plan(scorer, changed, record, data, budgets, (1, 2, 2))
    for chunk in range(1, 5):
        for frame in range(4 // chunk):
            for first, second in zip(before[chunk][frame], after[chunk][frame]):
                assert torch.equal(first, second)
    assert torch.equal(before[1][4][0], after[1][4][0])


def test_accumulation_keeps_gradients_sharded_each_microbatch(monkeypatch):
    from types import SimpleNamespace
    from training import executor_guided as module
    parameter = torch.nn.Parameter(torch.tensor(1.))
    sync = []
    optimizer = torch.optim.SGD([parameter], lr=0.1)
    trainer = SimpleNamespace(
        config=SimpleNamespace(world_size=1, rank=0, seed=42, enable_wandb=False),
        gradient_accumulation_steps=4, step=0, device=torch.device("cpu"),
        patch_size=(1, 2, 2), optimizer=optimizer,
        lr_scheduler=SimpleNamespace(step=lambda: None),
        transformer=SimpleNamespace(set_requires_gradient_sync=sync.append,
                                    parameters=lambda: [parameter]),
        convert_input_format=lambda x: x,
        _prepare_input_dict=lambda x: {"ikv_training": {}},
        save_checkpoint=lambda: None)
    monkeypatch.setattr(module, "load_executor_batch", lambda *args: {})
    monkeypatch.setattr(module, "trajectory_loss", lambda *args: {"total_loss": parameter**2 / 4})
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda value, **kwargs: None)
    plans = SimpleNamespace(plan=lambda *args: {})
    module.run_updates(trainer, None, None, [{"supervision": "trajectory"}],
                       [1, 1, 1], 2, 100, plans=plans)
    assert sync == [True] * 8
    torch.testing.assert_close(parameter, torch.tensor(0.64))


@pytest.mark.parametrize("fixed_action", [False, True])
def test_random_capacity_matches_stage1_draw_and_allocation(fixed_action):
    from n0_twam.models.ikv_training import sample_ikv_capacity
    from n0_twam.models.global_kv_retention import RetentionConfig
    from training.parallel_scorer.stage3_trajectory import sample_trajectory_budgets
    budgets = [100, 40, 60]
    cfg = dict(capacity=200, min_capacity=100, sample_capacity=True,
        fixed_action_window=fixed_action, retention=dict(version=2,
            video_capacity=100, action_capacity=40, tactile_capacity=60))
    seen = set()
    for seed in range(12):
        reference = deepcopy(cfg)
        torch.manual_seed(seed)
        capacity, retention = sample_ikv_capacity({"config": reference}, torch.device("cpu"),
                                                  RetentionConfig(**reference["retention"]))
        actual = {"ikv_training": deepcopy(cfg)}
        torch.manual_seed(seed)
        result = sample_trajectory_budgets(actual, budgets, torch.device("cpu"))
        assert result == [retention.video_capacity, retention.action_capacity, retention.tactile_capacity]
        assert sum(result) == capacity == actual["ikv_training"]["sampled_capacity"]
        assert 100 <= capacity <= 200
        if fixed_action: assert result[1] == 40
        seen.add(capacity)
    assert len(seen) > 1


def test_selected_chunk_replay_matches_precomputed_layout():
    data, scorer, packet, record, budgets = example()
    all_chunks = build_trajectory_plan(scorer, packet, record, data, budgets, (1, 2, 2))
    selected = build_trajectory_plan(scorer, packet, record, data, budgets, (1, 2, 2), chunks=(2,))
    assert list(selected) == [2]
    for a, b in zip(all_chunks[2], selected[2]):
        for x, y in zip(a, b): assert torch.equal(x, y)


def test_random_capacity_replays_with_actual_sampled_limits():
    from training.parallel_scorer.stage3_trajectory import sample_trajectory_budgets
    data, scorer, packet, record, budgets = example()
    data["ikv_training"].update(min_capacity=20, fixed_action_window=True)
    data["chunk_size"] = 1
    torch.manual_seed(5)
    selected = sample_trajectory_budgets(data, budgets, torch.device("cpu"))
    assert sum(selected) < sum(budgets)
    plan = build_trajectory_plan(scorer, packet, record, data, selected, (1, 2, 2), chunks=(1,))
    for read, committed in plan[1]:
        for ids in (read, committed):
            assert int((ids < 12).sum()) <= selected[0]
            assert int((ids >= 12).sum()) <= selected[2]
    assert len(plan[1][-1][1]) == selected[0] + selected[2]


def test_random_run_draws_and_replays_once_per_trajectory(monkeypatch):
    from types import SimpleNamespace
    from training import executor_guided as module
    parameter = torch.nn.Parameter(torch.tensor(1.))
    calls = []
    trainer = SimpleNamespace(
        config=SimpleNamespace(world_size=1, rank=0, seed=42, enable_wandb=False,
                               stage3_capacity_sampling="stage1"),
        gradient_accumulation_steps=4, step=0, device=torch.device("cpu"),
        patch_size=(1, 2, 2), optimizer=torch.optim.SGD([parameter], lr=0.1),
        lr_scheduler=SimpleNamespace(step=lambda: None),
        transformer=SimpleNamespace(set_requires_gradient_sync=lambda sync: None,
                                    parameters=lambda: [parameter]),
        convert_input_format=lambda x: x,
        _prepare_input_dict=lambda x: {"ikv_training": {}, "chunk_size": 2},
        save_checkpoint=lambda: None)
    monkeypatch.setattr(module, "load_executor_batch", lambda *args: {})
    monkeypatch.setattr(module, "load_scorer_inputs", lambda *args: {})
    def draw(*args):
        limits = [6 + len(calls), 4, 6 + len(calls)]
        calls.append(limits)
        return limits
    def replay(scorer, packet, record, prepared, limits, patch_size, *, chunks):
        assert chunks == (2,)
        assert limits == calls[-1]
        return {2: limits}
    def loss(trainer, model, prepared, plan, limits):
        assert plan[2] == limits == calls[-1]
        return {"total_loss": parameter**2 / 4}
    monkeypatch.setattr(module, "sample_trajectory_budgets", draw)
    monkeypatch.setattr(module, "build_trajectory_plan", replay)
    monkeypatch.setattr(module, "trajectory_loss", loss)
    monkeypatch.setattr(torch.distributed, "all_reduce", lambda value, **kwargs: None)
    module.run_updates(trainer, object(), None, [{"supervision": "trajectory"}],
                       [20, 4, 20], 2, 100)
    assert len(calls) == 8
    assert len({sum(x) for x in calls}) == 8
    torch.testing.assert_close(parameter, torch.tensor(0.64))
