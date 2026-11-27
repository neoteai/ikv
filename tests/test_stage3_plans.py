import pytest
import torch

from training.parallel_scorer import stage3_plans as plans


def test_frozen_plan_is_computed_once_and_matches_executor_shape(monkeypatch):
    scorer = torch.nn.Linear(1, 1).eval().requires_grad_(False)
    row = {"id": "episode:8"}
    latent = torch.empty(1, 1, 2, 4, 4)
    prepared = {"latent_dict": {"targets": latent}, "action_dict": {}}
    calls = []

    def domain(packet, record, shape_input, patch_size):
        calls.append(shape_input["latent_dict"]["targets"].shape)
        return torch.zeros(1, 4), torch.zeros(1), []

    monkeypatch.setattr(plans, "load_executor_batch", lambda r, patch_size: {"latents": latent})
    monkeypatch.setattr(plans, "load_scorer_inputs", lambda *args: {})
    monkeypatch.setattr(plans, "native_domain", domain)
    monkeypatch.setattr(plans, "select_native_history", lambda *args: ([], torch.empty(0)))
    monkeypatch.setattr(plans, "partition_observation_slots", lambda *args: ([], [], []))
    monkeypatch.setattr(plans, "target_history", lambda *args: torch.empty(0))
    monkeypatch.setattr(plans, "native_scores", lambda *args: (torch.ones(1), torch.empty(0)))
    cache = plans.precompute_plans(scorer, "revision", (4, 1, 4), (1, 2, 2), [row])
    assert cache.scorer is None
    cached = cache.plan(0, row, prepared)
    assert cache.plan(0, row, prepared) is cached
    assert calls == [latent.shape]
    prepared["action_dict"]["tactile_global_targets"] = torch.empty(1, 1, 1, 2, 2, 2)
    with pytest.raises(ValueError, match="shape"):
        cache.plan(0, row, prepared)


def test_trainable_or_stochastic_scorer_rejected():
    scorer = torch.nn.Linear(1, 1)
    for training, requires_grad in ((False, True), (True, False)):
        scorer.train(training).requires_grad_(requires_grad)
        with pytest.raises(ValueError, match="frozen"):
            plans.SelectionCache(scorer, "revision", (4, 1, 4), (1, 2, 2))


def _distributed_plan_errors(rank, rendezvous, work):
    from datetime import timedelta
    from pathlib import Path
    from unittest.mock import patch
    import torch.distributed as dist

    dist.init_process_group("gloo", init_method=f"file://{rendezvous}", rank=rank,
                            world_size=2, timeout=timedelta(seconds=30))
    scorer = torch.nn.Linear(1, 1).eval().requires_grad_(False)
    args = (scorer, "revision", (4, 1, 4), (1, 2, 2))
    try:
        with pytest.raises(ValueError, match="manifest order"):
            plans.precompute_plans(*args, [{"id": f"row-{rank}"}])
        root = Path(work) / "plans"
        if rank == 0:
            root.mkdir()
        # Rank zero gets the only row. The other rank has no local failure.
        with patch.object(plans, "_plan_directory", return_value=str(root)), patch.object(
                plans, "load_executor_batch", side_effect=FileNotFoundError("missing batch")):
            with pytest.raises(RuntimeError, match="rank 0 building row 0: FileNotFoundError"):
                plans.precompute_plans(*args, [{"id": "shared"}])
        dist.barrier()
        assert not root.exists()
    finally:
        dist.destroy_process_group()


@pytest.mark.skipif(not torch.distributed.is_gloo_available(), reason="CPU distributed backend required")
def test_two_ranks_reject_mismatch_and_propagate_worker_error(tmp_path, monkeypatch):
    monkeypatch.setenv("LOCAL_WORLD_SIZE", "2")
    torch.multiprocessing.spawn(_distributed_plan_errors,
        args=(str(tmp_path / "rendezvous"), str(tmp_path)), nprocs=2, join=True)
