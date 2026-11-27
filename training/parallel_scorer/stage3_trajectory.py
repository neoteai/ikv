"""Full-trajectory Stage 3 supervision with a frozen scorer."""
import math

import torch

from .archive import patch_logits, replay_history
from .train_rl import validate_map


def validate_trajectory_records(rows):
    """Require one complete, ordered sequence per trajectory."""
    episodes = set()
    for row in rows:
        episode = row["episode_id"]
        if row.get("supervision") != "trajectory" or episode in episodes:
            raise ValueError("Trajectory supervision requires one full record per episode")
        anchors = row.get("alignment_provenance", {}).get("anchors", [])
        if (not anchors or len(anchors) != row.get("trajectory_frames")
                or anchors[0] != 0 or any(a >= b for a, b in zip(anchors, anchors[1:]))
                or row["query_frame"] != anchors[-1]):
            raise ValueError("Full trajectory anchors must cover the initial through final observation")
        episodes.add(episode)


@torch.no_grad()
def build_trajectory_plan(scorer, packet, record, prepared, budgets, patch_size, *, chunks=None):
    if scorer.training or any(p.requires_grad for p in scorer.parameters()):
        raise ValueError("Trajectory plans require a frozen scorer in evaluation mode")
    batch, _, frames, height, width = prepared["latent_dict"]["targets"].shape
    if batch != 1 or patch_size[0] != 1 or frames != record["trajectory_frames"]:
        raise ValueError("Expected one complete trajectory and temporal patch size one")
    fps = record.get("scorer_bank", {}).get("fps", record.get("fps"))
    anchors = torch.tensor(record["alignment_provenance"]["anchors"], dtype=torch.float32) / fps
    per_frame = (height // patch_size[1]) * (width // patch_size[2])
    maps = [validate_map(record["video_candidate_map"], frames * per_frame, 0, packet, 0)]
    expected_times = [anchors.repeat_interleave(per_frame)]
    tactile = prepared["action_dict"].get("tactile_global_targets")
    if tactile is not None:
        b, sensors, _, count, h, w = tactile.shape
        if b != batch or count != frames:
            raise ValueError("Tactile and RGB trajectory lengths differ")
        patches = (h // patch_size[1]) * (w // patch_size[2])
        maps.append(validate_map(record["tactile_candidate_map"], sensors * frames * patches,
                                 0, packet, 1))
        expected_times.append(anchors.repeat_interleave(patches).repeat(sensors))
    index = torch.cat(maps)
    modes = torch.cat([torch.full((len(m),), k, dtype=torch.long) for k, m in enumerate(maps)])
    expected = torch.cat(expected_times)
    if not torch.equal(packet["times"][index], expected[:, None].expand_as(index)):
        raise ValueError("Native patch maps must align every frame and sensor to its stored anchor")
    if not torch.isfinite(expected).all() or anchors[-1] > packet["query_time"]:
        raise ValueError("Missing causal scorer features for full trajectory")
    plans = {}
    # Fixed-capacity runs may precompute all four layouts. Random-capacity
    # runs replay only the sampled layout with the actual sampled budgets.
    chunks = tuple(range(1, 5) if chunks is None else chunks)
    if not chunks or any(type(c) is not int or c not in range(1, 5) for c in chunks):
        raise ValueError("Trajectory chunks must be integers from one through four")
    for chunk in chunks:
        group_end = ((torch.arange(frames) // chunk + 1) * chunk - 1).clamp_max(frames - 1)
        groups = [anchors[group_end].repeat_interleave(per_frame)]
        if tactile is not None:
            groups.append(anchors[group_end].repeat_interleave(patches).repeat(sensors))
        execution = []
        replay_history(torch.cat(groups), modes, math.inf, [budgets[0], budgets[2]],
                       lambda ids, t: patch_logits(scorer, packet, index[ids], t), execution)
        plans[chunk] = execution
    return plans


def sample_trajectory_budgets(prepared, maximum_budgets, device):
    """Use the native Stage 1 draw and modality allocation once per trajectory."""
    from n0_twam.models.ikv_training import sample_ikv_capacity
    from n0_twam.models.global_kv_retention import RetentionConfig
    config = prepared["ikv_training"]
    config.update(capacity=sum(maximum_budgets), sample_capacity=True)
    config["retention"] = dict(config.get("retention", {}), **dict(zip(
        ("video_capacity", "action_capacity", "tactile_capacity"), maximum_budgets)))
    retention = RetentionConfig(**config["retention"])
    if retention.version != 2:
        raise ValueError("Trajectory scorer capacity sampling requires v2 retention")
    _, sampled = sample_ikv_capacity({"config": config}, device, retention)
    return [sampled.video_capacity, sampled.action_capacity, sampled.tactile_capacity]


def trajectory_loss(trainer, model, prepared, plans, budgets):
    """Use the Stage 1 all-frame objective and observed local-tactile inputs."""
    if not model.training:
        raise ValueError("Stage 3 requires an executor in training mode")
    config = prepared["ikv_training"]
    config.update(scorer_trajectory=plans[prepared["chunk_size"]],
                  capacity=sum(budgets), sample_capacity=False, compact_attention=True,
                  final_frame_only=False)
    config["retention"] = dict(config.get("retention", {}), **dict(zip(
        ("video_capacity", "action_capacity", "tactile_capacity"), budgets)))
    with torch.autocast(device_type=trainer.device.type, dtype=torch.bfloat16,
                        enabled=trainer.device.type == "cuda"):
        output = model(prepared, train_mode=True)
    losses = trainer.compute_loss(prepared, output)
    if not losses["total_loss"].requires_grad:
        raise RuntimeError("Executor flow-matching loss has no gradient")
    return losses
