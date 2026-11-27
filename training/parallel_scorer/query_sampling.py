"""Causal query sampling from complete, explicitly aligned trajectory batches."""
from pathlib import Path

import numpy as np
import torch

from .data import load_record


STATIC_FIELDS = {"text_emb", "task_reference_dino", "tactile_sensor_ids", "tactile_cond_drop"}


def prefix_batch(batch, frames, *, batched=False):
    """Keep a clean prefix, preserving non-temporal conditioning tensors."""
    result = {}
    offset = int(batched)
    for name, value in batch.items():
        if name in STATIC_FIELDS:
            clipped = value
        else:
            axis = offset + (1 if name in ("latents", "actions", "actions_mask") else
                             2 if name in ("tactile_global_latent", "tactile_local_latent") else 0)
            if value.shape[axis] < frames:
                raise ValueError(f"Temporal field {name} is shorter than requested prefix")
            clipped = value.narrow(axis, 0, frames)
        result[name] = clipped.contiguous() if batched else clipped.contiguous().unsqueeze(0)
    return result


def sampling_options(cfg):
    options = cfg.get("query_sampling", {})
    mode = options.get("mode", "fixed")
    if mode not in ("fixed", "uniform_trajectory"):
        raise ValueError(f"Unknown query sampling mode: {mode}")
    minimum = options.get("min_history_frames", 8)
    if isinstance(minimum, bool) or not isinstance(minimum, int) or minimum < 2:
        raise ValueError("min_history_frames must be an integer >= 2")
    return mode, minimum


def validate_trajectory(record, minimum):
    """Require full temporal coverage; never silently sample a truncated bank."""
    spec = record.get("trajectory")
    if not spec or not spec.get("complete"):
        raise ValueError(f"{record['episode_id']}: dynamic sampling requires a complete trajectory manifest")
    anchors = np.asarray(spec["anchors"])
    if anchors.ndim != 1 or anchors.dtype.kind not in "iu" or len(anchors) <= minimum:
        raise ValueError(f"{record['episode_id']}: too few valid trajectory anchors")
    if anchors[0] != 0 or np.any(np.diff(anchors) <= 0):
        raise ValueError("Trajectory anchors must start at zero and strictly increase")
    bank = record["scorer_bank"]
    source = np.load(Path(bank["directory"]) / "frame_ids.npy")
    if source.ndim != 1 or source.dtype.kind not in "iu" or np.any(np.diff(source) <= 0):
        raise ValueError("Feature frame IDs must be sorted unique integers")
    missing = np.setdiff1d(anchors[:-1], source)
    if len(missing):
        raise ValueError(f"{record['episode_id']}: incomplete feature bank; missing {len(missing)} history anchors (first {missing[:5].tolist()})")
    features = np.load(Path(bank["directory"]) / "visual.npy", mmap_mode="r")
    if features.shape != (len(source), len(bank["views"]), 64, 1024):
        raise ValueError("Feature bank shape/coverage mismatch")
    video, tactile = spec["video_keys"], spec["tactile_keys"]
    if not video or len(set(video + tactile)) != len(video + tactile):
        raise ValueError("Native view ordering must be explicit and unique")
    for modality, keys in enumerate((video, tactile)):
        for key in keys:
            if key not in bank["views"] or bank["modalities"][bank["views"].index(key)] != modality:
                raise ValueError(f"Native view/modality mismatch: {key}")
    return anchors, source


def validate_manifest(rows, cfg):
    mode, minimum = sampling_options(cfg)
    if mode == "fixed":
        if any("trajectory" in r for r in rows):
            raise ValueError("Trajectory manifest requires query_sampling.mode=uniform_trajectory")
        return
    seen = set()
    for record in rows:
        if record["episode_id"] in seen:
            raise ValueError("Dynamic manifest must contain exactly one record per episode")
        seen.add(record["episode_id"])
        validate_trajectory(record, minimum)


def query_record(record, target, source):
    """Map history to feature rows in native order; exclude every target cell."""
    spec = record["trajectory"]
    anchors = spec["anchors"]
    if not 1 <= target < len(anchors):
        raise ValueError("Target index outside trajectory")
    q = int(anchors[target - 1])
    positions = {int(frame): i for i, frame in enumerate(source) if frame <= q}
    views = record["scorer_bank"]["views"]
    count = len(views)
    video_map, tactile_map = [], []
    for j in range(target + 1):
        for y in range(8):
            for camera in spec["video_keys"]:
                for x in range(8):
                    row = -1 if j == target else (positions[anchors[j]] * count + views.index(camera)) * 64 + y * 8 + x
                    video_map.append([row] * 4)
    for sensor in spec["tactile_keys"]:
        for j in range(target + 1):
            for y in range(4):
                for x in range(4):
                    tactile_map.append([-1] * 4 if j == target else [
                        (positions[anchors[j]] * count + views.index(sensor)) * 64 + (2*y+dy)*8 + 2*x+dx
                        for dy, dx in ((0, 0), (0, 1), (1, 0), (1, 1))])
    return dict(record, id=f"{record['episode_id']}:t{target}", query_frame=q,
                target_raw_frame=int(anchors[target]), query_target_index=target,
                alignment_provenance=dict(kind="stored-causal-chunk-end", anchors=anchors[:target+1],
                    video_order="frame-row-camera-column", tactile_order="sensor-frame-row-column",
                    tactile_score="mean of aligned 2x2 Qwen score cells"),
                video_candidate_map=video_map, tactile_candidate_map=tactile_map)


def load_query(record, revision, rng, cfg):
    mode, minimum = sampling_options(cfg)
    raw = torch.load(record["n0_batch"], map_location="cpu", weights_only=True)
    if mode == "uniform_trajectory":
        anchors, source = validate_trajectory(record, minimum)
        if raw["latents"].shape[0] != 1 or raw["latents"].shape[2] != len(anchors):
            raise ValueError("Full trajectory batch and anchors disagree")
        target = rng.randrange(minimum, len(anchors))
        record = query_record(record, target, source)
        raw = prefix_batch(raw, target + 1, batched=True)
    elif "trajectory" in record:
        raise ValueError("Trajectory manifest requires dynamic sampling")
    return record, load_record(record, revision), raw
