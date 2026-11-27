"""Stage 3 input path for the frozen scorer's archive-execution mode."""
import json
from pathlib import Path
import numpy as np
import torch

# These fields are consumed by the Stage 1 heuristic only. Stage 3 uses the
# frozen scorer's native KV support trace. Input embeddings and FM targets
# are unmodified; the original kernel still constructs causal world-time IDs.
_HEURISTIC_FIELDS = frozenset((
    "dino_features", "dense_dino_features", "tactile_dino_features",
    "neoforce_features", "frame_neoforce_features", "frame_contact_duration",
    "tactile_contact_duration", "task_relevance", "task_reference_dino",
))


_validated_batches = set()


def _validate_heuristic_fields(batch, patch_size):
    """Check dropped metadata once per immutable source, before pruning it."""
    rgb = batch["latents"]
    if rgb.ndim != 5:
        raise ValueError("Expected [batch,channel,frame,height,width] RGB latents")
    b, _, f, h, w = rgb.shape
    pt, ph, pw = patch_size
    if pt != 1 or h % ph or w % pw:
        raise ValueError("Incompatible Stage 3 RGB patch grid")
    patches = (h // ph) * (w // pw)
    def validate(name, shape, *, bounded=False):
        if name not in batch:
            return
        value = batch[name]
        if tuple(value.shape) != tuple(shape) or not torch.isfinite(value).all():
            raise ValueError(f"Invalid Stage 3 metadata: {name}, expected {tuple(shape)}")
        if bounded and ((value < 0) | (value > 1)).any():
            raise ValueError(f"Invalid Stage 3 relevance: {name}")
    for name in ("dino_features", "dense_dino_features", "neoforce_features"):
        if name in batch:
            value = batch[name]
            if value.ndim < 2 or value.numel() != b*f*patches*value.shape[-1] or not torch.isfinite(value).all():
                raise ValueError(f"Invalid Stage 3 video metadata: {name}")
    if "frame_neoforce_features" in batch:
        validate("frame_neoforce_features", (b, f, batch["frame_neoforce_features"].shape[-1]))
    validate("task_relevance", (b, f, patches), bounded=True)
    if "tactile_dino_features" in batch:
        tactile = batch["tactile_global_latent"]
        sensors = tactile.shape[1]
        touch_patches = (tactile.shape[-2] // ph) * (tactile.shape[-1] // pw)
        validate("tactile_dino_features", (b, f, sensors, touch_patches, batch["tactile_dino_features"].shape[-1]))
        for field in ("frame_contact_duration", "tactile_contact_duration"):
            if field not in batch:
                raise ValueError(f"Missing {field} in tactile archive")
        validate("frame_contact_duration", (b, f))
        validate("tactile_contact_duration", (b, f, sensors))
    if "task_reference_dino" in batch:
        validate("task_reference_dino", (b, batch["task_reference_dino"].shape[-1]))


def load_executor_batch(record, patch_size=(1, 2, 2)):
    """Return a fresh mutable dict with private, lazily mapped CPU storages."""
    try:
        batch = torch.load(record["n0_batch"], map_location="cpu", weights_only=True, mmap=True)
    except RuntimeError as exc:
        # Older PyTorch checkpoints may use the non-ZIP serialization format.
        if "mmap can only be used" not in str(exc):
            raise
        batch = torch.load(record["n0_batch"], map_location="cpu", weights_only=True)
    path = Path(record["n0_batch"])
    stat = path.stat()
    key = (path, stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, tuple(patch_size))
    if key not in _validated_batches:
        _validate_heuristic_fields(batch, patch_size)
        _validated_batches.add(key)
    return {name: value for name, value in batch.items() if name not in _HEURISTIC_FIELDS}


def load_scorer_inputs(record, revision):
    """Read scorer-required arrays; the bank prefix stays copy-on-write mapped.

    Candidate key strings are not consumed by archive replay. Shape and
    uniqueness checks on (frame, view, cell) replace materializing them.
    """
    from training.parallel_scorer.data import load_record
    if "scorer_bank" not in record:
        return load_record(record, revision)
    spec = record["scorer_bank"]
    root = Path(spec["directory"])
    ready = json.loads((root / "READY.json").read_text())
    if spec["encoder_revision"] != revision:
        raise ValueError("Encoder revision mismatch")
    if ready["contract"] != spec["contract"] or ready["key"] != record["episode_id"]:
        raise ValueError("SFT bank identity changed")
    all_ids = np.load(root / "frame_ids.npy")
    if all_ids.ndim != 1 or np.any(all_ids[1:] <= all_ids[:-1]):
        raise ValueError("Expected strictly increasing frame IDs")
    n = int(np.searchsorted(all_ids, record["query_frame"], side="right"))
    if n == 0 or all_ids[n - 1] != record["query_frame"]:
        raise ValueError("Missing query frame")
    views = spec["views"]
    v = len(views)
    if not np.isfinite(spec["fps"]) or spec["fps"] <= 0:
        raise ValueError("Expected a positive frame rate")
    if len(spec["sensors"]) != v or len(spec["modalities"]) != v:
        raise ValueError("View metadata is misaligned")
    bank = np.load(root / "visual.npy", mmap_mode="c")
    if len(set(views)) != v or bank.shape[1:] != (v, 64, 1024) or len(bank) < n:
        raise ValueError("Invalid feature bank or view layout")
    grid = torch.arange(8)
    xy = torch.stack(torch.meshgrid(grid, grid, indexing="ij"), -1).reshape(64, 2).float() / 7
    return {
        "features": torch.from_numpy(bank[:n]).view(-1, 1024),
        "text": torch.load(root / "text.pt", map_location="cpu", weights_only=True),
        "times": torch.tensor(all_ids[:n] / spec["fps"], dtype=torch.float32).repeat_interleave(v * 64),
        "xy": xy.repeat(n * v, 1),
        "sensors": torch.tensor(spec["sensors"]).repeat_interleave(64).repeat(n),
        "modalities": torch.tensor(spec["modalities"]).repeat_interleave(64).repeat(n),
        "query_time": record["query_frame"] / spec["fps"],
        "encoder_revision": revision,
    }


def copy_archive_case(prepared):
    """Isolate the trainer/model's mutations without cloning read-only tensors."""
    if "archive_execution" not in prepared["ikv_training"]:
        raise ValueError("This input path is only for frozen-scorer Stage 3")
    case = dict(prepared)
    case["latent_dict"] = dict(prepared["latent_dict"])
    case["action_dict"] = dict(prepared["action_dict"])
    case["ikv_training"] = dict(prepared["ikv_training"])
    if "retention" in case["ikv_training"]:
        case["ikv_training"]["retention"] = dict(case["ikv_training"]["retention"])
    # executor_query_loss masks the final local target in place.
    if "tactile_local_latent" in case["action_dict"]:
        case["action_dict"]["tactile_local_latent"] = case["action_dict"]["tactile_local_latent"].clone()
    return case
