"""Hydra dataset target for VPP2 training."""
from other_models_ikv.runtime.dataset import HistoryDataset as PreparedDataset
from other_models_ikv.runtime.training import heuristic_plan


class HistoryDataset(PreparedDataset):
    def __getitem__(self, index):
        import torch
        packet = torch.load(self.examples[index], map_location="cpu", weights_only=True)
        plan = heuristic_plan(**packet["heuristic"]) if self.stage == "heuristic" else packet["scorer_plan"]
        if plan.dtype != torch.bool or plan.ndim != 2:
            raise ValueError("Expected one native patch selection row per observation")
        return dict(packet["sample"], ikv_history_keep=plan)

__all__ = ["HistoryDataset"]


def tshape_history_map(frame_count, height, width):
    """Map chronological [frame, camera, 8, 8] feature rows to VPP2 patches."""
    import torch
    from vpp2.ikv import tshape_regions
    from other_models_ikv.runtime.scorer import ScorerBridge

    if frame_count < 0 or min(height, width) < 1:
        raise ValueError("Expected a nonnegative frame count and positive native grid")
    mapping = torch.zeros(height*width, 192, dtype=torch.float64)
    for row in range(height):
        for column in range(width):
            patch = mapping[row*width+column].view(3, 8, 8)
            for region in tshape_regions(["frame"], row, column, height, width):
                patch[region.sensor] += region.weight * ScorerBridge.region_weights(region.box)
    counts = (mapping > 0).sum(1)
    stride = int(counts.max())
    rows = torch.zeros(len(mapping), stride, dtype=torch.long)
    weights = mapping.new_zeros(rows.shape)
    for index, patch in enumerate(mapping):
        cells = torch.where(patch > 0)[0]
        # Duplicate one eligible address for zero-weight padding so no
        # unrelated cell enters the sparse scorer context.
        rows[index].fill_(cells[0])
        rows[index,:len(cells)] = cells
        weights[index,:len(cells)] = patch[cells]
    offsets = torch.arange(frame_count)[:,None,None]*192
    return (rows[None]+offsets).flatten(0,1), weights.repeat(frame_count,1)


def encode_observations(model, video, current, *, tiled):
    """Encode each native observation with the same cold VAE state as serving."""
    import torch

    stride = int(model.vae.temporal_downsample_factor)
    anchors = list(video[:, :, ::stride].split(1, dim=2))
    if current is not None:
        anchors.append(current)
    return torch.cat([model._encode_video_latents(frame, tiled=tiled) for frame in anchors], dim=2)
