"""Prepared VPP2 examples for the native Hydra training entry point."""
from pathlib import Path

import torch
from torch.utils.data import Dataset

from other_models_ikv.runtime.training import heuristic_history


class HistoryDataset(Dataset):
    def __init__(self, manifest, stage, pretrained_norm_stats=None):
        # Actions in the packets already use the executor's normalization.
        path = Path(manifest)
        self.examples = [path.parent / line.strip() for line in
                         path.read_text().splitlines() if line.strip()]
        if not self.examples or stage not in ("heuristic", "scorer"):
            raise ValueError("Expected a nonempty manifest and heuristic or scorer stage")
        self.stage = stage

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, index):
        packet = torch.load(self.examples[index], map_location="cpu", weights_only=True)
        sample = dict(packet["sample"])
        if self.stage == "heuristic":
            keep = heuristic_history(**packet["heuristic"])
        else:
            keep = packet["scorer_keep"]
        if keep.dtype != torch.bool or keep.ndim != 1:
            raise ValueError("Expected one boolean per historical video patch")
        sample["ikv_history_keep"] = keep
        return sample
