"""Episode-local native visual KV for LingBot-VA, in its [B,N,H,D] layout."""
from contextlib import contextmanager
import torch
from other_models_ikv.runtime.archive import ArchiveBank
from other_models_ikv.runtime.types import Candidate


class ObservedVideoCache:
    def __init__(self, layers, patches_per_frame, budget, score_patches):
        if patches_per_frame < 1 or budget < patches_per_frame:
            raise ValueError("Visual budget must hold the current frame")
        self.bank = ArchiveBank(layers)
        self.patches = patches_per_frame
        self.budget = budget
        self.score_patches = score_patches
        self.frames = 0
        self.active = {}

    def reset(self):
        self.bank.reset()
        self.frames = 0
        self.active.clear()

    @contextmanager
    def ground(self, provenance):
        """Append whole real frames; publish all layers together after a successful forward."""
        provenance = tuple(provenance)
        if not provenance or len(provenance) % self.patches:
            raise ValueError("Expected complete frames in native patch order")
        start = self.frames * self.patches
        frames = self.frames + len(provenance)//self.patches
        fresh = [Candidate(f"{start+offset:016d}", (start+offset)//self.patches,
                           tuple(regions)) for offset, regions in enumerate(provenance)]
        def score(candidates):
            ids = [int(candidate.uid) for candidate in candidates]
            prefix = frames if max(ids) >= start else self.frames
            values = self.score_patches(prefix, ids)
            return {candidate.uid: value for candidate, value in zip(candidates, values, strict=True)}

        transaction = self.bank.begin_step(fresh, self.budget, score)
        pending = {}

        def stage(layer, keys, values):
            if keys.ndim != 4 or keys.shape[0] < 1:
                raise ValueError("Expected native batched LingBot KV")
            selected_keys, selected_values, valid = transaction.layer(layer, keys, values, seq_dim=1)
            pending[layer] = (selected_keys[:,valid], selected_values[:,valid])
            return pending[layer]

        try:
            yield stage
            transaction.commit()
        except BaseException:
            transaction.abort()
            raise
        self.active = pending
        self.frames = frames

    def for_denoising(self, layer, keys, values):
        """Temporary tokens attend to selected observations without entering the archive."""
        if layer not in self.active:
            if self.frames:
                raise RuntimeError("Missing active native layer")
            return keys, values
        prior_keys, prior_values = self.active[layer]
        return torch.cat((prior_keys, keys), dim=1), torch.cat((prior_values, values), dim=1)
