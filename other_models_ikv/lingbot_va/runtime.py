"""Episode-local native visual KV for LingBot-VA, in its [B,N,H,D] layout."""
from contextlib import contextmanager
import torch
from other_models_ikv.runtime.archive import ArchiveBank, ranked_patch_ids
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
        self.read_width = None
        self.read_ids = ()
        self.read_layers = {}
        self.read_scores = None

    def reset(self):
        self.bank.reset()
        self.frames = 0
        self.invalidate_read()

    def invalidate_read(self):
        self.read_width = None
        self.read_ids = ()
        self.read_layers.clear()
        self.read_scores = None

    def scores(self, prefix, candidates):
        ids = [int(candidate.uid) for candidate in candidates]
        values = self.score_patches(prefix, ids)
        return {candidate.uid: value for candidate, value in zip(candidates, values, strict=True)}

    def resident_scores(self, candidates):
        if self.read_scores is None:
            self.read_scores = self.scores(self.frames, candidates)
        return self.read_scores

    def prepare_read(self, frames):
        width = frames * self.patches
        if not 0 <= width <= self.budget:
            raise ValueError("Visual budget must hold the incoming chunk")
        if width != self.read_width:
            self.read_ids = (self.bank.candidate_ids if width == 0 else
                             ranked_patch_ids(self.bank.candidates, self.budget-width, self.resident_scores))
            self.read_layers.clear()
            self.read_width = width

    def history(self, layer, device):
        if not self.read_ids:
            return None
        if layer not in self.read_layers:
            self.read_layers[layer] = self.bank.gather_resident(layer, self.read_ids, device)
        return self.read_layers[layer]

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
            if candidates[-1].time < self.frames:
                return self.resident_scores(candidates)
            return self.scores(frames, candidates)

        transaction = self.bank.begin_step(fresh, self.budget, score)

        def stage(layer, keys, values):
            if keys.ndim != 4 or keys.shape[0] < 1:
                raise ValueError("Expected native batched LingBot KV")
            selected_keys, selected_values, valid = transaction.layer(layer, keys, values, seq_dim=1)
            return selected_keys[:,valid], selected_values[:,valid]

        try:
            yield stage
            transaction.commit()
        except BaseException:
            transaction.abort()
            raise
        self.frames = frames
        self.invalidate_read()
