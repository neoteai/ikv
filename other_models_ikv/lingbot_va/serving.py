"""Native self-attention cache for the LingBot-VA inference server."""
from contextlib import contextmanager, nullcontext
import os

import torch

from training.memory.scorer_client import ScorerClient
from .geometry import VideoLayout
from .runtime import ObservedVideoCache


class PolicyMemory:
    def __init__(self, server, prompt):
        config = server.job_config
        self.cameras = tuple(config.obs_cam_keys)
        if len(self.cameras) != 3 or config.patch_size[0] != 1:
            raise ValueError("Expected three RGB streams and one-frame temporal patches")
        endpoint = getattr(config, "memory_scorer_endpoint", None) or os.environ["IKV_SCORER_ENDPOINT"]
        checkpoint = getattr(config, "memory_scorer_sha256", None) or os.environ["IKV_SCORER_SHA256"]
        self.client = ScorerClient(endpoint, checkpoint)
        self.client.reset(prompt)
        self.layout = VideoLayout(server.height//(16*config.patch_size[1]),
                                  server.width//(16*config.patch_size[2]),
                                  server.env_type == "robotwin_tshape")
        patches = len(self.layout.cells)
        window = (config.attn_window//2)*config.frame_chunk_size
        video_budget, self.action_budget = getattr(config, "memory_budgets",
            (patches*window, window*server.action_per_frame))
        self.video = ObservedVideoCache(len(server.transformer.blocks), patches, video_budget,
                                      lambda n, ids: self.layout.score_patches(n, ids, self.client.score_cells))
        self.actions = {}
        self.predictions = {}
        for index, block in enumerate(server.transformer.blocks):
            block.attn1.ikv_layer = index
            block.attn1.ikv_memory = self

    def observe(self, images, frames):
        # The streaming Wan VAE anchors each latent at the last observed RGB
        # in its causal group (stride four, with a singleton cold frame).
        anchors = [len(images)-1-4*i for i in reversed(range(frames))]
        if not anchors or anchors[0] < 0:
            raise ValueError("Observation stream does not cover the latent anchors")
        for start in range(0, len(anchors), 2):
            self.client.append(images, self.cameras, anchors[start:start+2])

    @contextmanager
    def forward(self, action, update, frames):
        grounding = update == 2 and not action
        if grounding and self.client.next_frame != self.video.frames + frames:
            raise ValueError("Scorer and executor observation clocks differ")
        context = self.video.ground(self.layout.regions(self.video.frames, frames)) if grounding else nullcontext()
        if not grounding:
            self.video.prepare_read(0 if action and update == 2 else frames)
        pending = {}
        with context as stage:
            self._call = (action, update, stage, pending)
            try:
                yield
            finally:
                self._call = None
        if grounding:
            self.predictions.clear()
        elif update == 2:
            self.actions.update(pending)
        elif update == 1:
            self.predictions.update(pending)

    def layer(self, index, key, value):
        action, update, stage, pending = self._call
        pair = (key, value)
        if stage is not None:
            visual = stage(index, key, value)
            parts = [visual, self.actions.get(index)]
        else:
            prior_action = self.actions.get(index)
            if action:
                room = self.action_budget - key.shape[1]
                if room < 0:
                    raise ValueError("Action budget cannot hold the incoming chunk")
                if prior_action is not None:
                    prior_action = tuple(v[:, v.shape[1]-min(room, v.shape[1]):] for v in prior_action)
            if action and update == 2:
                pending[index] = pair if prior_action is None else tuple(
                    torch.cat(v, dim=1) for v in zip(prior_action, pair))
                parts = [self.video.history(index, key.device), pending[index]]
            else:
                parts = [self.video.history(index, key.device), prior_action]
                if action:
                    parts.append(self.predictions.get((False, index)))
                parts.append(pair)
                if update == 1:
                    pending[action, index] = pair
        return tuple(torch.cat(v, dim=1) for v in zip(*(part for part in parts if part is not None)))
