"""Episode-scoped visual memory for the DM0.5 native KV path."""
from ikv_runtime.archive import ArchiveBank


class DM05ObservationMemory:
    def __init__(self, layers, observation_budget, scorer):
        if type(observation_budget) is not int or observation_budget < 1:
            raise ValueError("Expected a positive native observation-slot budget")
        self.archive = ArchiveBank(layers)
        self.budget = observation_budget
        self.scorer = scorer

    def reset(self):
        self.archive.reset()
        self.scorer.reset()

    def observation_request(self, images, sensor_ids, frame_id, timestamp, task, patches_per_view):
        from math import isqrt
        from ikv_runtime.types import Candidate, Region
        side = isqrt(patches_per_view)
        if not side or side * side != patches_per_view:
            raise ValueError("DM05 native image tokens must form a square grid")
        if not images or len(images) != len(sensor_ids) or len(set(sensor_ids)) != len(images):
            raise ValueError("Expected one distinct scorer sensor ID per native camera")
        if not isinstance(task, str) or not task.strip():
            raise ValueError("A task instruction is required for learned selection")
        self.scorer.register_frame(frame_id, timestamp, dict(zip(sensor_ids, images)))
        candidates = []
        for sensor in sensor_ids:
            for row in range(side):
                for col in range(side):
                    box = (row/side, col/side, (row+1)/side, (col+1)/side)
                    region = Region(frame_id, sensor, box)
                    uid = f"{frame_id}:c{sensor}:{row}:{col}"
                    candidates.append(Candidate(uid, timestamp, (region,), "dm05-current"))
        return dict(memory=self, query_time=timestamp, task=task, candidates=candidates)

    def begin(self, current, task, query_time):
        current = tuple(current)
        if not current or any(candidate.time != query_time for candidate in current):
            raise ValueError("Current KV must come from the decision observation")
        if len(current) > self.budget:
            raise ValueError("Current observation exceeds native window capacity")
        history = self.archive.candidates
        if any(candidate.time >= query_time for candidate in history):
            raise ValueError("Decisions must advance within an episode")
        quota = self.budget - len(current)
        if quota and len(history) > quota:
            scores = self.scorer.score(history, task, query_time)
            history = sorted(history, key=lambda item: (-scores[item.uid], item.time, item.uid))
        selected = [candidate.uid for candidate in history[:quota]]
        selected.extend(candidate.uid for candidate in current)
        return self.archive.begin(current, self.budget, selected_ids=selected)


def _rope(keys, rotary, positions, kind, inverse=False):
    import torch
    cosine, sine = rotary(keys, positions, layer_type=kind)
    cosine, sine = cosine.unsqueeze(1).float(), sine.unsqueeze(1).float()
    first, second = keys.float().chunk(2, dim=-1)
    rotated = torch.cat((-second, first), dim=-1)
    if inverse:
        return (keys.float()*cosine - rotated*sine)/(cosine.square()+sine.square())
    return keys.float()*cosine + rotated*sine


def splice_observations(model, cache, ids, mask, request):
    import torch
    from .dm05_utils import HISTORY_PAD_TOKEN_ID, mask_history_pad_tokens_in_attention
    if ids.shape[0] != 1:
        raise ValueError("Each DM05 episode requires its own observation archive")
    image_id = model.config.vlm_config.image_token_index
    current = (ids[0] == image_id).nonzero().flatten()
    slots = (ids[0] == HISTORY_PAD_TOKEN_ID).nonzero().flatten()
    memory = request["memory"]
    if len(current) != len(request["candidates"]) or len(current)+len(slots) != memory.budget:
        raise ValueError("Expected one candidate per native image token and baseline-sized window")
    if len(cache.layers) != memory.archive.expected_layers:
        raise ValueError("Archive must cover every executor layer")
    transaction = memory.begin(request["candidates"], request["task"], request["query_time"])
    history_count = len(transaction.selected_ids)-len(current)
    dest = slots[-history_count:] if history_count else slots[:0]
    output = ids.clone()
    output[:, dest] = 6
    positions = lambda tokens: (mask_history_pad_tokens_in_attention(tokens, mask).cumsum(-1)-1).clamp_min(0)
    old_positions, new_positions = positions(ids), positions(output)
    language = model.model.vlm.model.language_model
    for index, layer in enumerate(cache.layers):
        if layer.keys.shape[-2] != ids.shape[1]:
            raise ValueError("Observation splice requires untruncated native prefix KV")
        kind = language.config.layer_types[index]
        raw = _rope(layer.keys, language.rotary_emb, old_positions, kind, inverse=True)
        keys, values, _ = transaction.layer(index, raw.index_select(-2,current),
                                            layer.values.index_select(-2,current), seq_dim=-2)
        if history_count:
            raw.index_copy_(-2, dest, keys[..., :history_count, :])
            rebased = _rope(raw, language.rotary_emb, new_positions, kind).to(layer.keys)
            changed = (old_positions != new_positions)
            changed[:, dest] = True
            layer.keys = torch.where(changed[:, None, :, None], rebased, layer.keys)
            layer.values = layer.values.index_copy(-2, dest, values[..., :history_count, :])
    return output, transaction
