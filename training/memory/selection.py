"""Causal streaming eviction shared by offline teacher forcing and serving.

Addresses are native KV slots, never scorer-region indices. The caller supplies
scores computed from observations available BEFORE the incoming phase. No task
labels, targets or future RGB are accepted here.
"""
import torch

VERSION = "memory-causal-evict-v4"
ARCHIVE_VERSION = "native-observation-archive-v4"


def scorer_to_native(values):
    """[F,camera,row,col,...] -> [F,row,camera,col,...]."""
    if values.ndim < 4 or values.shape[1:4] != (3, 8, 8):
        raise ValueError("Expected three cameras with native 8x8 patches")
    order = (0, 2, 1, 3, *range(4, values.ndim))
    return values.permute(order).reshape(values.shape[0], 192, *values.shape[4:])


def evict(live_ids, live_kinds, scores, incoming_counts, budgets):
    """Reserve current tokens, retain only LIVE history, stable-ID ties.

    The returned IDs are the only old KV that may survive this phase. Evicted
    IDs cannot re-enter unless the caller explicitly re-encodes an observation.
    """
    ids = torch.as_tensor(live_ids, dtype=torch.long)
    kinds = torch.as_tensor(live_kinds, device=ids.device, dtype=torch.long)
    scores = torch.as_tensor(scores, device=ids.device, dtype=torch.float32)
    if ids.ndim != 1 or kinds.shape != ids.shape or scores.shape != ids.shape:
        raise ValueError("One score and modality per live native KV slot required")
    if len(ids.unique()) != len(ids) or (ids < 0).any() or not torch.isfinite(scores).all():
        raise ValueError("Invalid native IDs or nonfinite live scores")
    if ((kinds < 0) | (kinds > 1)).any():
        raise ValueError("Memory RGB-only supports video=0/action=1")
    if len(budgets) != 2 or len(incoming_counts) != 2:
        raise ValueError("Explicit video/action budgets required")
    kept = []
    for kind, (budget, incoming) in enumerate(zip(budgets, incoming_counts)):
        if type(budget) is not int or type(incoming) is not int or incoming < 0 or budget < incoming:
            raise ValueError("Current phase exceeds modality capacity")
        ix = (kinds == kind).nonzero().flatten()
        ix = ix[torch.argsort(ids[ix], stable=True)]
        ix = ix[torch.argsort(scores[ix], descending=True, stable=True)]
        kept.append(ids[ix[:budget-incoming]])
    return torch.cat(kept).sort().values


def archive_replay(frames, score_prefix, budgets=(3584,512), video_per_frame=192,
                   action_per_frame=12, chunk_size=2):
    """Replay bounded reads and post-grounding writes in native patch order."""
    if min(frames, video_per_frame, action_per_frame, chunk_size) < 1 or len(budgets) != 2:
        raise ValueError("Expected positive native geometry and separate video/action budgets")
    video_budget, action_budget = budgets
    if video_budget < video_per_frame or action_budget < 0:
        raise ValueError("Budget cannot hold current visual observation")
    stages = 2*((frames+chunk_size-1)//chunk_size)
    plan = torch.full((stages + stages//2, sum(budgets)), -1, dtype=torch.long)
    action_base = frames*video_per_frame
    resident = torch.empty(0, dtype=torch.long)

    def rank(prefix, ids, count):
        if not len(ids):
            return ids
        values = torch.as_tensor(score_prefix(prefix, ids)).float().cpu()
        if values.shape != ids.shape or not torch.isfinite(values).all():
            raise ValueError("Expected one finite score per candidate patch")
        return ids[torch.argsort(values, descending=True, stable=True)[:count]].sort().values

    for group, prefix in enumerate(range(0, frames, chunk_size)):
        width = min(chunk_size, frames-prefix)
        fresh = torch.arange(prefix*video_per_frame, (prefix+width)*video_per_frame)
        if len(fresh) > video_budget:
            raise ValueError("Visual budget cannot hold the incoming chunk")
        selected = rank(prefix, resident, video_budget-len(fresh))
        resident = rank(prefix+width, torch.cat((resident, fresh)), video_budget)
        action_end = prefix * action_per_frame
        for kind in (0, 1):
            incoming = width * action_per_frame if kind == 1 else 0
            if incoming > action_budget:
                raise ValueError("Action budget cannot hold the incoming chunk")
            start = max(0, action_end - (action_budget - incoming))
            actions = torch.arange(start, action_end) + action_base
            visible = torch.cat((selected,actions))
            plan[group*2+kind,:len(visible)] = visible
            if kind == 1:
                grounded = torch.cat((resident, actions))
                plan[stages+group, :len(grounded)] = grounded
    return plan


def support_from_plan(layout, selected, capacity):
    """Map canonical clean IDs to the actual transformer token layout."""
    seq, phase, clean, kind = (layout[k] for k in ("seq", "phase", "clean", "kind"))
    if torch.unique(seq[seq >= 0]).tolist() != [0]:
        raise ValueError("Memory training requires one complete episode per rank")
    selected = torch.as_tensor(selected, device=seq.device, dtype=torch.long)
    if selected.ndim == 3 and selected.shape[0] == 1:
        selected = selected[0]
    stages = int(phase[seq >= 0].max())+1
    groups = stages // 2
    if stages % 2 or selected.shape != (stages + groups, capacity):
        raise ValueError("Expected noisy reads and post-commit action reads for every chunk")
    noisy = selected[:stages]
    grounded = noisy.clone()
    grounded[1::2] = selected[stages:]
    addresses = torch.cat([((seq == 0) & clean & (kind == k)).nonzero().flatten() for k in (0, 1)])
    if ((seq == 0) & (kind == 2)).any():
        raise ValueError("Tactile tokens are forbidden in RGB Memory plan")
    def map_rows(rows_selected):
        valid = rows_selected >= 0
        if (rows_selected < -1).any() or (rows_selected[valid] >= len(addresses)).any():
            raise ValueError("Memory plan contains invalid native KV address")
        mapped = addresses[rows_selected.clamp_min(0)]
        rows = torch.arange(stages, device=seq.device)[:, None].expand_as(rows_selected)
        if (phase[mapped[valid]] >= rows[valid]).any():
            raise ValueError("Future/same-phase clean KV leakage in Memory plan")
        support = torch.zeros(stages, len(seq), dtype=torch.bool, device=seq.device)
        support[rows[valid], mapped[valid]] = True
        return support

    return dict(clean=map_rows(grounded), noisy=map_rows(noisy))
