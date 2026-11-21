"""Replay committed native patch IDs up to the executor's decision frame."""
import torch

from .data import FIELDS


def patch_logits(model, packet, cells, query_time, weights=None):
    """Score only feature cells supporting eligible patch IDs, once per cell."""
    device = next(model.parameters()).device
    if not cells.numel():
        return next(model.parameters()).reshape(-1)[:0].float()
    rows, inverse = cells.unique(sorted=True, return_inverse=True)
    inputs = {key: (packet[key] if key == "text" else packet[key][rows]).to(device)
              for key in FIELDS}
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        scores = model(**inputs, query_time=float(query_time)).float()
    if not torch.isfinite(scores).all():
        raise ValueError("Nonfinite scorer output")
    mapped = scores[inverse.to(device)]
    if weights is None:
        return mapped.mean(-1)
    return (mapped.double() * weights.to(device)).sum(-1)


@torch.no_grad()
def commit_frame(resident, fresh, modes, capacities, score, time):
    """Rank the entire resident-plus-observed union after a grounding step."""
    candidates = torch.cat((resident, fresh))
    logits = score(candidates, time).to(resident.device)
    if logits.shape != candidates.shape or not torch.isfinite(logits).all():
        raise ValueError("Expected one finite score per native patch")
    retained = []
    for kind, capacity in enumerate(capacities):
        pool = torch.where(modes[candidates] == kind)[0]
        order = logits[pool].argsort(descending=True, stable=True)[:capacity]
        retained.append(pool[order])
    # Preserve chronological/native order for exact-score ties at the next step.
    return candidates[torch.cat(retained).sort().values]


@torch.no_grad()
def replay_history(times, modes, query_time, capacities, score, execution=None):
    """Each observed step commits its best old+new patches for the next decision."""
    resident = torch.empty(0, dtype=torch.long, device=times.device)
    for time in times[times < query_time].unique(sorted=True):
        fresh = torch.where(times == time)[0]
        if execution is not None:
            pre_scores = score(resident, time).to(times.device) if len(resident) else times[:0]
            selected = []
            for kind, capacity in enumerate(capacities):
                pool = torch.where(modes[resident] == kind)[0]
                current = fresh[modes[fresh] == kind]
                quota = capacity - len(current)
                if quota < 0:
                    raise ValueError("Current patches exceed modality capacity")
                order = pre_scores[pool].argsort(descending=True, stable=True)[:quota]
                selected.extend((resident[pool[order]], current))
            read = torch.cat(selected)
        resident = commit_frame(resident, fresh, modes, capacities, score, time)
        if execution is not None:
            execution.append((read, resident))
    return resident
