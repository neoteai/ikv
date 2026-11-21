"""Training-time selection in native visual history order."""
import torch

from n0_twam.models.heuristic_score import heuristic_scores, sample_training_weights


@torch.no_grad()
def select_history(scores, budget):
    """Budget counts historical slots after reserving the current observation."""
    scores = torch.as_tensor(scores)
    if scores.ndim != 1 or not torch.isfinite(scores).all() or not 0 <= budget <= scores.numel():
        raise ValueError("Expected finite scores and a feasible native history budget")
    keep = torch.zeros_like(scores, dtype=torch.bool)
    keep[scores.argsort(descending=True, stable=True)[:budget]] = True
    return keep


def heuristic_history(budget, **metadata):
    return heuristic_plan(budget, **metadata, return_plan=False)


@torch.no_grad()
def scorer_history(scorer, arguments, history_rows, budget, *, weights=None, return_plan=False):
    """Replay a fixed native patch grid and return the current step's history mask."""
    from training.parallel_scorer.archive import patch_logits

    if scorer.training or any(p.requires_grad for p in scorer.parameters()):
        raise ValueError("Expected a frozen scorer in evaluation mode")
    device = arguments["features"].device
    rows = torch.as_tensor(history_rows, device=device)
    if rows.ndim != 2 or rows.shape[1] == 0 or rows.dtype != torch.long:
        raise ValueError("Expected a native-slot by scorer-cell integer map")
    if (rows < 0).any() or (rows >= len(arguments["features"])).any():
        raise ValueError("Invalid scorer cell index")
    if weights is not None:
        weights = torch.as_tensor(weights, device=device, dtype=torch.float64)
        if (weights.shape != rows.shape or not torch.isfinite(weights).all()
                or (weights < 0).any() or not torch.allclose(weights.sum(1), weights.new_ones(len(rows)))):
            raise ValueError("Expected normalized nonnegative weights per native patch")
    cell_times = arguments["times"][rows]
    query = arguments["query_time"]
    if (cell_times >= query).any() or (cell_times != cell_times[:, :1]).any():
        raise ValueError("Each native slot must refer to one historical observation")
    if not 0 <= budget <= len(rows):
        raise ValueError("Invalid historical patch budget")
    keep = torch.zeros(len(rows), dtype=torch.bool, device=device)
    if not len(rows):
        return keep[None] if return_plan else keep
    times = cell_times[:, 0]
    counts = times.unique(return_counts=True)[1]
    if not counts.eq(counts[0]).all():
        raise ValueError("Expected a fixed native patch grid per observation")
    capacity = budget + int(counts[0])

    def score(ids, time):
        return patch_logits(scorer, arguments, rows[ids], time, None if weights is None else weights[ids])

    return _history_selection(times, query, capacity, budget, score, return_plan)


def _history_selection(times, query, capacity, budget, score, return_plan):
    from training.parallel_scorer.archive import replay_history

    execution = [] if return_plan else None
    resident = replay_history(times, torch.zeros_like(times, dtype=torch.long),
                              query, [capacity], score, execution)
    keep = torch.zeros_like(times, dtype=torch.bool)
    keep[resident] = select_history(score(resident, query), budget).to(times.device)
    if not return_plan:
        return keep
    plan = keep.new_zeros(len(execution) + 1, len(times))
    for frame, (read, _) in enumerate(execution):
        plan[frame, read] = True
    plan[-1] = keep
    return plan


def heuristic_plan(budget, times, decision_time, *, return_plan=True, **metadata):
    times = torch.as_tensor(times)
    if not 0 <= budget <= len(times):
        raise ValueError("Invalid historical patch budget")
    if not len(times):
        shape = (1, 0) if return_plan else (0,)
        return torch.zeros(shape, dtype=torch.bool, device=times.device)
    counts = times.unique(return_counts=True)[1]
    if not counts.eq(counts[0]).all() or not times.eq(times.sort().values).all() or (times >= decision_time).any():
        raise ValueError("Expected chronological history with a fixed grid per observation")
    weights = sample_training_weights(device=times.device)
    fields = {k: torch.as_tensor(v, device=times.device) for k, v in metadata.items()}
    def score(ids, time):
        return heuristic_scores(times[ids], time, weights=weights,
                                **{k: v[ids] for k, v in fields.items()})
    return _history_selection(times, decision_time, budget + int(counts[0]), budget, score, return_plan)


def video_attention(mask, keep, tokens, condition_frames, tokens_per_frame, total_tokens):
    """Restrict history key columns; keep current, target and action slots intact."""
    keep = torch.as_tensor(keep, device=tokens.device)
    history = (condition_frames - 1) * tokens_per_frame
    plan = None
    if keep.ndim == 3 and keep.shape[0] == 1:
        keep = keep[0]
    if keep.shape == (condition_frames, history):
        plan, keep = keep, keep[-1]
    if tokens.shape[0] != 1 or keep.dtype != torch.bool or keep.numel() != history:
        raise ValueError("Expected one example with one boolean per historical video token")
    visible = torch.ones(total_tokens, device=tokens.device, dtype=torch.bool)
    visible[:history] = keep.reshape(-1)
    base = (torch.ones((total_tokens, total_tokens), dtype=torch.bool, device=tokens.device)
            if mask is None else mask)
    result = base & visible[None, :]
    observed = history + tokens_per_frame
    # Earlier native KV was computed when that frame arrived. Its inputs
    # cannot depend on a later keep decision or on a future denoising target.
    if history:
        frame = torch.arange(history, device=tokens.device) // tokens_per_frame
        result[:history, :history] = base[:history, :history] & (frame[:, None] >= frame[None, :])
        if plan is not None:
            result[:history, :history] &= plan[:-1][frame]
        result[:history, history:] = False
    result[history:observed, observed:] = False
    return result
