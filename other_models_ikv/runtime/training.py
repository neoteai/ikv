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
    scores = heuristic_scores(**metadata, weights=sample_training_weights())
    return select_history(scores, budget)


@torch.no_grad()
def scorer_history(scorer, arguments, history_rows, budget):
    """Map frozen scorer cells to native history slots; current patches remain context."""
    if scorer.training:
        raise ValueError("Set the scorer to evaluation mode")
    device = arguments["features"].device
    with torch.autocast(device.type, dtype=torch.bfloat16, enabled=device.type == "cuda"):
        scores = scorer(**arguments).float()
    rows = torch.as_tensor(history_rows, device=scores.device)
    if rows.ndim != 2 or rows.shape[1] == 0 or rows.dtype != torch.long:
        raise ValueError("Expected a native-slot by scorer-cell integer map")
    if (rows < 0).any() or (rows >= len(scores)).any():
        raise ValueError("Invalid scorer cell index")
    if (arguments["times"][rows] >= arguments["query_time"]).any():
        raise ValueError("Only historical cells are eligible")
    return select_history(scores[rows].mean(-1), budget)


def video_attention(mask, keep, tokens, condition_frames, tokens_per_frame, total_tokens):
    """Restrict history key columns; keep current, target and action slots intact."""
    keep = torch.as_tensor(keep, device=tokens.device)
    history = (condition_frames - 1) * tokens_per_frame
    if tokens.shape[0] != 1 or keep.dtype != torch.bool or keep.numel() != history:
        raise ValueError("Expected one example with one boolean per historical video token")
    visible = torch.ones(total_tokens, device=tokens.device, dtype=torch.bool)
    visible[:history] = keep.reshape(-1)
    if mask is None:
        return visible.expand(total_tokens, -1)
    return mask & visible
