"""Stage-1 sparse-history heuristic in world-time steps."""
import torch


def sample_training_weights(*, generator=None, device="cpu"):
    """Draw three weights with mean one and fixed sum: 3 Dirichlet(1,1,1)."""
    draws = torch.empty(3, device=device, dtype=torch.float32).exponential_(generator=generator)
    return 3 * draws / draws.sum()


def task_cosine(features, reference):
    features = torch.as_tensor(features).float()
    reference = torch.as_tensor(reference, device=features.device, dtype=features.dtype)
    if reference.shape != (features.shape[-1],) or not torch.isfinite(reference).all() or not reference.norm():
        raise ValueError("Expected one finite nonzero task-reference DINO vector matching patch width")
    return torch.nn.functional.cosine_similarity(features, reference, dim=-1)


def heuristic_scores(times, decision_time, is_visual, contact_duration,
                     class_recency, *, weights=(1., 1., 1.), task_similarity):
    """Raw weighted sum; class_recency is the gated prototype term.

    No normalization, score noise, seconds conversion or prompt relevance.
    Missing contact must be represented by zero.
    """
    times = torch.as_tensor(times).float()
    contact_duration = torch.as_tensor(contact_duration, device=times.device).float()
    class_recency = torch.as_tensor(class_recency, device=times.device).float()
    is_visual = torch.as_tensor(is_visual, device=times.device, dtype=torch.bool)
    weights = torch.as_tensor(weights, device=times.device, dtype=torch.float32)
    if weights.shape != (3,) or not torch.isfinite(weights).all() or (weights < 0).any():
        raise ValueError("heuristic weights must be three finite nonnegative values")
    if any(x.shape != times.shape for x in (contact_duration, class_recency, is_visual)):
        raise ValueError("heuristic metadata must have aligned shapes")
    task_similarity = torch.as_tensor(task_similarity, device=times.device).float()
    if task_similarity.shape != times.shape or not torch.isfinite(task_similarity).all() or (task_similarity.abs() > 1.00001).any():
        raise ValueError("Expected signed task-reference cosine per patch")
    anchor = torch.as_tensor(decision_time, device=times.device).float()
    if (anchor.numel() != 1 or not torch.isfinite(anchor).all()
            or not torch.isfinite(times).all() or not torch.isfinite(contact_duration).all()
            or not torch.isfinite(class_recency).all() or (contact_duration < 0).any()
            or ((class_recency < 0) | (class_recency > 1)).any()):
        raise ValueError("invalid heuristic time, duration or class-recency metadata")
    recency = torch.exp(-(anchor-times).clamp_min(0) / 8.)
    contact = is_visual * -torch.expm1(-contact_duration / 8.)
    return weights[0] * recency + weights[1] * contact + weights[2] * class_recency * task_similarity
