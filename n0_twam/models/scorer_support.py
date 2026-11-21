"""Query-local scored history selection for frozen FM reward evaluation.

The existing retention plan owns all earlier phases. Only the final noisy
video/action phases use the scorer's full observed-history selection.
"""
import torch


def apply_scorer_support(plan, memory, spec):
    layout = memory["layout"]
    seq, phase, clean, kind = (layout[k] for k in ("seq", "phase", "clean", "kind"))
    if torch.unique(seq[seq >= 0]).tolist() != [0]:
        raise ValueError("Scorer rewards require one episode per forward")
    target = int(spec["target_phase"])
    if target < 2 or target % 2 or target != int(phase[seq >= 0].max()) - 1:
        raise ValueError("Only the final video/action frame pair is supported")
    historical = (seq == 0) & clean & (phase < target)
    video = ((seq == 0) & clean & (kind == 0)).nonzero().flatten()
    scores = torch.as_tensor(spec["video_scores"], device=seq.device, dtype=torch.float32)
    if scores.shape != video.shape or not torch.isfinite(scores).all():
        raise ValueError("Scores must cover the exact clean-video token layout")
    budgets = tuple(spec["budgets"])
    if len(budgets) != 3 or any(type(k) is not int or k < 0 for k in budgets):
        raise ValueError("Three nonnegative modality history budgets required")
    if sum(budgets) != int(memory["config"]["capacity"]):
        raise ValueError("History budgets must sum to the fixed group capacity")
    rank_scores = memory["rows"]["world_time_id"].float().clone()
    rank_scores[video] = scores
    if "tactile_scores" in spec:
        tactile = ((seq == 0) & clean & (kind == 2)).nonzero().flatten()
        values = torch.as_tensor(spec["tactile_scores"], device=seq.device, dtype=torch.float32)
        if values.shape != tactile.shape or not torch.isfinite(values).all():
            raise ValueError("Scores must cover the exact clean-tactile token layout")
        rank_scores[tactile] = values
    selected = torch.zeros_like(clean)
    for modality, budget in enumerate(budgets):
        eligible = (historical & (kind == modality)).nonzero().flatten()
        # Stable sequence-address tie breaking. Action stays recency; tactile
        # stays recency unless explicit aligned tactile scores are supplied.
        order = torch.argsort(rank_scores[eligible], descending=True, stable=True)
        selected[eligible[order[:budget]]] = True
    if plan is None:
        # Native-domain IDs concatenate valid video then tactile addresses,
        # retaining sensor-major order within the tactile stream.
        native = torch.cat([torch.where(historical & (kind == modality))[0]
                            for modality in (0, 2)])
        frames = memory["config"]["archive_execution"]
        if len(frames) + 1 != target // 2:
            raise ValueError("Archive replay must cover every earlier observed frame")
        support = torch.zeros(target + 2, len(seq), dtype=torch.bool, device=seq.device)
        query_read = (selected & (kind != 1)).nonzero().flatten()
        stages = [(native[read], native[retained]) for read, retained in frames]
        # The query row supplies the sampled execution set. Earlier action
        # groundings read the visual archive after the real observation commits.
        query_retained = native[memory["config"]["query_retained"]]
        for frame, observations in enumerate([*stages, (query_read, query_retained)]):
            for branch, obs in enumerate(observations):
                stage = 2 * frame + branch
                support[stage, obs[phase[obs] < stage]] = True
                action = torch.where((seq == 0) & clean & (kind == 1) & (phase < stage))[0]
                incoming = ((seq == 0) & clean & (kind == 1) & (phase == stage)).sum().item()
                room = budgets[1] - incoming
                if room < 0:
                    raise ValueError("Current action patches exceed action capacity")
                if room:
                    support[stage, action[-room:]] = True
        support[target:, native[memory["config"]["target_history"]]] = True
        action_history = torch.where(selected & (kind == 1))[0]
        support[target, action_history] = True
        action_count = (clean & (kind == 1) & (phase == target+1)).sum().item()
        action_room = budgets[1] - action_count
        if action_room < 0:
            raise ValueError("Current action patches exceed action capacity")
        if action_room:
            support[target+1, action_history[-action_room:]] = True
        memory["config"]["scorer_selected_indices"] = selected.nonzero().flatten().detach().cpu().tolist()
        noisy = support.clone()
        # The action denoiser reads the preceding prediction pass in the
        # temporary video/tactile cache, before real observations are grounded.
        noisy[target + 1, (seq == 0) & ~clean & (phase == target)] = True
        return dict(clean=support, noisy=noisy)
    result = dict(plan, noisy=plan["noisy"].clone())
    result["noisy"][target:] = selected
    memory["config"]["scorer_selected_indices"] = selected.nonzero().flatten().detach().cpu().tolist()
    return result
