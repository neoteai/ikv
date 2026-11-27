"""Regression tests for final-frame-only flow matching through the MoT."""
from copy import deepcopy

import pytest
import torch

from n0_twam.models.mot import WanMoTTransformer3DModel
from test_ikv_training import original_loss, training_input
from n0_twam.models.ikv_training import _final_frame_groups
from training.executor_guided import guided_loss
from training.parallel_scorer.model import ParallelScorer, ScorerConfig


def test_refuses_pruning_a_key_used_by_final_queries():
    layout = dict(seq=torch.zeros(3, dtype=torch.long),
                  phase=torch.tensor([0, 2, 2]),
                  clean=torch.tensor([False, False, True]))
    q, k = torch.tensor([1]), torch.tensor([0, 1])
    with pytest.raises(ValueError, match="reachable"):
        _final_frame_groups(layout, [(q, k)], 2)


def test_final_frame_loss_and_executor_gradients_match_unpruned():
    data = training_input()
    budgets = [5, 4, 5]
    data["ikv_training"] = dict(capacity=sum(budgets), execution="masked",
        sample_capacity=False, retention=dict(version=2, video_capacity=5,
        action_capacity=4, tactile_capacity=5, persistence_weight=0.,
        query_weight=0., action_query_weight=0., tactile_query_weight=0.))
    data["action_dict"]["tactile_local_latent"] = torch.randn_like(
        data["action_dict"]["tactile_global_clean_latent"])
    reference = WanMoTTransformer3DModel(
        patch_size=(1, 2, 2), num_attention_heads=1, attention_head_dim=4,
        in_channels=2, out_channels=2, action_dim=3, text_dim=8, freq_dim=4,
        ffn_dim=8, num_layers=2, rope_max_seq_len=32, attn_mode="torch",
        use_local_tactile=True).to(torch.bfloat16).train()
    # Exercise the learned local-tactile projection beyond its zero initialization.
    with torch.no_grad():
        reference.local_tactile_cross_attn.to_out[0].weight.normal_(std=0.1)
    reduced = deepcopy(reference)
    trainer = original_loss()
    trainer.device = torch.device("cpu")
    scorer = ParallelScorer(ScorerConfig(vision_dim=8, text_dim=8, width=32,
                                         layers=1, heads=1)).eval().requires_grad_(False)
    packet = dict(features=torch.randn(16, 8), text=torch.randn(2, 8),
                  times=torch.arange(2).float().repeat_interleave(4).repeat(2),
                  modalities=torch.arange(2).repeat_interleave(8),
                  sensors=torch.arange(2).repeat_interleave(8),
                  xy=torch.rand(16, 2), query_time=1.)
    record = dict(target_raw_frame=2, query_frame=1, fps=1., alignment_provenance=True,
                  video_candidate_map=list(range(8)) + [-1] * 4,
                  tactile_candidate_map=list(range(8, 16)) + [-1] * 4)
    ref = guided_loss(trainer, reference, scorer, packet, record, deepcopy(data), budgets)
    data["ikv_training"]["final_frame_only"] = True
    opt = guided_loss(trainer, reduced, scorer, packet, record, data, budgets)
    torch.testing.assert_close(opt["total_loss"], ref["total_loss"])
    ref["total_loss"].backward()
    opt["total_loss"].backward()
    for first, second in zip(reference.parameters(), reduced.parameters()):
        torch.testing.assert_close(first.grad, second.grad)
