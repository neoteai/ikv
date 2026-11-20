import torch
from transformers import Gemma3Config, Gemma3TextConfig, SiglipVisionConfig

from ikv_runtime.types import Candidate, Region
from opendm.model.dm05.dm05_arch import DM05Config, DM05ForConditionalGeneration
from opendm.model.dm05.paper_memory import DM05ObservationMemory


class OldestFirst:
    def score(self, history, task, query_time):
        return {candidate.uid: -candidate.time for candidate in history}


def test_action_parity_then_native_history_reuse():
    torch.manual_seed(7)
    text = Gemma3TextConfig(vocab_size=128, hidden_size=32, intermediate_size=64,
                            num_hidden_layers=2, num_attention_heads=4,
                            num_key_value_heads=2, head_dim=8, sliding_window=64,
                            layer_types=["sliding_attention", "full_attention"])
    vision = SiglipVisionConfig(hidden_size=32, intermediate_size=64, num_hidden_layers=1,
                                num_attention_heads=4, image_size=16, patch_size=4)
    config = Gemma3Config(text_config=text.to_dict(), vision_config=vision.to_dict(),
                          mm_tokens_per_image=16, image_token_index=127)
    model = DM05ForConditionalGeneration(DM05Config(vlm_config=config, action_config=text,
                                                    action_dim=4, chunk_size=2)).eval()
    ids = torch.tensor([[2] + [7]*4 + [127]*16 + [3]])
    inputs = dict(input_ids=ids, attention_mask=torch.ones_like(ids),
                  token_type_ids=(ids == 127).long(), pixel_values=torch.randn(1, 3, 16, 16),
                  diffusion_steps=2)
    memory = DM05ObservationMemory(2, 20, OldestFirst())
    torch.manual_seed(11)
    baseline = model.inference_action(**inputs)
    for step in range(3):
        candidates = [Candidate(f"{step}:{patch}", step, (Region(str(step), 0),))
                      for patch in range(16)]
        request = dict(memory=memory, query_time=step, task="sort", candidates=candidates)
        torch.manual_seed(11)
        actions = model.inference_action(**inputs, paper_memory_request=request)
        if step == 0:
            torch.testing.assert_close(actions, baseline)
        else:
            assert not torch.equal(actions, baseline)
        assert torch.isfinite(actions).all()
        assert len(memory.archive.candidates) == (step+1)*16
