from types import SimpleNamespace
import torch
from other_models_ikv.lingbot_va.geometry import VideoLayout
from other_models_ikv.lingbot_va.serving import PolicyMemory


def test_camera_projection_matches_native_layouts():
    scores = torch.arange(192).reshape(8, 3, 8).float()
    torch.testing.assert_close(VideoLayout(8, 8, False).project(scores), scores.flatten())
    top, left, right = scores.transpose(0, 1)
    wrist = torch.nn.functional.avg_pool2d(torch.stack([left, right]), 2)
    expected = torch.cat([torch.cat(list(wrist), dim=1), top])
    torch.testing.assert_close(VideoLayout(8, 8, True).project(scores), expected.flatten())


def test_ground_prediction_action_and_recall(monkeypatch):
    from other_models_ikv.lingbot_va import serving
    class Client:
        def __init__(self, *args):
            self.next_frame = 0
        def reset(self, prompt):
            pass
        def score(self, prefix):
            return torch.arange(prefix*192, 0, -1)
    monkeypatch.setattr(serving, "ScorerClient", Client)
    for name in ("IKV_SCORER_ENDPOINT", "IKV_SCORER_SHA256"):
        monkeypatch.setenv(name, "test")
    config = SimpleNamespace(obs_cam_keys=["a","b","c"], patch_size=(1,2,2), attn_window=4, frame_chunk_size=1)
    server = SimpleNamespace(job_config=config, env_type="horizontal", height=32,width=32,
                             action_per_frame=1, transformer=SimpleNamespace(blocks=[SimpleNamespace(attn1=SimpleNamespace())]))
    memory = PolicyMemory(server, "pick")
    def run(action, update, values):
        key = torch.tensor(values).float().reshape(1,-1,1,1).expand(2,-1,-1,-1)
        with memory.forward(action, update, 1):
            result, _ = memory.layer(0, key, key+10)
        return result[1,:,0,0].tolist()
    for frame in range(3):
        memory.client.next_frame += 1
        run(False, 2, [frame]*3)
        run(True, 2, [10+frame])
    assert run(False, 1, [99]) == [0]*3+[2]*3+[11,12,99]
    assert run(True, 0, [98]) == [0]*3+[2]*3+[11,12,99,98]
    assert len(memory.video.bank.candidates) == 9
