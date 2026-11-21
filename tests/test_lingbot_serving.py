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
        def score_cells(self, prefix, cells):
            return [-cell for cell in cells]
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
    assert run(False, 1, [99]) == [0]*3+[11,12,99]
    assert run(True, 0, [98]) == [0]*3+[12,99,98]
    assert len(memory.video.bank.candidates) == 6


def test_teacher_forcing_reads_same_layer_kv_as_streaming():
    from training.memory.selection import archive_replay
    from other_models_ikv.lingbot_va.runtime import ObservedVideoCache

    def scores(prefix, ids):
        return (torch.as_tensor(ids) * (prefix + 3)) % 17

    frames, patches, capacity = 9, 3, 10
    plan = archive_replay(frames, scores, (capacity, 2), patches, 1, 2)
    cache = ObservedVideoCache(2, patches, capacity, scores)
    layout = VideoLayout(1, 1, False)
    for group, start in enumerate(range(0, frames, 2)):
        width = min(2, frames-start)
        row = plan[2*group]
        old = row[(row >= 0) & (row < frames*patches)]
        fresh = torch.arange(start*patches, (start+width)*patches)
        expected = torch.cat((old, fresh))
        cache.prepare_read(width)
        for layer in range(2):
            history = cache.history(layer, "cpu")
            if len(old):
                torch.testing.assert_close(history[0].flatten(), old.float()+100*layer)
                torch.testing.assert_close(history[1].flatten(), old.float()+100*layer+10)
            else:
                assert history is None
        with cache.ground(layout.regions(start, width)) as stage:
            for layer in range(2):
                keys = (fresh.float()+100*layer).reshape(1,-1,1,1)
                k, v = stage(layer, keys, keys+10)
                torch.testing.assert_close(k.flatten(), expected.float()+100*layer)
                torch.testing.assert_close(v.flatten(), expected.float()+100*layer+10)
        assert len(cache.bank.candidates) <= capacity


def test_checkpoint_bundle_uses_training_archive_and_budgets(tmp_path, monkeypatch):
    import json
    from training.memory.serve import prepare
    from training.memory.sidecar import sha256, write_training_manifest
    from other_models_ikv.lingbot_va import serving

    module = tmp_path/"wan_va"
    module.mkdir()
    (module/"wan_va_server.py").write_text(
        "from easydict import EasyDict\nVA_CONFIGS={'robotwin':EasyDict()}\n"
        "class VA_Server:\n    supports_ikv_archive=True\n    def infer(self, obs): pass\n")
    checkpoint = tmp_path/"checkpoints"/"checkpoint_step_1"
    for name in ("vae","tokenizer","text_encoder","transformer","training_state"):
        (checkpoint/name).mkdir(parents=True)
    (checkpoint/"training_state/complete.json").write_text("{}")
    cameras = ["a","b","c"]
    config = SimpleNamespace(memory_experiment={"model":"lingbot"},obs_cam_keys=cameras,
        norm_stat={"used_action_channel_ids":[0]},action_dim=1,action_per_frame=12,
        memory_chunk_size=2,task_mode="scorer",save_root=tmp_path,memory_budgets=[384,48])
    weights = tmp_path/"weights"
    weights.write_bytes(b"test")
    config.memory_scorer_sha256 = sha256(weights)
    write_training_manifest(SimpleNamespace(config=config,step=1))
    binding = tmp_path/"binding.json"
    version = json.loads((checkpoint/"memory_manifest.json").read_text())["version"]
    binding.write_text(json.dumps(dict(version=version, checkpoint=str(weights),
        scorer_sha256=sha256(weights),plan_root=str(tmp_path),budgets=[384,48],encoder_image_batch=1)))
    (tmp_path/"COMPLETE.json").write_text(json.dumps({"binding_sha256":sha256(binding)}))
    _, _, cfg, _ = prepare(dict(checkpoint=checkpoint, bundle=tmp_path/"bundle",
        base_model=checkpoint,source_root=tmp_path,model="lingbot",binding=binding,
        save_root=str(tmp_path),scorer_endpoint="test-endpoint"))
    class Client:
        def __init__(self, endpoint, digest):
            assert (endpoint,digest) == ("test-endpoint",sha256(weights))
        def reset(self, prompt): pass
    monkeypatch.setattr(serving, "ScorerClient", Client)
    cfg.patch_size=(1,2,2)
    cfg.attn_window=16
    server=SimpleNamespace(job_config=cfg,height=256,width=256,env_type="none",action_per_frame=12,
                           transformer=SimpleNamespace(blocks=[]))
    server.transformer.blocks.append(SimpleNamespace(attn1=SimpleNamespace()))
    memory=PolicyMemory(server,"pick")
    assert (memory.video.budget,memory.action_budget)==(384,48)

def test_action_training_plan_reserves_slots_for_current_chunk():
    from training.memory.selection import archive_replay
    plan = archive_replay(7, lambda n, ids: ids.float(), (6, 3), 2, 1, 2)
    # At frame 4, video sees the three most recent grounded actions. The
    # incoming two-action chunk can read only the last of those actions.
    assert plan[4][plan[4] >= 14].tolist() == [15, 16, 17]
    assert plan[5][plan[5] >= 14].tolist() == [17]
    assert plan[7][plan[7] >= 14].tolist() == [18, 19]


def test_observed_action_reads_post_commit_visuals_without_future_leakage():
    from training.memory.selection import archive_replay, support_from_plan
    plan = archive_replay(4, lambda prefix, ids: ids.float(), (2,2), 1, 1, 2)
    video = torch.tensor([0,0,2,2])
    action = video+1
    phase = torch.cat((video,video,action,action))
    layout = dict(seq=torch.zeros_like(phase),phase=phase,
                  clean=torch.tensor([False]*4+[True]*4+[False]*4+[True]*4),
                  kind=torch.tensor([0]*8+[1]*8))
    masks = support_from_plan(layout,plan,4)
    assert masks["clean"][3,:8].nonzero().flatten().tolist() == [6,7]
    assert not masks["noisy"][3,:8].any()
