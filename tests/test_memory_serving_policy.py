import torch
import pytest
from training.memory.selection import replay
from training.memory.serving_policy import FrozenMemoryRetention, native_ids
from n0_twam.models.global_kv_retention import token_rows
from n0_twam.utils.utils import get_mesh_id

def rows(start,width,kind,update=2):
    grid=get_mesh_id(width,12 if kind else 8,1 if kind else 24,kind,1,start,action=bool(kind))[None]
    return token_rows(dict(grid_id=grid),batch_size=1,length=grid.shape[-1],
        main_count=grid.shape[-1],action_mode=bool(kind),update_cache=update,device="cpu")

@pytest.mark.parametrize("frames",[7,8,23])
def test_actual_policy_matches_offline_plan_with_denoise_retries(frames):
    budgets=(768,48)
    scorer=lambda n:torch.sin(torch.arange(n*192).float()*.19)
    expected=replay(frames,scorer,budgets=budgets,chunk_size=2)
    def sparse(prefix, cells, query_frame):
        ids = torch.tensor(cells)
        frame, slot = ids // 192, ids % 192
        native = frame*192 + (slot%64//8)*24 + (slot//64)*8 + slot%8
        return scorer(prefix)[native]
    policy=FrozenMemoryRetention("cpu",sparse,budgets,observed_prefix=lambda:frames)
    mask=torch.zeros(sum(budgets),dtype=torch.bool)
    for stage,wanted in enumerate(expected):
        start=(stage//2)*2;kind=stage%2;width=min(2,frames-start)
        r=rows(start,width,kind)
        before=policy.snapshot()
        first=policy.plan(mask,len(r["kind"]),r)
        # Diffusion retries share identical history; planning has no mutation.
        for _ in range(2):
            again=policy.plan(mask,len(r["kind"]),r)
            assert all(torch.equal(a,b) for a,b in zip(first,again))
        assert policy.next_uid==before[0][1]
        slots,victims=first
        kept=mask.clone();kept[victims]=False
        live=policy.data["memory_id"][kept]
        canonical=torch.where(live%2==0,live//2,frames*192+live//2)
        assert sorted(canonical.tolist())==sorted(wanted[wanted>=0].tolist())
        old=mask.clone();mask[victims]=False;mask[slots]=True
        policy.commit(slots,r,old)
        assert mask.sum()<=sum(budgets)

def test_native_policy_rejects_duplicate_and_wrong_grid():
    r=rows(0,2,0);r["grid_position"][0,1]=24
    with pytest.raises(ValueError,match="8x24"):native_ids(r)


def commit_rows(policy, mask, r):
    old=mask.clone()
    slots,victims=policy.plan(mask,len(r["kind"]),r)
    mask[victims]=False
    mask[slots]=True
    policy.commit(slots,r,old)
    return victims


def test_scoring_uses_only_committed_cells_before_incoming_observation():
    calls = []
    def score(prefix, cells, query_frame):
        assert query_frame == prefix
        calls.append((prefix, cells))
        return -torch.tensor(cells).float()
    policy = FrozenMemoryRetention("cpu", score, (768, 48), observed_prefix=lambda: 8)
    mask = torch.zeros(816, dtype=torch.bool)
    for start in (0, 2, 4, 6):
        commit_rows(policy, mask, rows(start, 2, 0))
    assert [prefix for prefix, _ in calls] == [2, 4, 6]
    assert calls[-1][1] == list(range(384)) + list(range(768, 1152))
    assert mask.sum() == 768


def test_scorer_read_rejects_unobserved_or_malformed_cells():
    observed = [2]
    policy = FrozenMemoryRetention("cpu", lambda n, cells, query_frame: [], (768, 48),
                                   observed_prefix=lambda: observed[0])
    mask = torch.zeros(816, dtype=torch.bool)
    commit_rows(policy, mask, rows(0, 2, 0))
    with pytest.raises(ValueError, match="malformed"):
        policy.plan(mask, 384, rows(2, 2, 0))
    observed[0] = 1
    with pytest.raises(ValueError, match="observed prefix"):
        policy.plan(mask, 384, rows(2, 2, 0))


def test_post_grounding_can_restore_previously_unread_kv_in_all_layers():
    from types import SimpleNamespace
    from n0_twam.models.mot import SharedSelfAttention
    policy = FrozenMemoryRetention("cpu", lambda n, cells, query_frame: -torch.tensor(cells).float(),
                                   (384, 12), observed_prefix=lambda: 3)
    layers = []
    for _ in range(2):
        cache = dict(k=torch.zeros(1,396,1), v=torch.zeros(1,396,1),
                     mask=torch.zeros(396,dtype=torch.bool), id=torch.full((396,),-1),
                     is_pred=torch.zeros(396,dtype=torch.bool))
        layers.append(SimpleNamespace(attn_caches={"obs":cache},
                      _snapshot_cache_slots=SharedSelfAttention._snapshot_cache_slots))
    for frame in range(3):
        incoming = rows(frame, 1, 0)
        old = layers[0].attn_caches["obs"]["mask"].clone()
        slots, victims = policy.plan(old, 192, incoming)
        saved = policy.capture_evicted(layers, "obs", victims)
        ids = native_ids(incoming)
        for layer, attn in enumerate(layers):
            cache = attn.attn_caches["obs"]
            cache["mask"][victims] = False
            cache["mask"][slots] = True
            cache["id"][slots] = frame
            cache["k"][0,slots,0] = ids.float() + layer
            cache["v"][0,slots,0] = ids.float() + 10 + layer
        policy.commit(slots, incoming, old)
        policy.retain_observed(layers, "obs", incoming, saved, [])
    for layer, attn in enumerate(layers):
        cache = attn.attn_caches["obs"]
        ids = policy.data["memory_id"][cache["mask"]]
        assert ids.sort().values.tolist() == list(range(0, 768, 2))
        torch.testing.assert_close(cache["k"][0,cache["mask"],0], ids.float()+layer)
        torch.testing.assert_close(cache["v"][0,cache["mask"],0], ids.float()+10+layer)


@torch.no_grad()
def test_prediction_pair_restores_grounded_native_layers():
    from test_global_kv_retention import tiny_model, model_input, cache_snapshot, assert_cache_equal

    model = tiny_model()
    policy = FrozenMemoryRetention("cpu", lambda n, cells, query_frame: torch.tensor(cells).float(),
                                   (4, 20), observed_prefix=lambda: 1)
    model.mot.retention_policies["test"] = policy

    def forward(time, update, action=False):
        sample = model_input(time, action)
        sample["rgb_only"] = True
        del sample["tactile_global_latent"], sample["tactile_sensor_ids"]
        if action:
            sample["grid_id"][0, 0] += torch.arange(1, 3)/13
        else:
            sample["grid_id"][0, 2] = torch.arange(4)
        model(sample, update_cache=update, cache_name="test", action_mode=action)

    forward(0, 2)
    before = cache_snapshot(model)
    state = policy.snapshot()
    with model.prediction_transaction("test"):
        forward(1, 0)
        forward(1, 1)
        assert cache_snapshot(model)[0]["is_pred"].any()
        forward(1, 0, action=True)
        forward(1, 1, action=True)
    assert_cache_equal(before, cache_snapshot(model))
    torch.testing.assert_close(state, policy.snapshot(), rtol=0, atol=0)


@torch.no_grad()
def test_fm_archive_trace_matches_streamed_layer_keys_and_values():
    from copy import deepcopy
    from n0_twam.models.ikv_training import run_ikv_masked_training
    from training.parallel_scorer.archive import replay_history
    from test_global_kv_retention import tiny_model

    torch.manual_seed(23)
    online = tiny_model(False).mot
    packed = deepcopy(online)
    policy = FrozenMemoryRetention("cpu", lambda n, cells, t: -torch.tensor(cells).float(),
                                   (2, 22), observed_prefix=lambda: 4)
    online.retention_policies["test"] = policy
    # Four video/action frames, two RGB patches and one action position per frame.
    video = 2*torch.arange(4).repeat_interleave(2)
    action = 2*torch.arange(4)+1
    phase = torch.cat((video, video, action, action))
    clean = torch.tensor([False]*8+[True]*8+[False]*4+[True]*4)
    kind = torch.tensor([0]*16+[1]*8)
    layout = dict(seq=torch.zeros_like(phase), phase=phase, clean=clean, kind=kind)
    trace = []
    times = torch.arange(3).repeat_interleave(2)
    replay_history(times, torch.zeros_like(times), 2, [2,0], lambda ids,t: -ids.float(), trace)
    spec = dict(target_phase=6, video_scores=torch.tensor([0,0,0,0,1,1,0,0]), budgets=[2,22,0])
    memory = dict(layout=layout, splits=[8,8,4,4,0,0,0], rows=dict(world_time_id=phase.float()/2),
                  config=dict(capacity=24, compact_attention=True, scorer_query=spec, archive_execution=trace,
                              query_retained=torch.tensor([0,1]), target_history=torch.empty(0,dtype=torch.long)))
    from n0_twam.models.scorer_support import apply_scorer_support
    support = apply_scorer_support(None, memory, spec)["noisy"]
    assert support[5, 8:10].all()  # Grounded action sees the committed archive.
    assert not support[6:, 8:16].any()  # Incoming target occupies both RGB slots.
    hidden = torch.randn(1,24,4)
    text = torch.randn(1,3,4)
    ts, emb = torch.randn(1,24,6,4), torch.randn(1,24,4)
    rope = torch.polar(torch.ones(1,24,1,2), torch.randn(1,24,1,2))
    reference = []
    for attention in packed.shared_attn:
        attention.register_forward_pre_hook(lambda module,args: reference.append((args[1],args[2])))
    packed_output = run_ikv_masked_training(packed, hidden, text, ts, emb, rope, memory)
    assert len(reference) == 2
    streamed = []
    for attention in online.shared_attn:
        attention.register_forward_pre_hook(lambda module,args: streamed.append((args[1],args[2])))
    for stage in range(6):
        streamed.clear()
        is_action = stage % 2
        idx = torch.where(clean & (phase == stage))[0]
        n = len(idx)
        splits = [0,n,n,n] if not is_action else [0,0,n,n]
        slices = list(zip(online.expert_names, splits, splits[1:]))
        metadata = {k:v[:n] for k,v in rows(stage//2,1,is_action).items()}
        online(hidden[:,idx], text, ts[:,idx], emb[:,idx], rope[:,idx], slices,
               cache_name="test", update_cache=2, cache_metadata=metadata)
        for layer, attention in enumerate(online.shared_attn):
            for actual, expected in zip(streamed[layer], reference[layer]):
                torch.testing.assert_close(actual, expected[:,idx], rtol=2e-5, atol=3e-6)
            cache = attention.attn_caches["test"]
            ids = policy.data["memory_id"][cache["mask"]]
            patch = ids//2
            address = torch.where(ids%2 == 0, 8 + patch//192*2 + patch%192, 20 + patch//12)
            for name, values in zip(("k","v"),reference[layer]):
                torch.testing.assert_close(cache[name][:,cache["mask"]], values[:,address],
                                           rtol=2e-5, atol=3e-6)

    # The first denoising pass consumes exactly the history left after reserving
    # its incoming patches, including the action history from prior frames.
    idx = torch.where(~clean & (phase == 6))[0]
    n = len(idx)
    streamed.clear()
    metadata = {k: v[:n] for k, v in rows(3, 1, False).items()}
    prediction = online(hidden[:, idx], text, ts[:, idx], emb[:, idx], rope[:, idx],
                        [("video", 0, n), ("action", n, n), ("tactile", n, n)],
                        cache_name="test", update_cache=0, cache_metadata=metadata)
    torch.testing.assert_close(prediction, packed_output[:, idx], rtol=2e-5, atol=3e-6)
    for actual, expected in zip(streamed, reference, strict=True):
        for a, b in zip(actual, expected, strict=True):
            torch.testing.assert_close(a, b[:, idx], rtol=2e-5, atol=3e-6)

    online(hidden[:, idx], text, ts[:, idx], emb[:, idx], rope[:, idx],
           [("video", 0, n), ("action", n, n), ("tactile", n, n)],
           cache_name="test", update_cache=1, cache_metadata=metadata)
    idx = torch.where(~clean & (phase == 7))[0]
    n = len(idx)
    streamed.clear()
    metadata = {k: v[:n] for k, v in rows(3, 1, True).items()}
    prediction = online(hidden[:, idx], text, ts[:, idx], emb[:, idx], rope[:, idx],
                        [("video", 0, 0), ("action", 0, n), ("tactile", n, n)],
                        cache_name="test", update_cache=0, cache_metadata=metadata)
    torch.testing.assert_close(prediction, packed_output[:, idx], rtol=2e-5, atol=3e-6)
    for actual, expected in zip(streamed, reference, strict=True):
        for a, b in zip(actual, expected, strict=True):
            torch.testing.assert_close(a, b[:, idx], rtol=2e-5, atol=3e-6)
