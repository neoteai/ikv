import pytest
import torch

from other_models_ikv.runtime.archive import ArchiveBank
from other_models_ikv.runtime.types import Candidate, Region


def test_pre_execution_kv_and_post_execution_eviction():
    bank = ArchiveBank(expected_layers=2)
    calls = []

    def score(patches):
        ids = tuple(p.uid for p in patches)
        calls.append(ids)
        return {uid: float(uid) for uid in ids}

    for step in range(4):
        uid = str(step)
        patch = Candidate(uid, step, (Region(uid, 0),))
        previous = bank.candidate_ids
        tx = bank.begin_step([patch], 2, score)
        expected = (*previous[-1:], uid)
        assert tx.selected_ids == expected
        for layer in range(2):
            key = torch.tensor([[[10. * layer + step]]])
            keys, values, valid = tx.layer(layer, key, -key)
            assert keys[:, valid].flatten().tolist() == [10 * layer + int(i) for i in expected]
            torch.testing.assert_close(keys, -values)
        assert bank.candidate_ids == previous
        tx.commit()
        assert calls[-1] == (*previous, uid)
        if previous:
            assert calls[-2] == previous
        assert bank.candidate_ids == (*previous, uid)[-2:]
        assert bank.bytes == len(bank.candidate_ids) * 2 * 2 * 4

    def fail_after_execution(patches):
        if any(p.uid == "4" for p in patches):
            raise ValueError("invalid post-execution scores")
        return score(patches)

    tx = bank.begin_step([Candidate("4", 4, (Region("4", 0),))], 2, fail_after_execution)
    for layer in range(2):
        tx.layer(layer, key, -key)
    with pytest.raises(ValueError, match="post-execution"):
        tx.commit()
    assert bank.candidate_ids == ("2", "3")


def test_grpo_history_matches_online_residents_and_execution_ids():
    from training.parallel_scorer.archive import replay_history

    bank = ArchiveBank(2)
    capacity = 5
    times = torch.arange(7).repeat_interleave(2)
    modes = torch.zeros_like(times)

    def score(ids, time):
        # Reorder survivors between steps, including exact ties.
        return (ids * (int(time) + 1) % 7).float()

    executed = []
    committed = []
    for t in range(7):
        trace = []
        past = replay_history(times, modes, t, [capacity, 0], score, trace)
        assert [sorted(read.tolist()) for read, _ in trace] == executed
        assert [kept.tolist() for _, kept in trace] == committed
        assert past.tolist() == [int(uid) for uid in bank.candidate_ids]
        fresh = [Candidate(f"{i:02}", t, (Region(str(t), 0),)) for i in (2*t, 2*t+1)]

        def online_score(candidates):
            ids = torch.tensor([int(c.uid) for c in candidates])
            return dict(zip((c.uid for c in candidates), score(ids, t).tolist()))

        tx = bank.begin_step(fresh, capacity, online_score)
        keep = score(past, t).argsort(descending=True, stable=True)[:capacity-2]
        expected = sorted(past[keep].tolist() + [2*t, 2*t+1])
        executed.append(expected)
        assert [int(uid) for uid in tx.selected_ids] == expected
        for layer in range(2):
            keys = torch.tensor([2*t, 2*t+1]).float()[None, :, None] + 100*layer
            actual, _, valid = tx.layer(layer, keys, -keys)
            assert actual[:, valid].flatten().tolist() == [i+100*layer for i in expected]
        tx.commit()
        committed.append([int(uid) for uid in bank.candidate_ids])


def test_executor_training_scores_only_resident_history():
    from other_models_ikv.runtime.training import scorer_history

    class Scorer(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.scale = torch.nn.Parameter(torch.ones(()), requires_grad=False)
            self.calls = []

        def forward(self, features, query_time, **kwargs):
            ids = features.flatten()
            self.calls.append(ids.tolist())
            # At the final query a discarded patch would win if considered.
            return -ids if query_time == 3 else ids

    model = Scorer().eval()
    ids = torch.arange(8)
    packet = dict(features=ids.float()[:, None], text=torch.zeros(1),
                  times=ids//2, xy=torch.zeros(8, 2), modalities=ids*0,
                  sensors=ids*0, query_time=3)
    keep = scorer_history(model, packet, ids[:6, None], 1)
    assert model.calls == [[0, 1], [0, 1, 2, 3], [1, 2, 3, 4, 5], [3, 4, 5]]
    assert keep.nonzero().flatten().tolist() == [3]
    for count in (0, 2, 4):
        plan = scorer_history(model, packet, ids[:count, None], 12, return_plan=True)
        assert plan.shape == (count // 2 + 1, count)
        assert plan[-1].all()
        for frame, read in enumerate(plan[:-1]):
            assert torch.equal(read, ids[:count] < (frame + 1) * 2)



def test_vpp2_historical_kv_cannot_see_future_or_final_evictions():
    from other_models_ikv.runtime.training import video_attention

    tokens = torch.zeros(1, 10, 8)
    keep = torch.tensor([False, True, True, False])
    import pytest
    with pytest.raises(ValueError, match="one archive read per observed frame"):
        video_attention(None, keep, tokens, 3, 2, 12)
    plan = torch.stack((torch.tensor([True, True, False, False]), torch.ones_like(keep), keep))
    mask = video_attention(None, plan, tokens, 3, 2, 12)
    # Two early frames reconstruct their own observed prefix. The third reads
    # the chosen history and itself. The noisy targets retain the final keep.
    for start, expected in [(0,[0,1]), (2,[0,1,2,3]), (4,[1,2,4,5])]:
        for row in mask[start:start+2]:
            assert row.nonzero().flatten().tolist() == expected
    assert mask[6].nonzero().flatten().tolist() == [1,2,*range(4,12)]


def test_vpp2_reconstructs_each_sparse_read_before_the_final_query():
    from other_models_ikv.runtime.training import heuristic_plan, video_attention

    times = torch.arange(3).repeat_interleave(2)
    zeros = torch.zeros_like(times)
    plan = heuristic_plan(1, times, 3, is_visual=zeros, contact_duration=zeros,
                          class_recency=zeros, task_similarity=zeros)
    assert [r.nonzero().flatten().tolist() for r in plan] == [
        [0, 1], [0, 2, 3], [2, 4, 5], [4]]
    mask = video_attention(None, plan[None], torch.zeros(1, 10, 8), 4, 2, 10)
    assert mask[4].nonzero().flatten().tolist() == [2, 4, 5]
    assert mask[6].nonzero().flatten().tolist() == [4, 6, 7]
    assert mask[8].nonzero().flatten().tolist() == [4, 6, 7, 8, 9]


def test_dm05_heuristic_cannot_recover_an_evicted_patch(monkeypatch):
    from other_models_ikv.runtime import training

    monkeypatch.setattr(training, "sample_training_weights", lambda **kwargs: torch.ones(3))
    times = torch.tensor([0., 8., 16.])
    fields = dict(times=times, decision_time=100., is_visual=torch.ones(3),
                  contact_duration=torch.zeros(3), class_recency=torch.ones(3),
                  task_similarity=torch.tensor([0.2, 0., 0.]))
    # Patch zero wins a full-history ranking at t=100 but fell outside the
    # two-slot archive at t=16. The only eligible patches now are 1 and 2.
    assert training.heuristic_scores(**fields).argmax().item() == 0
    assert training.heuristic_history(1, **fields).tolist() == [False, False, True]

def test_heuristic_uses_the_same_budget_during_warmup():
    from other_models_ikv.runtime.training import heuristic_history

    for count in (0, 2, 4):
        times = torch.arange(count) // 2
        zero = torch.zeros_like(times)
        keep = heuristic_history(12, times=times, decision_time=2, is_visual=times >= 0,
                                 contact_duration=zero, class_recency=zero, task_similarity=zero)
        assert torch.equal(keep, torch.ones(count, dtype=torch.bool))


def test_vpp2_encodes_observations_independently_at_native_anchors():
    from types import SimpleNamespace
    from other_models_ikv.vpp2.dataset import encode_observations

    calls = []
    def encode(frames, *, tiled):
        calls.append((frames.shape[2], tiled))
        return frames.cumsum(2)[:, :, ::4]

    model = SimpleNamespace(vae=SimpleNamespace(temporal_downsample_factor=4),
                            _encode_video_latents=encode)
    video = torch.arange(1., 10.).reshape(1, 1, 9, 1, 1)
    current = torch.full_like(video[:, :, :1], 17.)
    latents = encode_observations(model, video, current, tiled=True)
    assert latents.flatten().tolist() == [1., 5., 9., 17.]
    assert calls == [(1, True)] * 4
