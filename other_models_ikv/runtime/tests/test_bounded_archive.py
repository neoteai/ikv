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
