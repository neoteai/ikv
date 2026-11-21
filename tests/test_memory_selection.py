import torch
import pytest
from training.memory.selection import evict, archive_replay, scorer_to_native, support_from_plan


def test_camera_row_mapping():
    source=torch.arange(192).reshape(1,3,8,8)
    native=scorer_to_native(source)
    assert native[0,:24].tolist()==list(range(8))+list(range(64,72))+list(range(128,136))
    assert native[0,24:32].tolist()==list(range(8,16))


def test_streaming_causality_and_no_resurrection():
    calls=[]
    def scorer(n, ids):
        assert (ids < n*192).all()
        calls.append((n, ids.clone()))
        return ids.float() * (-1 if n>=4 else 1)
    plan = archive_replay(6, scorer, budgets=(384,24), chunk_size=1)
    for t in range(1,6):
        resident = plan[12+t-1]
        resident = resident[(resident>=0)&(resident<6*192)]
        read = plan[2*t]
        read = read[(read>=0)&(read<6*192)]
        assert torch.isin(read,resident).all()
    assert max(len(ids) for _,ids in calls) <= 384+192


def test_ties_use_native_ids_and_overflow_is_error():
    assert evict([9,2,7],[0,0,0],[1,1,1],(0,0),(2,0)).tolist()==[2,7]
    with pytest.raises(ValueError,match="exceeds"):
        evict([],[],[],(193,0),(192,0))


def test_support_rejects_future():
    layout=dict(seq=torch.zeros(8,dtype=torch.long),phase=torch.tensor([0,2,0,2,1,3,1,3]),
        clean=torch.tensor([0,0,1,1,0,0,1,1],dtype=torch.bool),kind=torch.tensor([0,0,0,0,1,1,1,1]))
    p=torch.full((6,2),-1);p[2]=torch.tensor([0,2])
    support=support_from_plan(layout,p,2)
    assert support["noisy"][2].nonzero().flatten().tolist()==[2,6]
    p[0,0]=1
    with pytest.raises(ValueError,match="leakage"):
        support_from_plan(layout,p,2)


def test_native_two_frame_groups_never_consult_group_targets():
    plan=archive_replay(7,lambda n,ids:ids.float(),budgets=(768,48),chunk_size=2)
    assert plan.shape==(12,816)
    for stage,row in enumerate(plan[:8]):
        v=row[(row>=0)&(row<7*192)]
        assert (v < (stage//2)*2*192).all()
