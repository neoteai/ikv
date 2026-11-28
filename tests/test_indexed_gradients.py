"""Repeated native KV rows preserve FP32 gradient sums and padding."""
import pytest
import torch
from n0_twam.models.indexed_gradients import accumulate_key_value_gradients, prepare_gradient_reduction


@pytest.mark.parametrize("device", ["cpu", "cuda"])
@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
@pytest.mark.parametrize("strided", [False, True])
def test_duplicate_rows_accumulate_exact_representable_values(monkeypatch, device, dtype, strided):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    torch.manual_seed(17)
    index = torch.tensor([7, 2, 7, 0, 7, 2, 4], device=device)
    shape = (7, 6 if strided else 3, 65)
    k = (torch.randint(-32, 32, shape, device=device).float() / 16).to(dtype)
    v = (torch.randint(-32, 32, shape, device=device).float() / 16).to(dtype)
    if strided:
        k, v = k[:, ::2], v[:, ::2]
    initial = torch.randint(-16, 16, (9, 3, 65), device=device).float() / 8
    expected_k, expected_v = initial.clone(), initial.clone()
    for row, dest in enumerate(index.tolist()):
        expected_k[dest] += k[row].float()
        expected_v[dest] += v[row].float()
    for enabled in ("0", "1"):
        monkeypatch.setenv("IKV_FUSED_KV_GRADIENTS", enabled)
        reduction = prepare_gradient_reduction(index)
        for plan in (None, reduction):
            dk, dv = initial.clone(), initial.clone()
            accumulate_key_value_gradients(dk, dv, index, k, v, plan)
            torch.testing.assert_close(dk, expected_k, rtol=0, atol=0)
            torch.testing.assert_close(dv, expected_v, rtol=0, atol=0)
            torch.testing.assert_close(dk[[1,3,5,6,8]], initial[[1,3,5,6,8]], rtol=0, atol=0)


@pytest.mark.parametrize("device", ["cpu", "cuda"])
def test_empty_and_sequential_chunks_preserve_initial_accumulator(monkeypatch, device):
    if device == "cuda" and not torch.cuda.is_available():
        pytest.skip("CUDA required")
    monkeypatch.setenv("IKV_FUSED_KV_GRADIENTS", "1")
    dk, dv = [torch.ones(4, 2, 32, device=device) for _ in range(2)]
    empty = torch.empty(0, dtype=torch.long, device=device)
    source = torch.empty(0, 2, 32, dtype=torch.bfloat16, device=device)
    accumulate_key_value_gradients(dk,dv,empty,source,source)
    assert dk.eq(1).all() and dv.eq(1).all()
    index = torch.tensor([2,2,0], device=device)
    source = torch.ones(3, 2, 32, dtype=torch.bfloat16, device=device)
    plan = prepare_gradient_reduction(index)
    for _ in range(3):
        accumulate_key_value_gradients(dk,dv,index,source,source*2,plan)
    assert dk[2].eq(7).all() and dv[2].eq(13).all()
    assert dk[0].eq(4).all() and dv[0].eq(7).all()
    assert dk[1].eq(1).all() and dk[3].eq(1).all()
