"""Bounded FP32 accumulation of repeated native K/V gradient rows."""
import os
import torch

try:
    import triton
    import triton.language as tl
except ImportError:
    triton = None


if triton is not None:
    @triton.jit
    def _reduce_kv(DK, DV, ROWS, OFFSETS, ORDER, GK, GV,
                   WIDTH: tl.constexpr, HEAD_DIM: tl.constexpr,
                   KS0: tl.constexpr, KS1: tl.constexpr, KS2: tl.constexpr,
                   VS0: tl.constexpr, VS1: tl.constexpr, VS2: tl.constexpr,
                   BLOCK: tl.constexpr):
        group = tl.program_id(0)
        column = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
        valid = column < WIDTH
        row = tl.load(ROWS + group)
        start, stop = tl.load(OFFSETS + group), tl.load(OFFSETS + group + 1)
        destination = row * WIDTH + column
        dk = tl.load(DK + destination, valid, other=0)
        dv = tl.load(DV + destination, valid, other=0)
        head, dim = column // HEAD_DIM, column % HEAD_DIM
        for position in range(start, stop):
            source = tl.load(ORDER + position)
            dk += tl.load(GK + source * KS0 + head * KS1 + dim * KS2, valid, other=0).to(tl.float32)
            dv += tl.load(GV + source * VS0 + head * VS1 + dim * VS2, valid, other=0).to(tl.float32)
        tl.store(DK + destination, dk, valid)
        tl.store(DV + destination, dv, valid)


@torch.no_grad()
def prepare_gradient_reduction(indices):
    """Group repeated destinations once, sharing this plan across model layers."""
    if (triton is None or not indices.is_cuda or not indices.numel()
            or os.environ.get("IKV_FUSED_KV_GRADIENTS", "1") == "0"
            or torch.are_deterministic_algorithms_enabled()):
        return None
    ordered, order = torch.sort(indices, stable=True)
    rows, counts = torch.unique_consecutive(ordered, return_counts=True)
    offsets = torch.cat((counts.new_zeros(1), counts.cumsum(0)))
    return rows, offsets, order


def accumulate_key_value_gradients(dk, dv, indices, gk, gv, reduction=None):
    """Add both gradients without materializing full FP32 source copies.

    Repeated indices retain additive semantics and FP32 accumulation. With a
    precomputed reduction plan, each destination is written once and source
    rows are summed in stable order. CUDA index_add_ uses unordered atomics, so
    roundoff may differ. Set IKV_FUSED_KV_GRADIENTS=0 for the reference path.
    """
    use_kernel = (
        triton is not None and reduction is not None
        and dk.is_cuda and dv.device == dk.device
        and dk.dtype == dv.dtype == torch.float32
        and dk.ndim == dv.ndim == gk.ndim == gv.ndim == 3
        and dk.is_contiguous() and dv.is_contiguous()
        and indices.device == dk.device and gk.device == dk.device and gv.device == dk.device
        and indices.ndim == 1 and indices.is_contiguous()
        and indices.dtype in (torch.int32, torch.int64)
        and gk.shape == gv.shape and dk.shape == dv.shape
        and gk.shape[0] == indices.numel() and gk.shape[1:] == dk.shape[1:]
        and gk.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and gv.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and not torch.are_deterministic_algorithms_enabled()
        and os.environ.get("IKV_FUSED_KV_GRADIENTS", "1") != "0"
    )
    if not use_kernel:
        dk.index_add_(0, indices, gk.float())
        dv.index_add_(0, indices, gv.float())
        return
    if not indices.numel():
        return
    width = gk.shape[1] * gk.shape[2]
    rows, offsets, order = reduction
    with torch.cuda.device(dk.device):
        _reduce_kv[(rows.numel(), triton.cdiv(width, 256))](
            dk, dv, rows, offsets, order, gk, gv, width, gk.shape[2],
            *gk.stride(), *gv.stride(), BLOCK=256, num_warps=4)
