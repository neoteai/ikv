# Stage 3 profiling and repeated-KV gradient accumulation

Stage 3 uses the unchanged executor FM objective and frozen scorer selection.
Profile execution separately from policy/data changes. Do not infer scorer cost
by subtracting timings from different training runs or hardware.

## Measurements (2026-11-28)

Nonblocking Python main-thread stack sampling at 5 Hz on a running eight-GPU
RTX PRO 5000 72GB job yielded two usable rank profiles, each about 357 seconds.
Six other nonblocking samplers stalled on changing stacks and were stopped;
those profiles were excluded. No training process was paused or modified.
The usable samples attributed about 66.2% of wall time to backward (including
FSDP communication/waits), 28.3% to executor forward/loss, 1.0% to scorer replay,
2.2% to input preparation, and the remainder to loading, clipping and other work.
These are sampling estimates, not synchronized CUDA timings, and do not separate
communication from backward kernels or constitute an eight-rank critical-path trace.

An independent RTX 4090 / PyTorch 2.9 CUDA experiment used five real NeoSim
scorer traces, with 24 heads, head dimension 128, BF16 activations, the same
16384 packed-key limit, and identical Q/K/V/upstream gradients for each A/B pair.
For a 185-anchor Cup trace, the original attention forward/backward GPU profile
attributed 31.3% to indexed gradient accumulation and 14.0% to FP32 temporary
conversions. Increasing packed-key capacity alone did not remove that overhead.

The new reduction groups repeated destination indices once per forward, sharing
that detached index metadata across all model layers. One Triton kernel reads
the BF16/FP16/FP32 source gradients, accumulates in FP32, and writes each destination
once per packed chunk. It removes the large FP32 source copies and contended
atomics. Query/key groups, FlashAttention calls, capacities, samples, noise,
scorer weights, optimizer and losses are unchanged.

Representative independent attention backward times:

| Trace | Latent anchors | Reference | Fused reduction |
| --- | ---: | ---: | ---: |
| Cup | 185 | 385 ms | 228 ms |
| Hidden USB | 12 | 5.10 ms | 3.34 ms |
| Ordered gears | 46 | 61.1 ms | 34.3 ms |
| Symbol to slot | 12 | 5.03 ms | 3.33 ms |
| Tactile chip | 39 | 48.9 ms | 28.0 ms |

These are **attention submodule** timings on an independent GPU, not a measured
speedup of an entire eight-GPU optimizer step. Preparation of reduction metadata
is paid once per executor forward and amortized over all attention layers.
The production job uses a different GPU/PyTorch version and was left running
its existing code. Full-job throughput needs a later isolated or naturally
scheduled run; do not restart an active job merely to obtain this measurement.

## Numerical contract and fallback

Repeated native K/V indices remain additive, with FP32 accumulation and final
conversion to the original K/V dtype. Grouped reduction uses stable source order;
CUDA `index_add_` uses unspecified atomic ordering, so ordinary FP32 roundoff
can differ. The attention forward and visibility are unchanged. The real-trace
A/B tests had equal forward outputs and equal final BF16 K/V gradients; small
Q-gradient differences from FlashAttention backward were below 3e-5 relative L2.
A two-layer executor test with activation checkpointing had identical loss,
all 170 tested parameter gradients, and AdamW-updated parameters.

CUDA with Triton uses the fused reduction by default when precomputed reduction
metadata is present. CPU, unsupported layouts/dtypes, missing Triton, and
deterministic-algorithm mode use the reference path. To explicitly disable it:

```bash
export IKV_FUSED_KV_GRADIENTS=0
```

This switch is for a **new process**. Do not change module files or mutate a live
training process to apply an optimization.

Run the relevant checks from the repository root:

```bash
python -m pytest -q tests/test_indexed_gradients.py tests/test_masked_ikv_training.py \
  tests/test_scorer_grpo.py tests/test_parallel_scorer_training.py
python tests/smoke_indexed_gradients_cuda.py
python tests/smoke_compact_backward_cuda.py
```

For low-impact observation of an existing job, nonblocking sampling can be used
on specific worker PIDs. Collect logs and bound the profiler process lifetime;
terminate only the profiler if it fails to finish. `--nonblocking` avoids stopping
the target but can produce incomplete samples from concurrently changing stacks.
For exact GPU/communication timelines, use an isolated launch with a CUDA profiler.
