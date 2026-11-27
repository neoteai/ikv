# N0-TWAM executor training

## Shared objective

The observation encoder, temporal grid, teacher forcing, noise/LR schedules,
trainable parameters, action/tactile targets and loss weights are shared. IKV
changes historical condition visibility only. It does not discard current RGB patches.
DINOv2 visual/tactile features remain independent index metadata. Contact duration
uses world-time steps. Stage 1 samples weights from 3 × Dirichlet(1,1,1) for
recency/contact/prototype terms per masking decision, alongside the existing
slot-quota sampler. Inference fixes all three weights at 1, with threshold 0.75
and no score normalization or random mixing. See HEURISTIC_SPARSE_KV.md and
TACTILE_SEMANTIC_SIDECARS.md.

## Task CLI

    python scripts/task_pipeline.py prepare --task /path/to/task.json --stage all --device cuda
    python scripts/task_pipeline.py check --task /path/to/task.json --mode baseline
    python scripts/task_pipeline.py check --task /path/to/task.json --mode ikv
    python scripts/task_pipeline.py train --task /path/to/task.json --mode baseline --gpus 8
    python scripts/task_pipeline.py train --task /path/to/task.json --mode ikv --gpus 8

The task training object owns steps, save interval, LR and accumulation. Full
checkpoint resume preserves optimizer, scheduler, rank RNG and data position.
Do not shorten num_steps for timing because it participates in the LR schedule.

## Within-update workload grouping

IKV_GROUP_WITHIN_UPDATE=1 uses the production WithinUpdateDistributedSampler for
distributed singleton IKV. It reorders samples inside the original effective batch
only, preserves each update's example multiset, and leaves partial epoch windows
untouched. Seeded shuffling, padding, complete corpus, objective and retention
formulas stay unchanged. The sampler layout is recorded in full checkpoint
metadata and resume rejects a mismatched layout.


### Absolute EEF action layout and normalized loss

For absolute EEF rotation-6D tasks, the resolved training and serving configs
use physical bounds [-1, 1] for the six rotation entries of each active arm.
Other dimensions
retain the task's fitted bounds. Positions and grippers are not silently clipped.
A single-arm trajectory supervises 10 packed source columns, even in a
20-column Parquet file. Dual-arm trajectories supervise all 20. The same mask
is applied to the measured cold seed and subsequent actions. Tensor losses now
average over the actual active channels. The effective bounds and active
channel layout are part of the checkpoint resume contract. Use a new run
when either differs; compare task space metrics separately from normalized MSE.

## Stage 3 executor adaptation

Start with the Stage 1 checkpoint directory containing `transformer/` and the
trained Stage 2b scorer. Reuse the training manifest prepared for GRPO. Each
record identifies the expert batch, scorer features, observed frames and their
native visual and tactile KV addresses. The scorer ranks historical candidates
within each modality. Current observations are retained and action history uses FIFO.

```bash
torchrun --standalone --nproc-per-node=1 -m training.executor_guided \
  --task-config "$TASK_CONFIG" --stage1-checkpoint "$STAGE1_CHECKPOINT" \
  --scorer "$STAGE2_SCORER" --manifest "$TRAIN_MANIFEST" \
  --steps 2000 --save-every 100 --output runs/stage3
```

The trainer reads the task’s modality capacities by default. Use `--budgets VIDEO ACTION TACTILE` for an explicit override. The NeoSim-MEM examples use 24 frames of observation capacity, including the current frame. Each RGB view contributes 1,536 slots and each tactile sensor contributes 384 slots. For the single-arm tasks the video/action/tactile budgets are `3072 512 768`; for the dual-arm tasks they are `4608 512 1536`. The example runs 2,000 optimizer updates. Each checkpoint contains
the adapted transformer and records the scorer digest and budgets in
`train_meta.json`. Use the same scorer and budgets for inference.

### Stage 3 training performance

The executor trainer precomputes the frozen scorer's read and commit decisions
for each training query. It retains CPU selection plans and releases the scorer
before optimizer updates. Each update still samples fresh flow times and noise.
Keep the checkpoint, manifest and feature banks fixed for the run. A new run
rebuilds plans from its own inputs.

On a single node with sufficient shared memory, workers divide the planning
pass across GPUs and map the resulting plans from shared CPU storage. On hosts
without shared temporary storage each rank can prepare its own copy. Startup
time and host memory therefore depend on the size and length of the manifest.

Stage 3 consumes the scorer's selection trace for attention. The optimized
executor evaluates the clean history and the noisy target tokens needed for
the final-frame loss. It checks that every retained query can still read all
its keys. With a contact gate enabled the executor keeps the full sequence.
Pass `--reference-path` to replay the scorer for each query and use the full
sequence, including for comparisons against earlier runs. The trainer prints
the global mean loss and wall time at each optimizer update. Pass `--wandb`
to log both at their optimizer step. Set `WANDB_PROJECT`, `WANDB_TEAM_NAME`
and `WANDB_RUN_NAME` to select the project, team and run name.

### Full-trajectory Stage 3

Use `--supervision trajectory` with a manifest containing exactly one complete
record per episode. Each record sets `supervision: "trajectory"`,
`trajectory_frames`, and monotonically increasing stored causal anchors
starting at frame zero. `query_frame` is the final observed anchor. Native
video and tactile maps cover all frames with nonnegative feature-cell IDs.
The feature bank must include every stored anchor. The executor batch is the
same complete RGB, tactile and normalized expert-action sequence used in Stage 1.

The executor shuffles episodes with DistributedSampler and computes the native
Stage 1 video, action and tactile losses across the full sequence. It samples
one-to-four-frame temporal chunks, flow times and noise through the same Trainer
input preparation. Local tactile conditioning and same-chunk observed video
conditioning follow Stage 1. By default, `--capacity-sampling stage1` draws one integer capacity per
trajectory using the exact Stage 1 sampler and modality allocation, including
the configured minimum and fixed action window. The frozen scorer replays only
the sampled chunk size with those sampled capacities before the executor pass.
It stays frozen on the GPU; no selection plan from a different capacity is reused.
`--capacity-sampling fixed` explicitly opts into precomputed plans for all four
chunk sizes at the maximum capacity. Dense heuristic sidecars are unused in this mode.
Final-frame pruning is disabled because all noisy frames contribute to the loss.
Each accumulation micro-batch synchronizes FSDP gradients into shards, matching
Stage 1 and avoiding full-gradient accumulation on long trajectories.

Stage 3 starts a fresh optimizer from the requested Stage 1 checkpoint. Its
observation retention is learned by the frozen scorer and action retention is
FIFO. Stage 1 uses heuristic retention with sampled heuristic weights; Stage 3
uses the trained scorer in evaluation mode. Random-capacity Stage 3 logs global
minimum, maximum and mean sampled capacity alongside each optimizer-step loss.
The `query` supervision mode retains the earlier final-frame recipe for existing
runs and reward comparisons. Use distinct run IDs when changing the objective.
