# Parallel IKV scorer

The scorer ranks historical RGB and tactile patches for N0-TWAM. Frozen Qwen3.5-0.8B encoders produce an 8 × 8 feature grid per sensor image and embeddings for the task instruction. The 10M-parameter scorer conditions on the instruction and predicts one logit per candidate patch. During GRPO and online inference, the pre-execution call scores the patches still in the archive. Their indices select historical KV after reserving slots for the incoming observation. After execution, the scorer ranks the previous archive together with newly observed patches to choose which KV to retain for the next step. Visual and tactile history have separate retrieval budgets.

## Supervised training

Install the scorer dependencies with `pip install ".[scorer]"`. Set `DATASET` to the annotation release, `MEDIA_ROOT` to the source videos, and `QWEN_MODEL` and `QWEN_REVISION` to the local encoder checkpoint and its immutable revision. From the IKV checkout, run:

```bash
python -m training.parallel_scorer.annotations \
  --dataset "$DATASET" --media-root "$MEDIA_ROOT" --match-media --output manifests

python -m training.parallel_scorer.train \
  --manifest manifests/train.jsonl --validation manifests/validation.jsonl \
  --raw-model "$QWEN_MODEL" --revision "$QWEN_REVISION" --output runs/scorer
```

The manifest builder matches MP4 files by byte length and SHA-256. If your media already follows the paths in the Parquet `views` column, omit `--match-media`. The released trajectory split yields 5,818 training and 1,034 validation queries. The 521 single-frame queries supply context only.

The default recipe runs 16,000 optimizer updates. Historical patch labels supervise a half mean-squared error on sigmoid scores and a pairwise ranking loss with weight 0.1. Each query contributes equally. The sampler draws 4,096 pairs per query and discards equal-label pairs. Use `--resume` with the same output directory to restore the optimizer, data cursor and RNG state.

For repeated SFT runs with frozen encoders, cache each split once:

```bash
for split in train validation; do
  python -m training.parallel_scorer.prepare \
    --manifest "manifests/$split.jsonl" --model "$QWEN_MODEL" \
    --revision "$QWEN_REVISION" --output "features/$split"
done

python -m training.parallel_scorer.train \
  --manifest features/train/manifest.jsonl --validation features/validation/manifest.jsonl \
  --revision "$QWEN_REVISION" --output runs/scorer-cached
```

## Executor-guided GRPO

Start with the supervised scorer and a frozen Stage 1 N0-TWAM executor. Each training record pairs a scorer feature packet with an expert latent batch, a subsequent prediction target, and the mapping from native KV slots to scorer patches. Each RGB slot uses its matching patch. Each tactile slot averages its aligned 2 × 2 block from the same sensor and frame.

Build the NeoSim feature bank from the released annotations and source videos, then align it to the prepared executor task. Use the same encoder revision and sensor mapping as supervised training. If the videos use their original names, pass `--media-map` with the mapping from release IDs to local MP4 paths.

```bash
python -m training.parallel_scorer.prepare_neosim_bank \
  --dataset "$DATASET" --media-root "$MEDIA_ROOT" --task "$TASK_NAME" \
  --model "$QWEN_MODEL" --revision "$QWEN_REVISION" --output "$SFT_BANK_ROOT"

python -m training.parallel_scorer.prepare_neosim_rl \
  --sft-root "$SFT_BANK_ROOT" --n0-root "$N0_TASK_ROOT" --output manifests-rl
```

Copy [rl.example.yaml](rl.example.yaml) to the experiment directory. Set the scorer checkpoint, Stage 1 resolved configuration and transformer directory, training manifest (`manifests-rl/train.aligned.jsonl`), and output directory. Use `held_out_manifest` for the corresponding validation manifest. Calibration and policy updates both use the capacities in the resolved Stage 1 configuration. To train across other budgets, supply `budget_choices` as triples of native video, action and tactile slot counts.

```bash
python -m training.parallel_scorer.train_rl --config "$GRPO_CONFIG"
```

The recipe calibrates video, action and tactile loss scales on FIFO selections from training queries, using up to eight queries per task and four noise draws per query. During each of 650 updates, four ordered selections per query share the target, noise and budgets. Each channel contributes one third of the normalized flow-matching reward. Query sensitivity weights the clipped policy objective; the centered-logit SFT anchor uses a uniform query average. For multiple GPUs, launch the same module under `torchrun`, with one executor and scorer replica per rank.

## Executor adaptation and serving

Use the trained GRPO scorer with the [Stage 3 executor training command](../../docs/IKV_POST_TRAINING.md#stage-3-executor-adaptation). Serving requires the same scorer weights, encoder revision, sensor IDs and native budgets as the executor checkpoint. Set `STEP_SECONDS` to the seconds per executor world-time step.

```bash
python -m training.parallel_scorer.serve \
  --checkpoint "$STAGE2_SCORER" --encoder "$QWEN_MODEL" \
  --encoder-revision "$QWEN_REVISION" --step-seconds "$STEP_SECONDS"
```

The service caches context-independent encoder features and recomputes history scores at each decision. The executor retains the current observations and uses the remaining observation slots to retrieve historical native KV. See the [deployment guide](../../docs/DEPLOY.md) for executor setup.
