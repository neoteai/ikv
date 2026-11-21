# LingBot-VA with IKV

Use LingBot-VA revision `7c6ffa9bfc4b83582cafc860fab4c82cc7deeeeb`.
Set `IKV_ROOT` to the IKV checkout. From the LingBot checkout run:

```sh
git apply "$IKV_ROOT/other_models_ikv/lingbot_va/upstream.patch"
export PYTHONPATH="$IKV_ROOT:$PWD/wan_va:${PYTHONPATH:-}"
```

## Training

For the first stage, set `model` to `lingbot` and `mode` to `heuristic` in the training JSON. Supply native-grid DINO patch features and the task-reference DINO vector in each episode's `ikv_index` sidecar. The adapter selects visual history from the observed prefix, reserves the current observation, and keeps the most recent actions. Each selection samples the three heuristic weights during training.

For the second stage, set `model_config.resume_from` to the first stage's checkpoint directory containing `transformer/` and choose a fresh `save_root`. The native trainer loads those executor weights before creating the optimizer. Prepare the train and validation plans from the task splits, three ordered camera streams, prepared task datasets and task configuration directory specified in the campaign JSON:

```sh
python -m training.memory.prepare_plans \
  --campaign "$CAMPAIGN" --checkpoint "$SCORER_CHECKPOINT" \
  --encoder "$QWEN_ENCODER" --encoder-manifest "$ENCODER_MANIFEST" \
  --output "$PLAN_ROOT"
```

The encoder manifest contains the pinned Hub revision and file digests. Set `model` to `lingbot`, `mode` to `scorer`, and `binding` to the resulting `binding.json` in the training JSON. Set `source_root` to the upstream checkout, `normalization` to the action statistics JSON, `save_root` to the run directory and `model_config` to the native model and dataset configuration. Set `model_config.used_action_channel_ids` in dataset column order to map measured actions to native model channels. The default maps 14 dual-arm action channels. Launch from the IKV checkout in the LingBot training environment:

```sh
torchrun --standalone --nproc-per-node=1 -m other_models_ikv.lingbot_va.train_cli --config "$TRAIN_CONFIG"
```

## Inference

Start the three-camera RGB scorer in the encoder environment:

```sh
python -m training.memory.online_scorer \
  --checkpoint "$SCORER_CHECKPOINT" --encoder "$QWEN_ENCODER" \
  --sensors observation.images.top observation.images.wrist_l observation.images.wrist_r \
  --step-seconds "$LATENT_STEP_SECONDS" --device cuda:0
```

Set `LATENT_STEP_SECONDS` to the interval between observed latent frames, in
seconds. For example, a stride of 12 source frames at 30 Hz gives 0.4.
Use the frozen encoder matching the scorer checkpoint.

In the policy environment set `IKV_SCORER_ENDPOINT` to the scorer HTTP endpoint
and `IKV_SCORER_SHA256` to the SHA-256 of the scorer checkpoint, then launch the upstream
policy server with its task configuration. Camera order must match training.
RobotWin uses the high, left wrist and right wrist views.

The adapter stores native keys after rotary encoding and keeps their paired
values. It maps patch scores to each camera's executor grid, including the
lower-resolution wrist views in the RobotWin layout. Observed actions use the
native window length. Predicted video conditions the action denoiser until
the next real observation updates the cache.
