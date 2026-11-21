# VPP2 with IKV

Install IKV in the upstream policy environment with `pip install "$IKV_ROOT[scorer]"`.
In the [upstream repository](https://github.com/roboterax/video-prediction-policy-2.git), run the following commands.

```sh
git checkout a103a1e1784d3e45014549a82238894d3ed85959
git apply --check "$IKV_ROOT/other_models_ikv/vpp2/upstream.patch"
git apply "$IKV_ROOT/other_models_ikv/vpp2/upstream.patch"
```

Configure `configs/robodojo/ikv_example.yaml` and evaluate with the official RoboDojo harness.

## Executor training

Apply the training extension after the upstream integration.

```sh
git apply "$IKV_ROOT/other_models_ikv/vpp2/training.patch"
```

Prepare each training example with a boolean `ikv_history_keep` in native
historical patch order. Use `other_models_ikv.runtime.training.heuristic_history`
with world-time metadata for the first stage. Continue from its executor
checkpoint with `scorer_history` for the second stage, using the frozen scorer,
the query packet and the map from native slots to scorer cells. Both stages
use the upstream optimizer and flow-matching loss.
Use one example per device microbatch and gradient accumulation. Order the observed video condition oldest to newest, ending with the current frame. Both video-only and joint video/action training accept the same mask.

For the native Hydra trainer, set the dataset in the training configuration:

```yaml
data:
  train:
    _target_: other_models_ikv.vpp2.dataset.HistoryDataset
    manifest: /path/to/train.txt
    stage: heuristic
  val:
    _target_: other_models_ikv.vpp2.dataset.HistoryDataset
    manifest: /path/to/validation.txt
    stage: heuristic
```

Each manifest lists one PyTorch packet path per line, relative to the manifest.
Each packet contains an unbatched native training sample under `sample`,
including its observed `condition_video` and normalized actions for joint
training. For stage one, store the keyword arguments to `heuristic_plan`
under `heuristic`; weights are resampled on each read. For stage two, set
`stage: scorer` and store the boolean tensor produced by `scorer_history`
under `scorer_plan`. Generate it for that exact observation prefix and patch
layout before training. The trainer collates the samples and performs its
usual forward, backward and optimizer update.

Use a complete VPP2 YAML with model and optimizer settings, the dataset above,
`batch_size: 1`, and `train_mode: video_only` or `joint`. Launch the native
trainer through the IKV entry point in the patched VPP2 environment:

```sh
python -m other_models_ikv.vpp2.train --config train.yaml
python -m other_models_ikv.vpp2.train --config train.yaml \
  data.train.stage=scorer data.val.stage=scorer \
  resume_ckpt="$STAGE1_WEIGHTS" output_dir="$STAGE2_OUTPUT"
```

Use the first stage's weight checkpoint from the same model architecture.
The second command initializes the executor from those weights and starts a
fresh optimizer. For multiple GPUs use the environment's Accelerate launcher
with the same module and arguments.

For T-shaped observations, order the scorer features by frame, camera (head,
left wrist, right wrist), row and column of the 8×8 scorer grid. Generate
the weighted mapping with the native latent patch height and width:

```python
from other_models_ikv.runtime.training import scorer_history
from other_models_ikv.vpp2.dataset import tshape_history_map

rows, weights = tshape_history_map(history_frames, patch_height, patch_width)
plan = scorer_history(scorer, packet, rows, history_budget, weights=weights, return_plan=True)
```

The weights account for patches crossing a camera boundary and for partial
overlap with scorer cells within each camera.
