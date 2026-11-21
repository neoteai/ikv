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
