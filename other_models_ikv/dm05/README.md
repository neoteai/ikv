# DM0.5 observation memory

The adapter adds IKV memory selection to DM0.5. Install the matching OpenDM
revision in the policy environment and apply the integration patch.

```bash
export IKV_ROOT=/path/to/ikv
git clone https://github.com/dexmal/opendm.git
cd opendm
git checkout 7d52f1591437332cb0157be3303c1c46da811344
git apply "$IKV_ROOT/other_models_ikv/dm05/upstream.patch"
export OPENDM_ROOT="$PWD"
pip install -e .
pip install --no-deps -e "$IKV_ROOT"
python -m pytest tests/test_dm05_observation_memory.py
```

Set `IKV_ROOT` to the IKV checkout before applying the patch. The [policy
adapter](model.py) implements the XPolicyLab interface for the official
RoboDojo evaluation harness. Set `OPENDM_ROOT` in the policy process to the
patched checkout so it can load the experiment configuration and model.

## Executor training

Apply the training extension after the upstream integration.

```sh
git apply "$IKV_ROOT/other_models_ikv/dm05/training.patch"
```

Prepare each training example with a boolean `ikv_history_keep` in native
historical patch order. Use `other_models_ikv.runtime.training.heuristic_history`
with world-time metadata for the first stage. Continue from its executor
checkpoint with `scorer_history` for the second stage, using the frozen scorer,
the query packet and the map from native slots to scorer cells. Both stages
use the upstream optimizer and flow-matching loss.
Supply the mask on each example before TrainingCollator padding.
