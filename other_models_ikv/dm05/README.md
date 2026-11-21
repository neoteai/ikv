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
with chronological world-time metadata for the first stage. It replays archive
eviction at each observation before selecting the final prefix. Continue from its executor
checkpoint with `scorer_history` for the second stage, using the frozen scorer,
the query packet and the map from native slots to scorer cells. Both stages
use the upstream optimizer and flow-matching loss.
Use one episode per device microbatch. Supply historical camera images in
chronological order, with the same camera layout as the current observation.
The mask addresses native image tokens in frame, camera, row and column order.
Reserve enough history slots in the prefix for the selected patches. Training
recomputes each selected observation through the native prefix encoder and
gathers its per-layer keys and values into those slots before the action loss.

To use prepared training samples, set the following fields in the native
`DM05Exp` configuration:

| Field | Value |
| --- | --- |
| `data_config.ikv_manifest` | Text file listing one PyTorch packet path per line, relative to the manifest |
| `data_config.ikv_stage` | `heuristic` for the first stage or `scorer` for the second |
| `data_config.norm_stats_root` | Directory containing the `norm_stats.json` used to normalize the packet actions |
| `model_config.model_name_or_path` | Native model and processor checkpoint. For the scorer stage, use the first stage's saved checkpoint |
| `trainer_config.output_dir` | Separate output directory for each stage |

Store the preprocessed OpenDM example under `sample`, preserving the singleton
batch axes expected by its collator. Store keyword arguments for
`heuristic_history` under `heuristic` or the frozen scorer's boolean selection
under `scorer_keep`. Set the tokenizer length and action horizon to match
the checkpoint and samples. Launch the configured experiment with OpenDM's
training command.
