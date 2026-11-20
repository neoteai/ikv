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
