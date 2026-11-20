# IKV for other executors

Each adapter keeps the executor's native observation and action representations.
The scorer selects visual history for the executor to read; scorer features
do not replace its keys or values.

| Executor | Entry point |
| --- | --- |
| DM0.5 | [Observation memory](opendm/opendm/model/dm05/paper_memory.py) · [Policy adapter](dm05_policy/model.py) |
| LingBot-VA | [Training](lingbot_va/train.py) · [Inference](lingbot_va/README.md) |
| HWM-0 | [Native KV integration](vpp2_hwm/hwm0.patch) |
| VPP2 | [Native KV integration](vpp2_hwm/vpp2.patch) |

For HWM-0 and VPP2, apply the patch to the [specified upstream revision](vpp2_hwm/manifest.json).
