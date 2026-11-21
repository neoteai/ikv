# Training with RoboDojo RGB demonstrations

## Data preparation

Use `format: robodojo_hdf5`, `rgb_only: true`, an empty `robot.tactile` mapping and `action_labels: next_observation` in the task JSON. Set the two reader paths under `runtime`:

| Field | Required directory |
| --- | --- |
| `robodojo_reader_root` | The OpenWAM checkout containing the calibrated RoboDojo EEF20 reader |
| `xpolicylab_root` | The XPolicyLab package containing `utils/process_data.py` |

The adapter uses XPolicyLab’s marker-aware JPEG decoder to recover RGB camera observations. The calibrated reader converts dual-arm X5 poses to the arm-base coordinate systems and packs positions, 6D rotations and gripper openings into 20 channels. The action target is the next observed end-effector state. The converter aligns the 25 Hz recordings to the 30 Hz training clock.

Keep each task’s instruction, normalization and camera order with its prepared dataset. Fit position bounds on training episodes, use physical rotation bounds of [-1, 1] and gripper bounds of [0, 1]. For a held-out split, use a dataset view with an `episode_selection.json` file containing the selected `episode_indices`. The scorer and executor use the same trajectory assignments.

## Frozen-scorer training

For the three-camera memory tasks, prepare RGB latents with `preprocessing.rgb_resize_mode=torch_bilinear`. The plan builder reads the actual VAE anchor frame IDs and verifies the prompt and camera alignment. It uses task text and RGB observations available before the next native two-frame prediction chunk.

The scorer ranks the observed prefix at each decision. The latest observed frame is retained; earlier patches remain eligible for retrieval on subsequent decisions. The adapter maps frame/camera/row/column scorer outputs to native frame/row/camera/column KV addresses. This RGB recipe uses 3,584 visual slots and 512 FIFO action slots.

Use `python -m training.memory.prepare_features --help` to prepare reusable encoder features and `python -m training.memory.prepare_plans --help` to bind the scorer checkpoint, encoder revision, dataset split and native KV selections. The training entry point is `python -m other_models_ikv.lingbot_va.train_cli`, launched under `torchrun`. See the [LingBot-VA training instructions](../other_models_ikv/lingbot_va/README.md#training) for the campaign inputs and launch command.

Use the official RoboDojo harness for task evaluation.
