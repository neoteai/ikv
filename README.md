# IKV: Indexed Key–Value Memory for Visuotactile Manipulation

IKV selects historical visual and tactile observations for N0-TWAM. The executor attends to the selected observations through its native keys and values. A parallel patch scorer ranks the history conditioned on the task and current observation.

## Installation

From the repository root, install the executor in a Python 3.10–3.12 environment.

```bash
pip install .
```

For scorer training on annotated videos, install `pip install ".[scorer]"`.
Use `ikv-task --help` for executor data preparation and training.

See the [installation guide](docs/INSTALL.md) for GPU dependencies and the [deployment guide](docs/DEPLOY.md) for preparing an N0-TWAM checkpoint.

## Training

| Stage | Trainable component | Entry point |
| --- | --- | --- |
| 1 | N0-TWAM with heuristic sparse history | [Task preparation and executor training](docs/IKV_POST_TRAINING.md) |
| 2 | Parallel scorer, first with supervised patch labels and then with executor feedback | [Supervised training](training/parallel_scorer/README.md#supervised-training) · [Executor-guided GRPO](training/parallel_scorer/README.md#executor-guided-grpo) |
| 3 | N0-TWAM conditioned on selections from the frozen scorer | [Executor adaptation](docs/IKV_POST_TRAINING.md#stage-3-executor-adaptation) |

## Data

Collect expert demonstrations in NeoSim using the five task policies and collection profiles. Follow the [simulator setup](docs/REPRODUCIBILITY.md#neosim-mem), then run the collector in the NeoSim environment:

```bash
python -m evaluations.neosim_mem.collect --neosim-root "$NEOSIM_ROOT" \
  --task neosim_mem_hidden_usb_slot --episodes 10 --start-seed 0 --max-seed 39
```

The simulator saves successful demonstrations under `$NEOSIM_ROOT/data/neosim_mem/<task>/<profile>/`. Choose a fresh seed range for additional collection. Check the number of successful episodes after the run because collection also stops at the seed limit.

The scorer annotations contain 7,373 queries over 526 trajectories. The [scorer data instructions](training/parallel_scorer/README.md#supervised-training) describe how to match the source videos and generate the paper’s training and validation manifests.

For executor training, choose the matching [task configuration](examples/tasks/). Set `TASK_SOURCE` to the task recording directory and `TASK_WORK_ROOT` to the preparation output directory. Set `BASE_CHECKPOINT`, `DINO_MODEL` and `TASK_REFERENCE_IMAGE` to the executor checkpoint, visual encoder and task reference image paths.

## Model implementations

The [N0-TWAM package](n0_twam/) contains the executor. The [parallel scorer](training/parallel_scorer/) contains its encoders, ranking model and training objectives. [Other model IKV implementations](other_models_ikv/README.md) cover DM0.5, LingBot-VA, HWM-0 and VPP2.

## Evaluation

The [NeoSim-MEM runner](evaluations/neosim_mem/run.py) evaluates a running policy with the matching NeoSim client. From the repository root, run:

```bash
python -m evaluations.neosim_mem.run --help
```

Follow the [NeoSim-MEM setup and evaluation command](docs/REPRODUCIBILITY.md#neosim-mem) to install the task definitions and connect the policy endpoint. The task determines the arm count and instruction. The runner defaults to 100 episodes per task and records the client revision by content hash, rollout log and per-seed outcomes. Use the official RoboDojo evaluation harness for RoboDojo tasks.

## Attribution

The executor builds on [N0-TWAM](https://research.neoteai.com/n0-twam/). Base model weights are available from [NeoteAI on Hugging Face](https://huggingface.co/NeoteAI/n0-twam-base).

## Acknowledgments

This work builds upon several excellent open-source projects:

- [LingBot-VA](https://github.com/robbyant/lingbot-va) — the causal world-modeling framework this work builds on
- [Wan2.2](https://github.com/Wan-Video/Wan2.2) — video diffusion transformer backbone (TI2V-5B) and the 48-channel VAE
- [FastWAM](https://github.com/yuantianyuan01/FastWAM) — the Mixture-of-Transformers (shared-attention video + action experts) design our MoT references
- [LeRobot](https://github.com/huggingface/lerobot) — dataset format and tooling

## License

Released under the CC-BY-NC-SA-4.0 license. See [LICENSE](LICENSE).
Redistributed third-party components keep their own licenses (the Wan2.2
VAE / text encoder / tokenizer and the openpi-derived websocket client are
Apache-2.0 — their notices are retained).
