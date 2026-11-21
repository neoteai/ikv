# Reproducing an IKV evaluation

Record the IKV commit, executor and scorer checkpoint revisions, task configuration,
normalization statistics and dataset revision. Use the camera order, tactile stream
order, action representation and task instruction associated with the checkpoint.
For executor training, record the effective batch size, seed, optimizer schedule
and sparse history settings. See the [training guide](IKV_POST_TRAINING.md).

## NeoSim-MEM

Use a dedicated checkout of [NeoSim](https://github.com/neoteai/NeoSim) at the
revision below. The patch adds ARX-5 arm and collision-planner support and
aligns deformable actor updates with the simulator's vertex buffer shape.
Set `NEOSIM_ROOT` to a new checkout path. Set `NEOSIM_SOURCE` to an existing NeoSim Git checkout containing the pinned commit, or to an upstream Git URL you can access. Run from the IKV checkout:

```bash
IKV_ROOT="$PWD"
git clone --no-checkout "$NEOSIM_SOURCE" "$NEOSIM_ROOT"
git -C "$NEOSIM_ROOT" checkout e27c7c87e709ccd65dd6dc294e792c7b290dc5e4
git -C "$NEOSIM_ROOT" apply "$IKV_ROOT/evaluations/neosim_mem/neosim.patch"
cp -R "$IKV_ROOT/evaluations/neosim_mem/simulator/envs/." "$NEOSIM_ROOT/envs/"
cp "$IKV_ROOT"/evaluations/neosim_mem/simulator/task_config/*.yml "$NEOSIM_ROOT/task_config/"
```

For the Cup task, install the bundled ARX-5 GSmini robot and planner assets:

```bash
tar -xzf "$IKV_ROOT/evaluations/neosim_mem/arx5-gsmini.tar.gz" -C "$NEOSIM_ROOT"
```

Install NeoSim and its simulation assets following its
setup instructions. Start the policy server with the task checkpoint and
normalization statistics. Run the evaluator from the NeoSim Python environment
with IKV installed:

```bash
UNIVTAC_HEADLESS=1 ikv-neosim \
  --neosim-root "$NEOSIM_ROOT" --task-config neosim_mem_collect \
  --model n0-twam --task neosim_mem_hidden_usb_slot \
  --port 8000 --start-seed 0 --episodes 100 --output results/hidden-usb
```

Use `neosim_mem_arx5_collect` for Cup. Record the simulator asset revisions,
action execution cadence, denoising steps and memory settings alongside the
results.

The runner selects the task instruction and arm count, records hashes of the
task, configuration and client, and writes per-seed outcomes to `results.json`.
Each run covers consecutive seeds starting at `--start-seed`. A simulator or
policy reset error leaves the run incomplete. The manifest records each client
command and the creation seed for each Chip process. Use the
success count and evaluated episode count for each task when reporting results.
