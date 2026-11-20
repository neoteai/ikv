# Reproducing an IKV evaluation

Record the IKV commit, executor and scorer checkpoint revisions, task configuration,
normalization statistics and dataset revision. Use the camera order, tactile stream
order, action representation and task instruction associated with the checkpoint.
For executor training, record the effective batch size, seed, optimizer schedule
and sparse history settings. See the [training guide](IKV_POST_TRAINING.md).

## NeoSim-MEM

Install the task definitions and configurations in the NeoSim checkout used for
the evaluation. Start the policy server with its checkpoint and per-task
normalization. Record the NeoSim revision, simulator assets, action execution
cadence, denoising steps and memory settings alongside the results.

Run one task per output directory. For example, with the environment variables
set to the simulator checkout and installed task configuration:

```bash
python -m evaluations.neosim_mem.run \
  --neosim-root "$NEOSIM_ROOT" --task-config "$TASK_CONFIG" \
  --model n0-twam --task neosim_mem_hidden_usb_slot \
  --port 8000 --start-seed 0 --episodes 100 --output results/hidden-usb
```

The runner selects the task instruction and arm count, records hashes of the
task and client, and writes per-seed outcomes to `results.json`. Use the
success count and evaluated episode count for each task when reporting results.
