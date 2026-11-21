# NeoReal-mem physical evaluation

Run 30 independent closed-loop trials per task and policy. Use the checkpoint's
training instruction, camera order, tactile streams, action representation and
normalization. Start the policy and the robot's hardware-specific controller.
The [closed-loop client](../../examples/clients/closed_loop_client.py) illustrates
the observation, action and cache-update callbacks. The evaluator prompts the
operator for the physical outcome after each episode.

| Task | Initial state to identify before rollout | Success criterion |
| --- | --- | --- |
| Weight | Record the assignment of three loads to boxes and the initial order. | All boxes end in ascending weight order. |
| Slot | Record starting slots and prescribed translation direction. | Every board moves exactly two slots in that direction with relative spacing preserved. |
| Tube | Record tube locations, cap states and designated groups. | All capped and uncapped tubes reach their respective groups. |
| Case | Record each case's contents and identity before moving it. | The corresponding case receives its complementary item(s). |
| Oden | Record the requested sequence and container placement. | All skewers are served in order without omissions, repeats or substitutions. |

Reset the scene and policy memory between trials. Keep the initial-state identifier
and ground truth with the operator. Use the same set of conditions when comparing
policies. Prior to each rollout, choose its trial number (1–30).

```bash
ikv-neoreal --database runs/neoreal/policy.sqlite --policy "$POLICY_REVISION" trial weight 1 --initial-state "$CONDITION_ID"
ikv-neoreal --database runs/neoreal/policy.sqlite --policy "$POLICY_REVISION" summary
```

The local database retains each observed success or failure. A task receives its
success rate after 30 outcomes. The final score averages the five task percentages.
