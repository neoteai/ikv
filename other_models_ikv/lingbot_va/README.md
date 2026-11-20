# LingBot-VA inference

Use LingBot-VA revision `7c6ffa9bfc4b83582cafc860fab4c82cc7deeeeb`.
Set `IKV_ROOT` to the IKV checkout. From the LingBot checkout run:

```sh
git apply "$IKV_ROOT/other_models_ikv/lingbot_va/upstream.patch"
export PYTHONPATH="$IKV_ROOT:$PWD/wan_va:${PYTHONPATH:-}"
```

Start the three-camera RGB scorer in the encoder environment:

```sh
python -m training.memory.online_scorer --binding "$BINDING" --device cuda:0
```

In the policy environment set `IKV_SCORER_ENDPOINT` to the scorer HTTP endpoint
and `IKV_SCORER_SHA256` to the bound checkpoint digest, then launch the upstream
policy server with its task configuration. Camera order must match training.
RobotWin uses the high, left wrist and right wrist views.

The adapter stores native keys after rotary encoding and keeps their paired
values. It maps patch scores to each camera's executor grid, including the
lower-resolution wrist views in the RobotWin layout. Observed actions use the
native window length. Predicted video conditions the action denoiser until
the next real observation updates the cache.
