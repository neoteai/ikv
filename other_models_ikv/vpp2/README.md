# VPP2 with IKV

Install IKV in the upstream policy environment with `pip install "$IKV_ROOT[scorer]"`.
In the [upstream repository](https://github.com/roboterax/video-prediction-policy-2.git), run the following commands.

```sh
git checkout a103a1e1784d3e45014549a82238894d3ed85959
git apply --check "$IKV_ROOT/other_models_ikv/vpp2/upstream.patch"
git apply "$IKV_ROOT/other_models_ikv/vpp2/upstream.patch"
```

Configure `configs/robodojo/ikv_example.yaml` and evaluate with the official RoboDojo harness.
