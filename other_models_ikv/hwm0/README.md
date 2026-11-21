# HWM-0 with IKV

Install IKV in the upstream policy environment with `pip install "$IKV_ROOT[scorer]"`.
In the [upstream repository](https://github.com/XPolicyLab/XPolicyLab.git), run the following commands.

```sh
git checkout 1ddc01bd90396ef37f8345697caf5b7c0fd882d9
git apply --check "$IKV_ROOT/other_models_ikv/hwm0/upstream.patch"
git apply "$IKV_ROOT/other_models_ikv/hwm0/upstream.patch"
```

Configure `policy/HWM_0_preview/deploy.yml` and evaluate with the official RoboDojo harness.
