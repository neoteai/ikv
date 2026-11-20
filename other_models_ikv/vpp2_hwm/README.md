# IKV for VPP2 and HWM-0

Install IKV in the upstream policy environment with `pip install "$IKV_ROOT[scorer]"`, where `IKV_ROOT` is the absolute path to this checkout.

| Executor | Upstream repository | Revision | Configuration after applying the patch |
| --- | --- | --- | --- |
| VPP2 | [video-prediction-policy-2](https://github.com/roboterax/video-prediction-policy-2) | `a103a1e1784d3e45014549a82238894d3ed85959` | `configs/robodojo/ikv_example.yaml` and `docs/ikv.md` |
| HWM-0 | [XPolicyLab](https://github.com/XPolicyLab/XPolicyLab) | `1ddc01bd90396ef37f8345697caf5b7c0fd882d9` | `policy/HWM_0_preview/deploy.yml` and the adjacent `IKV.md` |

In the upstream checkout, select the revision above and apply the corresponding patch:

```sh
git checkout "$REVISION"
git apply --check "$IKV_ROOT/other_models_ikv/vpp2_hwm/$PATCH"
git apply "$IKV_ROOT/other_models_ikv/vpp2_hwm/$PATCH"
```

Set `PATCH` to `vpp2.patch` or `hwm0.patch`. Repository URLs, revisions and patch SHA-256 digests are recorded in [manifest.json](manifest.json). Run task evaluations with the official RoboDojo harness.
