# Stage 1 patch features

Set `runtime.dino_model` to a local Transformers DINOv2 checkpoint and
`runtime.task_reference_image` to the task reference RGB image. The feature
builder encodes the reference with the same frozen backbone as the observations
and averages its spatial patch tokens. The heuristic uses signed cosine
similarity between each patch and that task reference.

Visual patches are pooled per camera onto the executor grid. For tactile RGB,
set `features.tactile_semantic_backend` to `dinov2`; each tactile sensor supplies
a separate 4 × 4 grid. The feature manifest records the checkpoint digest,
preprocessing settings and reference vector used when exporting the serving
configuration. See the [heuristic](HEURISTIC_SPARSE_KV.md).

## Choosing the task reference

Set `runtime.semantic_encoder.backend` and `task_reference_source` in the
same object. Rebuild features in a fresh task work root after switching.

| Backbone | Reference | Backend | Required local assets |
|---|---|---|---|
| DINOv2 | image | dinov2 | Transformers checkpoint in runtime.dino_model, runtime.task_reference_image |
| DINOv3 | image | dinov3 | model directory with dinov3_encoder.json, runtime.task_reference_image |
| DINOv2 | instruction | dinov2_txt | official DINOv2 repo, ViT-L/14 reg4 backbone_weights, head_weights, text_weights, bpe |
| DINOv3 | instruction | dinov3_txt | official DINOv3 repo, ViT-L/16 backbone_weights, combined head_weights, bpe |

For example, set the following object as `runtime.semantic_encoder`:

```json
{
  "backend": "dinov3_txt",
  "task_reference_source": "instruction",
  "repo": "/models/dinov3",
  "backbone_weights": "/models/backbone.pth",
  "head_weights": "/models/vision_head_and_text_encoder.pth",
  "bpe": "/models/bpe_simple_vocab_16e6.txt.gz",
  "dtype": "bfloat16"
}
```

Image modes use the spatial mean of the reference observation. Instruction
modes encode the task prompt with the paired text tower and select its local
half. Both camera and tactile features use the same trained visual head.
Stage 1 computes the signed cosine after spatial pooling. The 0.75 threshold
applies to patch-to-prototype matching. Existing raw backbone indices must be
regenerated for instruction mode.
