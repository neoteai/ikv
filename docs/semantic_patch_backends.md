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
