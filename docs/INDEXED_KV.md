# Indexed KV inference

N0-TWAM stores observed visual and tactile keys and values in its native cache.
The scorer ranks historical patches using the task and current observation.
Selection maps the retained patch IDs back to the executor cache. Action history
uses a sliding window.

For heuristic inference, use the task-specific serving overrides exported by
executor training. They carry the DINOv2 reference vector, preprocessing
settings and retention configuration. Point the model path at the same local
checkpoint on the serving machine. For a multi-task run, use the overrides
under the selected task directory.

See [checkpoint deployment](DEPLOY.md), [heuristic feature preparation](semantic_patch_backends.md)
and the [parallel scorer](../training/parallel_scorer/README.md).
