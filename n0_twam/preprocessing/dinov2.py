"""Local DINOv2 patch encoder and task-reference observation encoding."""
import hashlib
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from .dinov3 import FrozenDinoV3PatchEncoder
from .rgb import rgb_tensor


class FrozenDinoV2PatchEncoder(FrozenDinoV3PatchEncoder):
    @classmethod
    def from_pretrained(cls, path, *, device, torch_dtype, image_size=(224, 224)):
        from transformers import Dinov2Model
        import json
        root = Path(path)
        if json.loads((root / "config.json").read_text()).get("model_type") != "dinov2":
            raise ValueError("Expected a DINOv2 checkpoint")
        model = Dinov2Model.from_pretrained(root, local_files_only=True,
                                            torch_dtype=torch_dtype).to(device)
        encoder = cls(model, image_size=image_size)
        digest = hashlib.sha256()
        files = sorted(root.glob("*.safetensors")) or sorted(root.glob("pytorch_model*.bin"))
        if not files:
            raise FileNotFoundError("No DINOv2 weights found")
        for artifact in [root / "config.json", *files]:
            digest.update(artifact.name.encode())
            with artifact.open("rb") as stream:
                for block in iter(lambda: stream.read(1 << 20), b""):
                    digest.update(block)
        encoder.backbone_sha256 = digest.hexdigest()
        return encoder

    def provenance(self):
        return dict(super().provenance(), backend="dinov2")

    @torch.inference_mode()
    def reference(self, image_path):
        with Image.open(image_path) as image:
            rgb = rgb_tensor(np.array(image.convert("RGB")))
        vector = self(rgb).tokens.float().mean(dim=(0, 1, 2)).cpu()
        if not torch.isfinite(vector).all() or not vector.norm():
            raise ValueError("Invalid task-reference observation embedding")
        return vector
