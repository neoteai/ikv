import base64
import io

import torch
from PIL import Image

from n0_twam.preprocessing.sys2 import Sys2Client
from training.parallel_scorer.model import ParallelScorer, ScorerConfig, save_scorer
from training.parallel_scorer.runtime import RuntimeScorer
from training.parallel_scorer.serve import ArchiveScorer


class Encoder:
    revision = "test"

    def images(self, images):
        return torch.arange(64 * 8, dtype=torch.float32).reshape(64, 8) / 512

    def task(self, prompt):
        return torch.ones(2, 8)


def test_archive_native_logits_match_training_grid(tmp_path):
    cfg = ScorerConfig.preset("p067m", vision_dim=8, text_dim=8)
    path = tmp_path / "scorer.pt"
    save_scorer(ParallelScorer(cfg), path, encoder_revision="test")
    scorer = RuntimeScorer(path, "cpu")
    engine = ArchiveScorer(Encoder(), scorer, {"camera": 1, "finger": 2}, .1, 8192)
    buffer = io.BytesIO()
    Image.new("RGB", (256, 256)).save(buffer, format="PNG")
    image = base64.b64encode(buffer.getvalue()).decode()
    frames = [engine.encode(dict(image=image, sensor=name))["frame"] for name in ("camera", "finger")]
    rows = [dict(id="v", modality="visual", time=0, frame=frames[0], patch=12, grid=[8, 8]),
            dict(id="t", modality="tactile", time=2, frame=frames[1], patch=5, grid=[4, 4])]
    client = Sys2Client("http://localhost", "pick", parallel=True)
    client.call = lambda route, payload: engine.score(payload)
    result = client.score(rows, 2)
    xy = torch.stack(torch.meshgrid(torch.arange(8), torch.arange(8), indexing="ij"), -1)
    packet = dict(features=Encoder().images([]).repeat(2, 1), text=Encoder().task("pick"),
                  xy=xy.reshape(64, 2).repeat(2, 1) / 7,
                  times=torch.tensor([0., .2]).repeat_interleave(64),
                  sensors=torch.tensor([1, 2]).repeat_interleave(64),
                  modalities=torch.tensor([0, 1]).repeat_interleave(64),
                  ids=list(range(128)), query_time=.2, encoder_revision="test")
    cells = [12, 82, 83, 90, 91]
    for field in ("features", "xy", "times", "modalities", "sensors"):
        packet[field] = packet[field][cells]
    packet["ids"] = cells
    expected = scorer.logits(packet)
    torch.testing.assert_close(torch.tensor(result["v"]), expected[0])
    torch.testing.assert_close(torch.tensor(result["t"]), expected[1:].mean())
