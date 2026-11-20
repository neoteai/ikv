"""Serve parallel patch logits for the N0-TWAM CPU KV archive."""
import argparse
import base64
import hashlib
import io
import json
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import torch
from PIL import Image

from n0_twam.preprocessing.sys2 import validate_candidates
from .encoders import QwenEncoders
from .runtime import RuntimeScorer


class ArchiveScorer:
    def __init__(self, encoder, scorer, sensors, step_seconds, max_bytes):
        if not sensors or step_seconds <= 0 or max_bytes <= 0:
            raise ValueError("Expected sensor mapping, positive time scale and feature capacity")
        trained_sensors = scorer.info.get("sensor_to_id")
        if trained_sensors is not None and sensors != trained_sensors:
            raise ValueError("Sensor mapping differs from scorer training")
        self.encoder = encoder
        self.scorer = scorer
        self.sensors = sensors
        self.step_seconds = step_seconds
        self.max_bytes = max_bytes
        self.frames = {}
        self.bytes = 0
        self.next_id = 0

    @torch.inference_mode()
    def encode(self, request):
        sensor = self.sensors[request["sensor"]]
        with Image.open(io.BytesIO(base64.b64decode(request["image"], validate=True))) as image:
            features = self.encoder.images([image.convert("RGB").resize((256, 256), Image.Resampling.BICUBIC)]).detach().cpu()
        size = features.numel() * features.element_size()
        if self.bytes + size > self.max_bytes:
            raise ValueError("Episode exceeds scorer feature capacity")
        frame = self.next_id
        self.next_id += 1
        self.frames[frame] = (features, sensor)
        self.bytes += size
        return {"frame": frame}

    @torch.inference_mode()
    def score(self, request):
        candidates = validate_candidates(request["candidates"], require_contact=False)
        observations = {}
        for item in candidates:
            frame = item["frame"]
            meta = (item["time"], int(item["modality"] == "tactile"))
            if observations.setdefault(frame, meta) != meta:
                raise ValueError("Inconsistent metadata for encoded observation")
        frames = sorted(observations, key=lambda f: (observations[f][0], self.frames[f][1], f))
        offsets = {frame: index * 64 for index, frame in enumerate(frames)}
        # Each visual slot covers one scorer cell and each tactile slot covers
        # four. Only cells paired with retained native KV enter self-attention.
        native_cells = []
        for item in candidates:
            tactile = item["modality"] == "tactile"
            width = 4 if tactile else 8
            if item["grid"] != [width, width]:
                raise ValueError("Native patch layout differs from scorer training")
            row, col = divmod(item["patch"], width)
            base = offsets[item["frame"]]
            if tactile:
                start = base + 16 * row + 2 * col
                native_cells.append([start, start + 1, start + 8, start + 9])
            else:
                native_cells.append([base + item["patch"]] * 4)
        cells, mapping = torch.unique(torch.tensor(native_cells), sorted=True, return_inverse=True)
        frame_indices = cells // 64
        patches = cells % 64
        xy = torch.stack((patches // 8, patches % 8), dim=1).float() / 7
        times = torch.tensor([observations[f][0] * self.step_seconds for f in frames], dtype=torch.float32)
        packet = dict(features=torch.cat([self.frames[f][0] for f in frames])[cells],
                      text=self.encoder.task(request["task"]), xy=xy,
                      times=times[frame_indices],
                      modalities=torch.tensor([observations[f][1] for f in frames])[frame_indices],
                      sensors=torch.tensor([self.frames[f][1] for f in frames])[frame_indices],
                      ids=cells.tolist(), encoder_revision=self.encoder.revision,
                      query_time=request["current_time"] * self.step_seconds)
        logits = self.scorer.logits(packet).cpu()
        values = logits[mapping].mean(dim=1).tolist()
        return {item["id"]: value for item, value in zip(candidates, values)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for field in ("checkpoint", "encoder", "encoder-revision"):
        parser.add_argument("--" + field, required=True)
    parser.add_argument("--sensor-map", type=Path, help="Sensor map for checkpoints without embedded IDs")
    parser.add_argument("--step-seconds", type=float, required=True)
    parser.add_argument("--encoder-state")
    parser.add_argument("--max-feature-bytes", type=int, default=8 * 1024**3)
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--port", type=int, default=8097)
    args = parser.parse_args()
    scorer_sha256 = hashlib.sha256(Path(args.checkpoint).read_bytes()).hexdigest()
    scorer = RuntimeScorer(args.checkpoint, args.device)
    if scorer.info["encoder_revision"] != args.encoder_revision:
        parser.error("Encoder and scorer revisions differ")
    encoder = QwenEncoders(args.encoder, args.encoder_revision, args.device).eval()
    if args.encoder_state:
        encoder.restore(torch.load(args.encoder_state, map_location="cpu", weights_only=True))
    sensors = json.loads(args.sensor_map.read_text()) if args.sensor_map else scorer.info.get("sensor_to_id")
    if not sensors:
        parser.error("This checkpoint requires --sensor-map")
    engine = ArchiveScorer(encoder, scorer, sensors, args.step_seconds, args.max_feature_bytes)

    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                length = int(self.headers.get("Content-Length", 0))
                if not 0 < length <= 64 * 1024**2:
                    raise ValueError("Invalid request size")
                request = json.loads(self.rfile.read(length))
                if self.path == "/reset":
                    engine.frames.clear()
                    engine.bytes = 0
                    result = {"scorer_sha256": scorer_sha256}
                else:
                    result = {"/encode": engine.encode, "/score": engine.score}[self.path](request)
                body = json.dumps(result, allow_nan=False).encode()
                status = 200
            except Exception as exc:
                body = json.dumps({"error": str(exc)}).encode()
                status = 400
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

    HTTPServer(("127.0.0.1", args.port), Handler).serve_forever()


if __name__ == "__main__":
    main()
