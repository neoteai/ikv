"""Encode NeoSim-MEM training videos for native-KV alignment and GRPO."""
import argparse
from collections import defaultdict
import hashlib
import json
from pathlib import Path

import numpy as np
import torch

from .annotations import sensor_map, shard
from .encoders import QwenEncoders


def episodes(dataset, root, media_map, task):
    splits = json.loads((dataset / "trajectory-splits.json").read_text())
    source = shard(dataset / "data" / "neosim_mem.parquet")
    fields = ["task", "trajectory_key", "source_fps", "task_text", "views", "source_frame_ids"]
    result = {}
    frames = defaultdict(set)
    for batch in source.iter_batches(columns=fields):
        for row in batch.to_pylist():
            if task and row["task"] != task:
                continue
            key = row["trajectory_key"]
            if key not in splits:
                continue
            views = [dict(view=v["view"], path=str((root / media_map.get(v["path"], v["path"])).resolve()))
                     for v in row["views"]]
            entry = dict(key=key, dataset="neosim_mem", task=row["task"], fps=row["source_fps"],
                         task_text=row["task_text"], views=views, split=splits[key])
            if result.setdefault(key, entry) != entry:
                raise ValueError(f"Inconsistent episode metadata for {key}")
            frames[key].update(row["source_frame_ids"])
    if not result:
        raise ValueError("No matching NeoSim-MEM training or validation trajectories")
    for key, entry in sorted(result.items()):
        yield dict(entry, source_frame_ids=sorted(frames[key]))


def encode(encoder, entry, dest):
    import av
    from PIL import Image

    dest.mkdir(parents=True)
    frames = entry["source_frame_ids"]
    positions = {frame: i for i, frame in enumerate(frames)}
    shape = (len(frames), len(entry["views"]), 64, encoder.vision_dim)
    bank = np.lib.format.open_memmap(dest / "visual.npy", mode="w+", dtype=np.float16, shape=shape)
    for sensor, view in enumerate(entry["views"]):
        images, indices = [], []
        written = 0
        with av.open(view["path"]) as video:
            for index, frame in enumerate(video.decode(video=0)):
                if index not in positions:
                    continue
                images.append(frame.to_image().convert("RGB").resize((256, 256), Image.Resampling.BICUBIC))
                indices.append(positions[index])
                if len(images) == encoder.image_batch or index == frames[-1]:
                    values = encoder.images(images).reshape(len(images), 64, encoder.vision_dim).float().cpu().numpy()
                    if not np.isfinite(values).all() or np.abs(values).max() > np.finfo(np.float16).max:
                        raise ValueError("Encoder features exceed finite float16 range")
                    bank[indices, sensor] = values
                    written += len(images)
                    images.clear()
                    indices.clear()
                if index == frames[-1]:
                    break
        if written != len(frames):
            raise ValueError(f"Missing source frames in {view['path']}")
    bank.flush()
    del bank
    torch.save(encoder.task(entry["task_text"]).detach().cpu(), dest / "text.pt")
    np.save(dest / "frame_ids.npy", np.asarray(frames, dtype=np.int64))
    hashes = {}
    for name in ("visual.npy", "text.pt", "frame_ids.npy"):
        digest = hashlib.sha256()
        with (dest / name).open("rb") as stream:
            for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
                digest.update(block)
        hashes[name] = digest.hexdigest()
    ready = dict(key=entry["key"], contract=entry["contract_sha256"], hashes=hashes, shape=shape)
    (dest / "READY.json").write_text(json.dumps(ready, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("dataset", "media-root", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--media-map", type=Path)
    parser.add_argument("--task")
    parser.add_argument("--model", required=True)
    parser.add_argument("--revision", required=True)
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    mapping = json.loads(args.media_map.read_text()) if args.media_map else {}
    entries = list(episodes(args.dataset, args.media_root, mapping, args.task))
    contract = dict(encoder_revision=args.revision, sensor_to_id=sensor_map())
    encoder = QwenEncoders(args.model, args.revision, args.device).eval()
    out = args.output.resolve()
    out.mkdir(parents=True, exist_ok=False)
    with torch.inference_mode():
        for entry in entries:
            identity = json.dumps([entry, contract], sort_keys=True).encode()
            entry["contract_sha256"] = hashlib.sha256(identity).hexdigest()
            dest = out / "features" / entry["contract_sha256"]
            entry["feature_dir"] = str(dest)
            encode(encoder, entry, dest)
    (out / "ENCODING_CONTRACT.json").write_text(json.dumps(contract, indent=2))
    (out / "EPISODES.json").write_text(json.dumps(entries, indent=2))


if __name__ == "__main__":
    main()
