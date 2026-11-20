"""Prepare trajectory-disjoint raw-media manifests from the IKV annotation release."""
import argparse
from functools import lru_cache
import hashlib
import json
from pathlib import Path

import numpy as np


@lru_cache(maxsize=1)
def sensor_map():
    return json.loads(Path(__file__).with_name("sensors.json").read_text())


@lru_cache(maxsize=8)
def shard(path):
    import pyarrow.parquet as pq

    return pq.ParquetFile(path)


def read_query(record):
    table = shard(record["shard"]).read_row_group(record["group"])
    row = table.slice(record["row"], 1).to_pylist()[0]
    if row["trajectory_key"] != record["episode_id"]:
        raise ValueError("Annotation manifest no longer matches its Parquet shard")
    return row


def read_images(path, frame_ids):
    import av

    frames = []
    with av.open(str(path)) as video:
        for index, frame in enumerate(video.decode(video=0)):
            if index == frame_ids[len(frames)]:
                frames.append(frame.to_image().convert("RGB").resize((256, 256)))
                if len(frames) == len(frame_ids):
                    break
    if len(frames) != len(frame_ids):
        raise ValueError(f"Missing annotated frames in {path}")
    return frames


def packet(encoder, record):
    import torch
    from .data import validate_packet

    row = read_query(record)
    frames = row["source_frame_ids"]
    views = row["views"]
    if not frames or frames != sorted(set(frames)) or frames[-1] != row["current_source_frame"]:
        raise ValueError("Invalid source frame history")
    cameras = [read_images(path, frames) for path in record["media"]]
    if len(cameras) != len(views):
        raise ValueError("View count differs from the release")
    features = encoder.images([image for moment in zip(*cameras) for image in moment])
    device = features.device
    view_index = torch.arange(len(views), device=device).repeat_interleave(64).repeat(len(frames))
    sensors = torch.tensor([sensor_map()[v["view"]] for v in views], device=device)
    tactile = torch.tensor(["tact" in v["view"].lower() for v in views], device=device)
    xy = torch.cartesian_prod(torch.arange(8), torch.arange(8)).float().to(device) / 7
    raw = row["scores_uint8"]
    if (row["scores_shape"] != [len(frames), len(views), 8, 8]
            or hashlib.sha256(raw).hexdigest() != row["scores_uint8_sha256"]):
        raise ValueError("Invalid annotation tensor")
    result = dict(features=features, text=encoder.task(row["task_text"]),
                  times=torch.tensor(frames, device=device).float().repeat_interleave(len(views)*64) / row["source_fps"],
                  xy=xy.repeat(len(frames)*len(views), 1), modalities=tactile[view_index].long(),
                  sensors=sensors[view_index], query_time=frames[-1]/row["source_fps"],
                  ids=[f'{record["episode_id"]}:{f}:{c}:{p}' for f in frames for c in range(len(views)) for p in range(64)],
                  targets=torch.from_numpy(np.frombuffer(raw, dtype=np.uint8).copy()).to(device).float(),
                  encoder_revision=encoder.revision)
    result["supervised"] = result["times"] < result["query_time"]
    validate_packet(result)
    return result


def match_media(root, index):
    """Locate release media by content, hashing only candidate file sizes."""
    by_size = {}
    for key, entry in index.items():
        by_size.setdefault(entry["bytes"], {}).setdefault(entry["sha256"], []).append(key)
    found = {}
    for path in root.rglob("*"):
        if path.suffix.lower() != ".mp4" or not path.is_file():
            continue
        candidates = by_size.get(path.stat().st_size)
        if not candidates:
            continue
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        for key in candidates.pop(digest.hexdigest(), []):
            found[key] = str(path.resolve())
        if len(found) == len(index):
            break
    missing = index.keys() - found.keys()
    if missing:
        raise FileNotFoundError(f"{len(missing)} release videos missing under {root}, including {min(missing)}")
    return found


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True, type=Path)
    parser.add_argument("--media-root", type=Path)
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--match-media", action="store_true", help="Match MP4 files under --media-root by SHA-256")
    group.add_argument("--media-map", type=Path, help="JSON mapping of release media IDs to local video paths")
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    trajectory_splits = json.loads((args.dataset / "trajectory-splits.json").read_text())
    paths = sorted((args.dataset / "data").glob("*.parquet"))
    if not paths:
        parser.error("no annotation shards in dataset/data")
    mapping = json.loads(args.media_map.read_text()) if args.media_map else {}
    root = args.media_root or args.dataset
    if args.match_media:
        mapping = match_media(root, json.loads((args.dataset / "media-index.json").read_text()))
    splits = {"train": [], "validation": []}
    for path in paths:
        source = shard(path)
        for group in range(source.num_row_groups):
            rows = source.read_row_group(group, columns=["views", "trajectory_key", "source_frame_ids"]).to_pylist()
            for index, row in enumerate(rows):
                episode = row["trajectory_key"]
                if len(row["source_frame_ids"]) == 1:
                    continue
                media = [str((root / mapping.get(v["path"], v["path"])).resolve()) for v in row["views"]]
                name = trajectory_splits[episode]
                splits[name].append(dict(shard=str(path.resolve()), group=group, row=index,
                                         id=f"{episode}:q{row['source_frame_ids'][-1]}",
                                         episode_id=episode, media=media))
    for path in {p for rows in splits.values() for row in rows for p in row["media"]}:
        if not Path(path).is_file():
            raise FileNotFoundError(path)
    if not all(splits.values()):
        parser.error("empty trajectory split")
    args.output.mkdir(parents=True, exist_ok=False)
    for name, rows in splits.items():
        with (args.output / f"{name}.jsonl").open("w") as stream:
            for row in rows:
                print(json.dumps(row), file=stream)


if __name__ == "__main__":
    main()
