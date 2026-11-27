import json, hashlib, pathlib, torch, numpy as np
from easydict import EasyDict
import argparse


def file_digest(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


from .query_sampling import prefix_batch, validate_trajectory


def main():
    parser = argparse.ArgumentParser(
        description="Verify SFT banks and build causal NeoSim FM manifests"
    )
    parser.add_argument("--output", required=True)
    parser.add_argument("--sft-root", required=True)
    parser.add_argument("--n0-root", required=True)
    parser.add_argument("--query-sampling", choices=("fixed", "uniform_trajectory"), default="fixed")
    parser.add_argument("--min-history-frames", type=int, default=8)
    args = parser.parse_args()
    if args.min_history_frames < 2:
        parser.error("--min-history-frames must be >= 2")
    from n0_twam.dataset.lerobot_latent_dataset import LatentLeRobotDataset
    output = pathlib.Path(args.output).resolve()
    bank_root = pathlib.Path(args.sft_root)
    task_root = pathlib.Path(args.n0_root)
    output.mkdir(parents=True, exist_ok=False)
    config = EasyDict(json.loads((task_root / "runs/ikv/resolved_config.json").read_text()))
    contract = json.loads((bank_root / "ENCODING_CONTRACT.json").read_text())
    # Read complete expert episodes with task text and measured tactile observations.
    config.update(max_latent_frames=0, cfg_prob=0.0, tactile_cfg_prob=0.0)
    episodes = [
        e
        for e in json.loads((bank_root / "EPISODES.json").read_text())
        if e["dataset"] == "neosim_mem"
    ]
    (output / "batches").mkdir(exist_ok=True)
    records = {"train": [], "validation": []}
    datasets = {}
    for e in episodes:
        task = e["task"]
        ep = int(e["key"].rsplit("_", 1)[-1])
        root = pathlib.Path(e["feature_dir"])
        ready = json.loads((root / "READY.json").read_text())
        if ready["contract"] != e["contract_sha256"] or ready["key"] != e["key"]:
            raise ValueError("bank identity")
        # Pin existing SFT artifacts, without modifying the feature bank.
        for name, expected in ready["hashes"].items():
            if file_digest(root / name) != expected:
                raise ValueError("bank hash mismatch")
        if task not in datasets:
            dataset = task_root / "pool/train" / task
            if not dataset.is_dir() and task_root.name == task:
                dataset = task_root / "dataset"
            if not dataset.is_dir():
                raise FileNotFoundError(dataset)
            datasets[task] = LatentLeRobotDataset(str(dataset.absolute()), config)
        d = datasets[task]
        for view in e["views"]:
            expected = (
                d.root
                / "videos"
                / f'chunk-{ep//int(d.meta.info.get("chunks_size",1000)):03d}'
                / view["view"]
                / f"episode_{ep:06d}.mp4"
            )
            if pathlib.Path(view["path"]).resolve() != expected.resolve():
                original = pathlib.Path(view["path"])
                if original.stat().st_size != expected.stat().st_size or file_digest(
                    original
                ) != file_digest(expected):
                    raise ValueError(f"SFT/native video source mismatch: {expected}")
        hits = [
            i
            for i, m in enumerate(d.new_metas)
            if m["episode_index"] == ep and m["start_frame"] == 0
        ]
        if len(hits) != 1:
            raise ValueError(("complete episode required", task, ep, hits))
        i = hits[0]
        m = d.new_metas[i]
        raw = d._get_range_latent_data(0, m["end_frame"], ep)
        keys = d.used_video_keys
        anchors = raw[keys[0] + ".temporal_provenance"]["latent_anchor_frame_ids"]
        frame_count = len(anchors)
        for key in keys:
            if raw[key + ".temporal_provenance"]["latent_anchor_frame_ids"] != anchors:
                raise ValueError("camera time alignment")
        batch = d[i]
        source = np.load(root / "frame_ids.npy")
        views = [v["view"] for v in e["views"]]
        view_count = len(views)
        candidates = [j for j in range(args.min_history_frames, frame_count) if anchors[j - 1] in source]
        if not candidates and args.query_sampling == "fixed":
            continue
        if args.query_sampling == "uniform_trajectory":
            if frame_count <= args.min_history_frames:
                raise ValueError(f"{e['key']}: trajectory too short for dynamic sampling")
            queries = [frame_count - 1]
            # Validate before building maps, so partial SFT banks fail explicitly.
            validate_trajectory(dict(episode_id=e["key"], trajectory=dict(
                complete=True, anchors=anchors, video_keys=list(keys), tactile_keys=list(d.used_tactile_keys)),
                scorer_bank=dict(directory=str(root), views=views,
                                 modalities=[int("tact" in v.lower()) for v in views])), args.min_history_frames)
        else:
            queries = sorted(set(candidates[round(f * (len(candidates) - 1))]
                                 for f in (0.0, 0.33, 0.67, 1.0)))
        for target in queries:
            q = anchors[target - 1]
            f = target + 1
            packet_index = {
                int(frame): j for j, frame in enumerate(source[source <= q])
            }
            vmap = []
            for j in range(f):
                for y in range(8):
                    for camera in keys:
                        for x in range(8):
                            row = (
                                -1
                                if j == target
                                else (
                                    packet_index[anchors[j]] * view_count + views.index(camera)
                                )
                                * 64
                                + y * 8
                                + x
                            )
                            vmap.append([row] * 4)
            tmap = []
            for sensor in d.used_tactile_keys:
                for j in range(f):
                    for y in range(4):
                        for x in range(4):
                            tmap.append(
                                [-1] * 4
                                if j == target
                                else [
                                    (packet_index[anchors[j]] * view_count + views.index(sensor))
                                    * 64
                                    + (y * 2 + dy) * 8
                                    + x * 2
                                    + dx
                                    for dy, dx in [(0, 0), (0, 1), (1, 0), (1, 1)]
                                ]
                            )
            b = prefix_batch(batch, f)
            path = output / "batches" / f"{task}-{ep:06d}-t{target}.pt"
            torch.save(b, path)
            row = dict(
                id=f'{e["key"]}:t{target}',
                episode_id=e["key"],
                task=task,
                query_frame=int(q),
                target_raw_frame=int(anchors[target]),
                n0_batch=str(path),
                alignment_provenance=dict(
                    kind="stored-causal-chunk-end",
                    anchors=anchors[:f],
                    video_order="frame-row-camera-column",
                    tactile_order="sensor-frame-row-column",
                    tactile_score="mean of aligned 2x2 Qwen score cells",
                ),
                video_candidate_map=vmap,
                tactile_candidate_map=tmap,
                scorer_bank=dict(
                    directory=str(root),
                    encoder_revision=contract["encoder_revision"],
                    contract=e["contract_sha256"],
                    views=views,
                    fps=e["fps"],
                    sensors=[contract["sensor_to_id"][v] for v in views],
                    modalities=[int("tact" in v.lower()) for v in views],
                    hashes=ready["hashes"],
                ),
            )
            if args.query_sampling == "uniform_trajectory":
                row["id"] = e["key"]
                row["trajectory"] = dict(complete=True, anchors=anchors,
                    video_keys=list(keys), tactile_keys=list(d.used_tactile_keys))
                # Maps are rebuilt for the newly sampled query at each visit.
                for name in ("video_candidate_map", "tactile_candidate_map", "query_frame",
                             "target_raw_frame", "alignment_provenance"):
                    row.pop(name)
            records[e["split"]].append(row)
        print(
            json.dumps(
                dict(
                    event="episode",
                    task=task,
                    episode=ep,
                    split=e["split"],
                    queries=len(queries),
                    frames=frame_count,
                )
            ),
            flush=True,
        )
        for split, rows in records.items():
            temp = output / (split + ".aligned.jsonl.tmp")
            temp.write_text("".join(json.dumps(r) + "\n" for r in rows))
            temp.replace(output / (split + ".aligned.jsonl"))
    a = {r["episode_id"] for r in records["train"]}
    b = {r["episode_id"] for r in records["validation"]}
    assert not a & b
    assert records["train"] and records["validation"], "Both splits required"
    (output / "DATA_READY.json").write_text(
        json.dumps({k: len(v) for k, v in records.items()}, indent=2)
    )


if __name__ == "__main__":
    main()
