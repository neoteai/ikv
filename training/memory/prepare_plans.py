"""Bind a frozen scorer and prepare causal train/validation KV plans.

Usage: python -m training.memory.prepare_plans --campaign CONFIG --checkpoint
SCORER.pt --encoder QWEN_DIRECTORY --output PLAN_DIRECTORY. Test episodes are
never consumed here. A COMPLETE marker appears only after every required plan.
"""
import argparse
import json
from pathlib import Path
import time
import torch
from .selection import ARCHIVE_VERSION as VERSION, archive_replay
from .sidecar import sha256, verify_encoder
from .feature_cache import episode_features, extract, CANONICAL_IMAGE_BATCH,encoder_environment
from training.parallel_scorer.encoders import QwenEncoders
from training.parallel_scorer.runtime import RuntimeScorer


def write_json(path, data):
    path=Path(path);tmp=path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data,indent=2));tmp.replace(path)



def episode_plan(features, text, times, sensor_ids, scorer, revision, budgets):
    frames = len(features)
    xy=torch.stack(torch.meshgrid(torch.arange(8),torch.arange(8),indexing="ij"),-1).reshape(-1,2)/7.
    def score_prefix(n, ids):
        frame, slot = ids // 192, ids % 192
        row, camera, column = slot // 24, slot % 24 // 8, slot % 8
        cells = frame*192 + camera*64 + row*8 + column
        order = cells.argsort()
        packet = dict(features=features.reshape(frames*192,-1)[cells[order]], text=text,
            times=times[frame[order]], xy=xy[(row*8+column)[order]],
            modalities=torch.zeros_like(ids), sensors=torch.tensor(sensor_ids)[camera[order]],
            query_time=float(times[n-1]), ids=cells[order].tolist(), encoder_revision=revision)
        return scorer.logits(packet).cpu()[order.argsort()]
    return archive_replay(frames, score_prefix, budgets)


def main():
    p=argparse.ArgumentParser();p.add_argument("--campaign",required=True)
    p.add_argument("--checkpoint",required=True);p.add_argument("--encoder",required=True)
    p.add_argument("--encoder-manifest",required=True)
    p.add_argument("--output",required=True);p.add_argument("--device",default="cuda:0")
    p.add_argument("--feature-root",default=None)
    a=p.parse_args();campaign=json.loads(Path(a.campaign).read_text())
    out=Path(a.output);out.mkdir(parents=True,exist_ok=True)
    scorer=RuntimeScorer(a.checkpoint,a.device)
    revision=scorer.info["encoder_revision"]
    if not a.device.startswith("cuda"):raise ValueError("Audited native plans require CUDA BF16 scoring")
    suffix = revision.split(":")[1:]
    if suffix not in ([], ["linear-patch-v1"]):
        raise ValueError("Plans require the frozen Qwen encoder revision")
    feature_revision = revision.split(":", 1)[0] + ":linear-patch-v1"
    cameras = campaign["cameras"]
    if len(cameras) != 3 or len(set(cameras)) != 3:
        raise ValueError("Expected three distinct policy cameras in native order")
    sensor_map = scorer.info.get("sensor_to_id")
    sensor_ids = [sensor_map[name] for name in cameras] if sensor_map else [0, 1, 2]
    encoder_hashes=verify_encoder(a.encoder,revision,a.encoder_manifest)
    input_hashes={"splits":sha256(campaign["splits"])}
    for task in json.loads(Path(campaign["splits"]).read_text())["per_task"]:
        input_hashes[task]=sha256(Path(campaign["task_config_root"])/f"{task}.json")
    binding=dict(version=VERSION,chunk_size=2,encoder_sha256=encoder_hashes,inputs_sha256=input_hashes,checkpoint=str(Path(a.checkpoint).absolute()),
        scorer_sha256=sha256(a.checkpoint),encoder=str(Path(a.encoder).absolute()),
        encoder_revision=revision,sensor_ids=sensor_ids,encoder_image_batch=CANONICAL_IMAGE_BATCH,encoder_environment=encoder_environment(),budgets=[3584,512],plan_root=str(out.absolute()),
        campaign_sha256=sha256(a.campaign),prefix_sampling="native-VAE-anchor-RGB",
        rgb_contract="canonical-RGB-torch-bilinear-u8-round-v1")
    bp=out/"binding.json"
    if bp.exists() and json.loads(bp.read_text())!=binding:
        raise ValueError("Plan output belongs to a different scorer/campaign; choose a new directory")
    write_json(bp,binding)
    encoder=None
    def get_encoder():
        nonlocal encoder
        if encoder is None:encoder=QwenEncoders(a.encoder,revision,a.device,image_batch=CANONICAL_IMAGE_BATCH).eval()
        return encoder
    split=json.loads(Path(campaign["splits"]).read_text())["per_task"]
    done=[]
    for task,selection in split.items():
        root=Path(campaign["prepared_root"])/task/"dataset"
        conversion=root/"conversion.json"
        if not conversion.exists():raise ValueError(f"Conversion incomplete: {task}")
        episodes=[json.loads(x) for x in (root/"meta/episodes.jsonl").read_text().splitlines()]
        prompt=json.loads((Path(campaign["task_config_root"])/f"{task}.json").read_text())["prompt"]
        ids=sorted(selection["train"]+selection["validation"])
        for episode in ids:
            row=next(v for v in episodes if v["episode_index"]==episode)
            length=int(row["length"]);name=f"episode_{episode:06d}_0_{length}.pt"
            target=out/task/name;target.parent.mkdir(exist_ok=True)
            if target.exists():
                old=torch.load(target,map_location="cpu",weights_only=True)
                if old["binding_sha256"]!=sha256(bp):raise ValueError("Stale completed plan")
                done.append(str(target));continue
            features,text,times,anchors,sources,feature_key=episode_features(
                root,episode,length,cameras,prompt,feature_revision,encoder_hashes,get_encoder,a.feature_root)
            selected = episode_plan(features, text, times, sensor_ids, scorer, revision, binding["budgets"])
            data=dict(version=VERSION,chunk_size=2,selected=selected,frame_ids=anchors,cameras=cameras,
                budgets=binding["budgets"],scorer_sha256=binding["scorer_sha256"],
                binding_sha256=sha256(bp),latent_sha256=sources,feature_cache_key=feature_key)
            tmp=target.with_suffix(".tmp");torch.save(data,tmp);tmp.replace(target)
            done.append(str(target))
            print(json.dumps(dict(task=task,episode=episode,frames=frames,completed=len(done))),flush=True)
    write_json(out/"COMPLETE.json",dict(binding_sha256=sha256(bp),plans=done,completed=time.time()))

if __name__=="__main__":main()
