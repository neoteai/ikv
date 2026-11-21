"""Frozen Qwen scorer service; independent environment from policy inference."""
import argparse
import base64
from http.server import BaseHTTPRequestHandler, HTTPServer
import io
import math
import json
from pathlib import Path
import numpy as np
from PIL import Image
import torch
from .selection import VERSION, scorer_to_native
from .sidecar import verify_binding, sha256
from .feature_cache import CANONICAL_IMAGE_BATCH,encoder_environment


class ObservedPrefix:
    def __init__(self,encoder,scorer,prompt, sensor_ids=(0, 1, 2), step_seconds=12/30):
        if len(sensor_ids) != 3 or len(set(sensor_ids)) != 3 or not math.isfinite(step_seconds) or step_seconds <= 0:
            raise ValueError("Expected three distinct sensors and a positive frame interval")
        self.sensor_ids = torch.tensor(sensor_ids, dtype=torch.long)
        self.step_seconds = step_seconds
        if getattr(encoder,"image_batch",CANONICAL_IMAGE_BATCH)!=CANONICAL_IMAGE_BATCH:raise ValueError("Streaming encoder batch differs from native plans")
        self.encoder,self.scorer=encoder,scorer
        self.text=encoder.task(prompt).detach().cpu()
        self.frames=[];self.digests=[];self.last_scores=None

    def append(self,start,images):
        if images.dtype!=np.uint8 or images.ndim!=5 or images.shape[1:]!=(3,256,256,3):
            raise ValueError("Expected native RGB [F,3,256,256,3] uint8")
        if len(images) not in (1,2) or start<0 or start>len(self.frames):
            raise ValueError("Missing/reordered observation prefix")
        for offset,triplet in enumerate(images):
            frame=start+offset
            import hashlib
            digest=hashlib.sha256(triplet.tobytes()).hexdigest()
            if frame<len(self.frames):
                if self.digests[frame]!=digest:raise ValueError("Observation changed during retry")
                continue
            with torch.inference_mode():
                values=self.encoder.images([Image.fromarray(x) for x in triplet]).detach().cpu()
            self.frames.append(values.reshape(3,8,8,-1))
            self.digests.append(digest)

    def score_cells(self, prefix, cells, query_frame=None):
        """Score frame/camera/row/column addresses from available observations."""
        ids = torch.as_tensor(cells)
        if (not 1 <= prefix <= len(self.frames) or ids.dtype != torch.long
                or ids.ndim != 1 or not len(ids) or ids.min() < 0
                or ids.max() >= prefix * 192 or len(ids.unique()) != len(ids)):
            raise ValueError("Expected distinct observed scorer cells")
        if query_frame is None:
            query_frame = prefix - 1
        if type(query_frame) is not int or query_frame not in (prefix - 1, prefix):
            raise ValueError("Query must address the last observed or incoming frame")
        frames, offsets = ids // 192, ids % 192
        features = torch.empty((len(ids), self.frames[0].shape[-1]), dtype=self.frames[0].dtype)
        for frame in frames.unique().tolist():
            selected = frames == frame
            features[selected] = self.frames[frame].flatten(0, 2)[offsets[selected]]
        return self.scorer.logits(dict(
            features=features, text=self.text, times=frames.float()*self.step_seconds,
            xy=torch.stack((offsets % 64 // 8, offsets % 8), dim=1).float()/7,
            modalities=torch.zeros_like(ids), sensors=self.sensor_ids[offsets // 64],
            query_time=float(torch.tensor(query_frame, dtype=torch.float32)*self.step_seconds), ids=ids.tolist(),
            encoder_revision=self.scorer.info["encoder_revision"])).cpu()

    def score_history(self,history_prefix,observed_prefix):
        """Condition on real observations; return only strictly historical candidates.

        Prefixes are exclusive frame counts, not original RGB frame numbers.
        Never append imagined/teacher-forced future targets as observations.
        """
        if not 0 <= history_prefix < observed_prefix <= len(self.frames):
            raise ValueError("History must precede available observed context")
        return self.score(observed_prefix)[:history_prefix*192]

    def score(self,n):
        if n<1 or n>len(self.frames):
            raise ValueError("Scorer cannot read unavailable observations")
        if self.last_scores is not None and self.last_scores[0]==n:
            return self.last_scores[1]
        features=torch.stack(self.frames[:n])
        times=torch.arange(n,dtype=torch.float32)*self.step_seconds
        xy=torch.stack(torch.meshgrid(torch.arange(8),torch.arange(8),indexing="ij"),-1).reshape(-1,2)/7.
        packet=dict(features=features.reshape(n*192,-1),text=self.text,times=times.repeat_interleave(192),
            xy=xy.repeat(n*3,1),modalities=torch.zeros(n*192,dtype=torch.long),
            sensors=self.sensor_ids.repeat_interleave(64).repeat(n),query_time=float(times[-1]),
            ids=list(range(n*192)),encoder_revision=self.scorer.info["encoder_revision"])
        scores=self.scorer.logits(packet).cpu()
        scores=scorer_to_native(scores.reshape(n,3,8,8)).flatten()
        self.last_scores=(n,scores)
        return scores


def main():
    p=argparse.ArgumentParser()
    source = p.add_mutually_exclusive_group(required=True)
    source.add_argument("--binding")
    source.add_argument("--checkpoint")
    p.add_argument("--encoder", help="Local frozen Qwen encoder directory")
    p.add_argument("--sensors", nargs=3, help="Checkpoint sensor names in policy camera order")
    p.add_argument("--step-seconds", type=float, help="Seconds between consecutive latent anchors")
    p.add_argument("--port",type=int,default=29841)
    p.add_argument("--host",default="127.0.0.1");p.add_argument("--device",default="cuda:0")
    args=p.parse_args()
    from training.parallel_scorer.encoders import QwenEncoders
    from training.parallel_scorer.runtime import RuntimeScorer
    if args.binding:
        if any(v is not None for v in (args.encoder, args.sensors, args.step_seconds)):
            p.error("Use checkpoint mode to specify encoder, sensors and frame interval")
        binding=verify_binding(dict(binding=args.binding))
        if binding.get("encoder_image_batch")!=CANONICAL_IMAGE_BATCH:raise ValueError("Online scorer requires canonical one-image encoder plans")
        if binding.get("encoder_environment")!=encoder_environment():raise ValueError("Encoder runtime differs from native plans")
        if binding["chunk_size"]!=2:raise ValueError("Expected two-frame memory plans")
        for name,digest in binding["encoder_sha256"].items():
            if sha256(Path(binding["encoder"])/name)!=digest:raise ValueError("Encoder changed after binding")
        sensor_ids, step_seconds = binding.get("sensor_ids", (0, 1, 2)), 12/30
    else:
        if not args.encoder or not args.sensors or args.step_seconds is None:
            p.error("--checkpoint requires --encoder, --sensors and --step-seconds")
        if not math.isfinite(args.step_seconds) or args.step_seconds <= 0:
            p.error("--step-seconds must be positive and finite")
        binding = dict(checkpoint=args.checkpoint, encoder=args.encoder, scorer_sha256=sha256(args.checkpoint))
        step_seconds = args.step_seconds
    scorer=RuntimeScorer(binding["checkpoint"],args.device)
    revision = scorer.info["encoder_revision"]
    if args.checkpoint:
        mapping = scorer.info.get("sensor_to_id") or {}
        if len(set(args.sensors)) != 3 or any(name not in mapping for name in args.sensors):
            p.error("--sensors must identify three distinct cameras in the scorer checkpoint")
        sensor_ids = tuple(mapping[name] for name in args.sensors)
    elif revision != binding["encoder_revision"]:
        p.error("Encoder revision differs from the scorer binding")
    encoder=QwenEncoders(binding["encoder"],revision,args.device,image_batch=CANONICAL_IMAGE_BATCH).eval()
    sessions={}
    identity=dict(version=VERSION,encoder_image_batch=CANONICAL_IMAGE_BATCH,scorer_sha256=binding["scorer_sha256"],chunk_size=2)
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            try:
                length=int(self.headers["Content-Length"])
                if length<1 or length>16*1024**2:raise ValueError("Invalid request size")
                req=json.loads(self.rfile.read(length))
                if req["scorer_sha256"]!=identity["scorer_sha256"]:raise ValueError("Scorer binding mismatch")
                op=req["op"];sid=req.get("session")
                if op=="status":out=identity
                elif op=="reset":
                    if not req["prompt"].strip():raise ValueError("Missing task prompt")
                    if sid not in sessions and len(sessions)>=8:raise ValueError("Release an old scorer session first")
                    sessions[sid]=ObservedPrefix(encoder,scorer,req["prompt"], sensor_ids, step_seconds);out=identity
                elif op=="release":sessions.pop(sid,None);out=dict(released=True)
                elif op=="append":
                    data=base64.b64decode(req["images"],validate=True)
                    images=np.load(io.BytesIO(data),allow_pickle=False)
                    sessions[sid].append(int(req["start"]),images);out=dict(frames=len(sessions[sid].frames))
                elif op=="score_cells":
                    out=dict(scores=sessions[sid].score_cells(int(req["prefix"]),req["cells"],req.get("query_frame")).tolist())
                elif op=="score_history":
                    out=dict(scores=sessions[sid].score_history(
                        int(req["history_prefix"]),int(req["observed_prefix"])).tolist())
                elif op=="score":out=dict(scores=sessions[sid].score(int(req["prefix"])).tolist())
                else:raise ValueError("Unknown operation")
                payload=json.dumps(out,allow_nan=False).encode();code=200
            except Exception as exc:
                payload=json.dumps(dict(error=str(exc))).encode();code=400
            self.send_response(code);self.send_header("Content-Type","application/json")
            self.send_header("Content-Length",str(len(payload)));self.end_headers();self.wfile.write(payload)
    HTTPServer((args.host,args.port),Handler).serve_forever()

if __name__=="__main__":main()
