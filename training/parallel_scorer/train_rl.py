"""Group-relative native-KV selection with the existing frozen N0 FM evaluator.
Manifest: feature_path plus n0_batch, target_raw_frame, query_frame,
alignment_provenance, video_candidate_map and optional tactile_candidate_map.
Each map covers ALL clean native tokens (including target); values are feature
row indices, or -1 ONLY for the final target tokens. Mapping is explicit.
"""
import argparse,json,random,os,time,hashlib
import torch.distributed as dist
from pathlib import Path
from copy import deepcopy
import torch
from .model import load_scorer,save_scorer
from .query_sampling import load_query, validate_manifest
from .archive import patch_logits, replay_history, commit_frame
from .rl import sample_modalities,path_logprob,group_loss,SensitivityWeights
from training.qwen_scorer.grpo.train import build_reward

def native_domain(packet,record,prepared,patch):
    if record["target_raw_frame"]<=record["query_frame"] or not record.get("alignment_provenance"):
        raise ValueError("Causal target/provenance required")
    shape=prepared["latent_dict"]["targets"].shape
    frames=shape[2];per_frame=(shape[-2]//patch[1])*(shape[-1]//patch[2])
    result=[];modes=[];maps=[]
    for m,key,total,last in [(0,"video_candidate_map",frames*per_frame,per_frame)]:
        maps.append(validate_map(record[key],total,last,packet,m))
    tactile=prepared["action_dict"].get("tactile_global_targets")
    if tactile is not None and "tactile_candidate_map" not in record:
        raise ValueError("Tactile FM input requires an explicit tactile candidate map")
    if tactile is not None:
        _,s,c,f,h,w=tactile.shape
        if f!=frames:raise ValueError("Tactile temporal mismatch")
        # Sensor-major layout: each sensor's final frame is a target.
        p=(h//patch[1])*(w//patch[2])
        mapping=torch.as_tensor(record["tactile_candidate_map"],dtype=torch.long)
        if mapping.shape[0]!=s*f*p:raise ValueError("Tactile map length")
        parts=[validate_map(v.tolist(),f*p,p,packet,1) for v in mapping.reshape(s,f*p,-1)]
        maps.append(torch.cat(parts))
    else:maps.append(torch.empty((0,4),dtype=torch.long))
    for m,mapping in enumerate(maps):
        valid=mapping>=0
        if mapping.ndim == 2: valid = valid.all(-1)
        result.append(mapping[valid]);modes.append(torch.full((int(valid.sum()),),m,dtype=torch.long))
    return torch.cat(result),torch.cat(modes),maps

def validate_map(values,total,target_count,packet,modality):
    x=torch.as_tensor(values,dtype=torch.long)
    if x.ndim == 1: x=x[:,None]
    if x.ndim == 2 and x.shape[1] == 1: x=x.expand(-1,4)
    observed = total - target_count
    if x.shape!=(total,4) or (x[:observed]<0).any() or (x[observed:]!=-1).any():
        raise ValueError("Map must cover all history and exclude exactly final target")
    v=x[x>=0]
    if (v>=len(packet["features"])).any():raise ValueError("Unknown feature row")
    if (packet["modalities"][v]!=modality).any():raise ValueError("Map modality mismatch")
    return x

def partition_observation_slots(packet,index,modes,budgets):
    times = packet["times"][index]
    if (times != times[:, :1]).any():
        raise ValueError("A native KV slot cannot mix scorer cells from different times")
    if (times > packet["query_time"]).any():
        raise ValueError("Future observations cannot enter the native KV pool")
    current = times[:, 0] == packet["query_time"]
    fixed = [torch.where(current & (modes == modality))[0] for modality in (0, 1)]
    quotas = [budget - len(slots) for budget, slots in zip(budgets, fixed)]
    if any(quota < 0 for quota in quotas):
        raise ValueError("Current observations exceed the native modality budget")
    return torch.where(~current)[0], fixed, quotas


def target_history(retained, modes, quotas, record, score):
    """Read the committed archive again before inserting the noisy target patches."""
    fps = record.get("scorer_bank", {}).get("fps", record.get("fps"))
    time = record["target_raw_frame"] / float(fps)
    values = score(retained, time).to(modes.device)
    selected = []
    for modality, quota in enumerate(quotas):
        slots = torch.where(modes[retained] == modality)[0]
        order = values[slots].argsort(descending=True, stable=True)
        selected.append(retained[slots[order[:quota]]])
    return torch.cat(selected)


def native_scores(paths,maps):
    sizes=[int((m>=0).all(-1).sum()) for m in maps];offset=0;values=[]
    selected=torch.cat(paths).cpu()
    for m,size in zip(maps,sizes):
        v=torch.zeros(len(m))
        loc=torch.where((m>=0).all(-1))[0]
        choice=selected[(selected>=offset)&(selected<offset+size)]-offset
        v[loc[choice]]=1.
        values.append(v);offset+=size
    return values

def calibrate_reward(reward, rows, revision, cfg):
    """Estimate fixed channel scales on a task-stratified training subset."""
    rng = random.Random(cfg.get("seed", 42))
    count = int(cfg["calibration_queries_per_task"])
    draws = int(cfg["calibration_draws"])
    if min(count, draws) < 1:
        raise ValueError("Calibration requires positive query and draw counts")
    by_task = {}
    for record in rows:
        by_task.setdefault(record["task"], []).append(record)
    sums = torch.zeros(3, dtype=torch.float64)
    query_ids = []
    for task in sorted(by_task):
        group = by_task[task]
        for record in rng.sample(group, min(count, len(group))):
            record, packet, raw = load_query(record, revision, rng, cfg)
            query_ids.append(record["id"])
            budgets = rng.choice(cfg["budget_choices"])
            for _ in range(draws):
                prepared = reward.prepare(raw, rng.randrange(2**31), rng.randrange(1000))
                index, modes, maps = native_domain(packet, record, prepared, reward.trainer.patch_size)
                history, fixed, quotas = partition_observation_slots(
                    packet, index, modes, [budgets[0], budgets[2]])
                times = packet["times"][index]
                execution = []
                history = replay_history(times[:, 0], modes, packet["query_time"], [budgets[0], budgets[2]],
                                         lambda ids, t: times[ids, 0], execution)
                prepared["ikv_training"]["archive_execution"] = execution
                prepared["ikv_training"]["query_retained"] = commit_frame(
                    history, torch.where(times[:, 0] == packet["query_time"])[0], modes,
                    [budgets[0], budgets[2]], lambda ids, t: times[ids, 0], packet["query_time"])
                prepared["ikv_training"]["target_history"] = target_history(
                    prepared["ikv_training"]["query_retained"], modes, quotas, record,
                    lambda ids, t: times[ids, 0])
                selected = []
                for modality, quota in enumerate(quotas):
                    pool = history[modes[history] == modality]
                    order = torch.argsort(times[pool, 0], descending=True, stable=True)
                    selected.append(torch.cat((fixed[modality], pool[order[:quota]])))
                visual, tactile = native_scores(selected, maps)
                _, losses, _ = reward.evaluate(prepared, visual, budgets, tactile if len(tactile) else None)
                sums += torch.tensor([losses[k] for k in ("video", "action", "tactile")], dtype=sums.dtype)
    scales = (sums / (len(query_ids) * draws)).clamp_min(1e-6)
    return dict(reward_scales=scales.tolist(), query_ids=query_ids, draws_per_query=draws)


def main():
    p=argparse.ArgumentParser();p.add_argument("--config",required=True);a=p.parse_args()
    import yaml
    cfg=yaml.safe_load(Path(a.config).read_text())
    if "budget_choices" not in cfg:
        from n0_twam.task_pipeline.config import modality_budgets
        resolved = json.loads(Path(cfg["n0_resolved_config"]).read_text())
        cfg["budget_choices"] = [modality_budgets(resolved)]
    out=Path(cfg["output"])
    rank=int(os.environ.get("RANK",0));world=int(os.environ.get("WORLD_SIZE",1))
    device=f"cuda:{os.environ.get('LOCAL_RANK',0)}" if world>1 else cfg.get("device","cuda:0")
    if world>1:cfg["n0_device"]=device
    from training.qwen_scorer.grpo.safety import require_idle_devices
    require_idle_devices(dict(qwen_device=device,n0_device=cfg["n0_device"]))
    if world>1:
        torch.cuda.set_device(device);dist.init_process_group("nccl")
    if rank==0:out.mkdir(parents=True,exist_ok=False)
    if world>1:dist.barrier()
    model,info=load_scorer(cfg["checkpoint"],device)
    reference=deepcopy(model).eval().requires_grad_(False)
    rows=[json.loads(s) for s in Path(cfg["manifest"]).read_text().splitlines() if s.strip()]
    if not rows:raise ValueError("Empty RL manifest")
    validate_manifest(rows, cfg)
    if cfg.get("held_out_manifest"):
        from .data import check_disjoint
        held_out=[json.loads(s) for s in Path(cfg["held_out_manifest"]).read_text().splitlines() if s.strip()]
        check_disjoint(rows,held_out)
    reward = build_reward(dict(cfg, reward_scales=cfg.get("reward_scales", [1., 1., 1.])))
    if "reward_scales" not in cfg:
        results = [calibrate_reward(reward, rows, info["encoder_revision"], cfg) if rank == 0 else None]
        if world > 1:
            dist.broadcast_object_list(results, src=0)
        cfg["reward_scales"] = results[0]["reward_scales"]
        reward.scales = cfg["reward_scales"]
        if rank == 0:
            (out / "calibration.json").write_text(json.dumps(results[0], indent=2))
    if cfg.get("group_size",4)!=4:raise ValueError("Initial group size is four")
    optimizer=torch.optim.AdamW(model.parameters(),lr=cfg.get("learning_rate",1e-5))
    rng=random.Random(cfg.get("seed",42)+rank);shuffle_rng=random.Random(cfg.get("seed",42));torch.manual_seed(cfg.get("seed",42)+rank)
    accumulation=int(cfg.get("gradient_accumulation_frames",4))
    if accumulation<1:raise ValueError("Invalid accumulation")
    wb=None
    if rank==0:
        (out/"config.json").write_text(json.dumps(cfg,indent=2))
        if cfg.get("wandb",{}).get("enabled",False):
            import wandb
            options=cfg["wandb"]
            wb=wandb.init(project=options["project"],entity=options.get("entity"),
                name=options.get("name"),config=dict(cfg,world_size=world),dir=str(out),mode="online")
            (out/"WANDB.json").write_text(json.dumps(dict(url=wb.url,id=wb.id)))
    sensitivity=SensitivityWeights(
        decay=cfg.get("sensitivity_ema_decay",.95),
        minimum=cfg.get("sensitivity_weight_min",.25),
        maximum=cfg.get("sensitivity_weight_max",4.))
    updates=0
    per_epoch=len(rows)//(world*accumulation) if world>1 else (len(rows)+accumulation-1)//accumulation
    if not per_epoch:raise ValueError("Not enough queries for one distributed update")
    target=cfg.get("max_updates",650)
    if target<1:raise ValueError("max_updates must be positive")
    for epoch in range(cfg.get("epochs",(target+per_epoch-1)//per_epoch)):
        shuffle_rng.shuffle(rows)
        usable=(len(rows)//(world*accumulation))*(world*accumulation) if world>1 else len(rows)
        if not usable:raise ValueError("Not enough queries for one distributed update")
        for begin in range(0,usable,accumulation*world):
            start=begin+rank*accumulation
            group=rows[start:start+accumulation];optimizer.zero_grad(set_to_none=True)
            update_start=time.monotonic()
            pending=[];audits=[]
            for r in group:
                r,packet,raw=load_query(r,info["encoder_revision"],rng,cfg)
                budgets=list(rng.choice(cfg["budget_choices"])) # video, action, tactile
                noise_seed,time_index=rng.randrange(2**31),rng.randrange(1000)
                prepared=reward.prepare(raw,noise_seed,time_index)
                index,modes,maps=native_domain(packet,r,prepared,reward.trainer.patch_size)
                history,fixed,quotas=partition_observation_slots(packet,index,modes,[budgets[0],budgets[2]])
                model.eval()
                times = packet["times"][index[:, 0]]
                execution = []
                history = replay_history(times, modes, packet["query_time"], [budgets[0], budgets[2]],
                                         lambda ids, t: patch_logits(model, packet, index[ids], t), execution)
                prepared["ikv_training"]["archive_execution"] = execution
                prepared["ikv_training"]["query_retained"] = commit_frame(
                    history, torch.where(times == packet["query_time"])[0], modes,
                    [budgets[0], budgets[2]], lambda ids, t: patch_logits(model, packet, index[ids], t),
                    packet["query_time"])
                prepared["ikv_training"]["target_history"] = target_history(
                    prepared["ikv_training"]["query_retained"], modes, quotas, r,
                    lambda ids, t: patch_logits(model, packet, index[ids], t))
                index=index[history];modes=modes[history].to(device)
                with torch.no_grad():
                    z=patch_logits(model,packet,index,packet["query_time"])
                    ref=patch_logits(reference,packet,index,packet["query_time"])
                    paths=[sample_modalities(z,modes,quotas) for _ in range(4)]
                    old=torch.stack([path_logprob(z,modes,p) for p in paths])
                rewards=[];fm=[]
                for path in paths:
                    selected=[torch.cat((fixed[modality],history[order.cpu()])) for modality,order in enumerate(path)]
                    v,t=native_scores(selected,maps)
                    value,detail,selected=reward.evaluate(prepared,v,budgets,t if len(t) else None)
                    rewards.append(value);fm.append(detail)
                pending.append((r,packet,index,modes,paths,old,ref,rewards))
                has_choice = any(0 < quota < int((modes == m).sum()) for m, quota in enumerate(quotas))
                audits.append(dict(episode_id=r["episode_id"], query_frame=r["query_frame"],
                    target_raw_frame=r["target_raw_frame"],has_choice=has_choice,budgets=budgets,noise_seed=noise_seed,time_index=time_index,fm=fm,
                    unique_sets=len({tuple(sorted(torch.cat(p).tolist())) for p in paths})))
            all_rewards=[item[-1] for item in pending]
            if world>1:
                gathered=[None]*world;dist.all_gather_object(gathered,all_rewards)
                all_rewards=[r for part in gathered for r in part]
            fractions,spreads,raw_weights=sensitivity.weights(all_rewards)
            offset=rank*accumulation
            fractions=fractions[offset:offset+len(group)]*world
            spreads=spreads[offset:offset+len(group)];raw_weights=raw_weights[offset:offset+len(group)]
            for query_index,(r,packet,index,modes,paths,old,ref,rewards) in enumerate(pending):
                model.train()
                with torch.autocast("cuda",dtype=torch.bfloat16,enabled=device.startswith("cuda")):
                    new=patch_logits(model,packet,index,packet["query_time"])
                loss=group_loss(new,modes,paths,old,rewards)
                # Explicit logit anchoring, NOT mislabeled as subset-policy KL.
                anchor=0.
                for m in (0,1):
                    x=new[modes==m];y=ref[modes==m]
                    if len(x):anchor=anchor+((x-x.mean())-(y-y.mean())).square().mean()
                policy_loss=loss
                loss=fractions[query_index].to(device)*policy_loss+cfg.get("reference_logit_weight",.01)*anchor/len(group)
                loss.backward()
                with (out/("metrics.jsonl" if rank==0 else f"metrics-rank{rank}.jsonl")).open("a") as f:
                    f.write(json.dumps(dict(id=r["id"],update=updates,rewards=rewards,
                       loss=float(loss.detach()),sensitivity=float(spreads[query_index]),
                       query_weight=float(raw_weights[query_index]),query_fraction=float(fractions[query_index])/world,
                       sensitivity_ema=sensitivity.reference,**audits[query_index]))+"\n")
            if world>1:
                for parameter in model.parameters():
                    if parameter.grad is None:parameter.grad=torch.zeros_like(parameter)
                    dist.all_reduce(parameter.grad);parameter.grad.div_(world)
            all_audits=audits
            if world>1:
                collected=[None]*world;dist.all_gather_object(collected,audits)
                all_audits=[entry for part in collected for entry in part]
            norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            if not torch.isfinite(norm):raise FloatingPointError("Nonfinite RL gradient")
            if any(entry["has_choice"] for entry in all_audits):
                optimizer.step()
            updates+=1
            if world>1 and updates==1:
                digest=hashlib.sha256()
                for parameter in model.parameters():digest.update(parameter.detach().cpu().contiguous().numpy().tobytes())
                signatures=[None]*world;dist.all_gather_object(signatures,digest.hexdigest())
                if len(set(signatures))!=1:raise RuntimeError("Scorer replicas diverged")
                if rank==0:(out/"SYNC_VERIFIED.json").write_text(json.dumps(dict(update=updates,world_size=world,sha256=signatures[0])))
            if rank==0:
                summary=dict(update=updates,reward_mean=float(torch.tensor(all_rewards).mean()),
                    sensitivity_mean=float(torch.tensor(all_rewards).std(-1,unbiased=False).mean()),
                    grad_norm=float(norm),seconds=time.monotonic()-update_start,queries=len(all_rewards),
                    unique_sets_mean=sum(x['unique_sets'] for x in all_audits)/len(all_audits))
                for modality in ('video','action','tactile'):
                    summary['fm/'+modality]=sum(d[modality] for a in all_audits for d in a['fm'])/(4*len(all_audits))
                with (out/"updates.jsonl").open("a") as f:f.write(json.dumps(summary)+"\n")
                print(json.dumps(summary),flush=True)
                if wb:wb.log(summary,step=updates,commit=True)
                if updates==1 or updates%cfg.get("save_every",10)==0 or updates==target:
                    save_scorer(model,out/f"scorer-{updates}.pt",encoder_revision=info["encoder_revision"],
                        sensor_to_id=info.get("sensor_to_id"),sensitivity_reference=sensitivity.reference)
                    torch.save(dict(update=updates,optimizer=optimizer.state_dict(),
                        sensitivity_reference=sensitivity.reference),out/f"optimizer-{updates}.pt")
            if updates>=target:
                if wb:wb.finish()
                if world>1:dist.destroy_process_group()
                return
    if rank==0:
        save_scorer(model,out/f"scorer-{updates}.pt",encoder_revision=info["encoder_revision"],
            sensor_to_id=info.get("sensor_to_id"),sensitivity_reference=sensitivity.reference)
        if wb:wb.finish()
    if world>1:dist.destroy_process_group()
if __name__=="__main__":main()
