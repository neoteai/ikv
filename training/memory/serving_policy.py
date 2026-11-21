"""Native-cache adapter for the same causal eviction used by offline plans."""
import torch
from n0_twam.models.global_kv_retention import RetentionConfig
from n0_twam.models.multimodal_kv_retention import MultimodalKVRetention
from .selection import evict


def native_ids(rows):
    """Even IDs are RGB frame*192+patch; odd IDs are action frame*12+step."""
    times=rows["world_time_id"].float()
    kind=rows["kind"].long()
    frame=times.floor().long()
    if (frame<0).any() or ((kind<0)|(kind>1)).any():
        raise ValueError("Only nonnegative RGB/action native addresses are allowed")
    ids=torch.empty_like(frame)
    video=kind==0
    grid=rows["grid_position"]
    rc=grid[video,:2]
    if (times[video]!=frame[video]).any() or not torch.equal(rc,rc.round()):
        raise ValueError("RGB address must lie on the native integer grid")
    if ((rc[:,0]<0)|(rc[:,0]>=8)|(rc[:,1]<0)|(rc[:,1]>=24)).any():
        raise ValueError("Memory requires a dense 8x24 native RGB grid")
    ids[video]=2*(frame[video]*192+rc[:,0].long()*24+rc[:,1].long())
    ordinal=((times[~video]-frame[~video])*13).round().long()-1
    if ((ordinal<0)|(ordinal>=12)).any():
        raise ValueError("Memory requires twelve native action positions")
    expected=frame[~video]+(ordinal+1).float()/13
    if not torch.allclose(times[~video],expected,atol=2e-5,rtol=0):
        raise ValueError("Unexpected action clock")
    ids[~video]=2*(frame[~video]*12+ordinal)+1
    if len(ids.unique())!=len(ids):
        raise ValueError("Duplicate native KV address")
    return ids


class FrozenMemoryRetention(MultimodalKVRetention):
    """Read-only planning; temporary denoising passes cannot mutate history."""
    def __init__(self, device, score_cells, budgets=(3584,512), *, observed_prefix):
        config=RetentionConfig(version=2,video_capacity=budgets[0],action_capacity=budgets[1],
            tactile_capacity=0,query_weight=0.,action_query_weight=0.,tactile_query_weight=0.,
            visual_weight=0.,time_weight=0.,contact_weight=0.,persistence_weight=0.,
            class_recency_weight=0.,task_weight=0.)
        super().__init__(sum(budgets),device,config)
        self.score_cells = score_cells
        self.observed_prefix = observed_prefix
        self.data["memory_id"]=torch.full((self.capacity,),-1,dtype=torch.long,device=self.device)

    def plan(self,mask,count,rows):
        ids=native_ids(rows)
        if count!=len(ids):raise ValueError("Incoming token count mismatch")
        live=mask.nonzero().flatten()
        kinds=self.data["kind"][live]
        current=self.data["memory_id"][live]
        if torch.isin(ids,current).any():
            raise ValueError("Prediction must be cleared before real grounding")
        incoming=tuple(int((rows["kind"]==k).sum()) for k in (0,1))
        scores=current.float()
        video=kinds==0
        if incoming[0] and video.any():
            prefix = int(rows["world_time_id"][rows["kind"] == 0].min())
            observed = self.observed_prefix()
            if type(observed) is not int or not 0 < prefix <= observed:
                raise ValueError("Incoming RGB exceeds the available observed prefix")
            scores[video] = self.patch_scores(prefix, current[video], prefix)
        kept=evict(current,kinds,scores,incoming,tuple(int(v) for v in self.budgets[:2]))
        victims=live[~torch.isin(current,kept)]
        remaining=mask.clone();remaining[victims]=False
        slots=(~remaining).nonzero().flatten()[:count]
        if len(slots)!=count:raise ValueError("Native KV capacity mismatch")
        return slots,victims

    def patch_scores(self, prefix, ids, query_frame):
        patches = ids // 2
        frames, slots = patches // 192, patches % 192
        if (frames >= prefix).any():
            raise ValueError("Cannot score target/future RGB")
        cells = frames*192 + (slots % 24 // 8)*64 + (slots // 24)*8 + slots % 8
        ordered, order = cells.sort()
        value = self.score_cells(prefix, ordered.tolist(), query_frame)
        logits = torch.as_tensor(value, device=self.device, dtype=torch.float32)
        if logits.shape != ordered.shape or not torch.isfinite(logits).all():
            raise ValueError("Frozen scorer returned malformed resident scores")
        return logits[order.argsort()]

    def capture_evicted(self, attentions, name, victims):
        metadata = {key: value[victims] for key, value in self.data.items()}
        layers = [attn._snapshot_cache_slots(attn.attn_caches[name], victims) for attn in attentions]
        return metadata, layers

    def retain_observed(self, attentions, name, rows, evicted, journal):
        metadata, layers = evicted
        cache = attentions[0].attn_caches[name]
        live = torch.where(cache["mask"] & (self.data["kind"] == 0))[0]
        live_ids = self.data["memory_id"][live]
        old_ids = metadata["memory_id"]
        ids = torch.cat((live_ids, old_ids))
        prefix = int(rows["world_time_id"].max()) + 1
        if prefix > self.observed_prefix():
            raise ValueError("Cannot retain unobserved RGB")
        scores = self.patch_scores(prefix, ids, prefix - 1)
        order = ids.argsort()
        keep = order[scores[order].argsort(descending=True, stable=True)[:self.budgets[0]]]
        source = keep[keep >= len(live)] - len(live)
        if not len(source):
            return
        dest = live[~torch.isin(live_ids, ids[keep])]
        for attn, saved in zip(attentions, layers):
            cache = attn.attn_caches[name]
            journal.append((attn, name, attn._snapshot_cache_slots(cache, dest)))
            for key in ("k", "v"):
                cache[key][:, dest] = saved[key][:, source]
            for key in ("id", "mask", "is_pred"):
                cache[key][dest] = saved[key][source]
            for key, value in (cache.get("semantic") or {}).items():
                if saved["semantic"] is not None:
                    value[dest] = saved["semantic"][key][source]
                elif key == "valid":
                    value[dest] = False
        for key, value in metadata.items():
            if value.shape[1:] == self.data[key].shape[1:]:
                self.data[key][dest] = value[source]
            else:
                self.data[key][dest] = 0

    def commit(self,slots,rows,old_mask):
        ids=native_ids(rows)
        super().commit(slots,rows,old_mask)
        self.data["memory_id"][slots]=ids
