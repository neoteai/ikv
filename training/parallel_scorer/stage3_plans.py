"""Memoize exact frozen-scorer plans for an immutable Stage 3 training manifest."""
import hashlib
import json
import os
from pathlib import Path
import shutil
import tempfile
import time

import torch

from .archive import patch_logits, replay_history, commit_frame
from .train_rl import native_domain, partition_observation_slots, native_scores, target_history
from .stage3_inputs import load_executor_batch, load_scorer_inputs


@torch.no_grad()
def select_native_history(scorer, packet, index, modes, budgets, execution=None):
    if scorer.training or any(parameter.requires_grad for parameter in scorer.parameters()):
        raise ValueError("Stage 3 requires a frozen scorer in evaluation mode")
    _, fixed, quotas = partition_observation_slots(packet, index, modes,
                                                         [budgets[0], budgets[2]])
    history = replay_history(packet["times"][index[:, 0]], modes, packet["query_time"],
                             [budgets[0], budgets[2]],
                             lambda ids, t: patch_logits(scorer, packet, index[ids], t), execution)
    logits = patch_logits(scorer, packet, index[history], packet["query_time"]).cpu()
    selected = []
    for modality, quota in enumerate(quotas):
        pool = history[modes[history] == modality]
        order = torch.argsort(logits[modes[history] == modality], descending=True, stable=True)
        selected.append(torch.cat((fixed[modality], pool[order[:quota]])))
    retained = commit_frame(history, torch.where(packet["times"][index[:, 0]] == packet["query_time"])[0],
                            modes, [budgets[0], budgets[2]],
                            lambda ids, t: patch_logits(scorer, packet, index[ids], t), packet["query_time"])
    return selected, retained


@torch.no_grad()
def build_plan(scorer, packet, record, prepared, budgets, patch_size):
    index, modes, maps = native_domain(packet, record, prepared, patch_size)
    execution = []
    selected, retained = select_native_history(scorer, packet, index, modes, budgets, execution)
    _, _, quotas = partition_observation_slots(packet, index, modes, [budgets[0], budgets[2]])
    target = target_history(retained, modes, quotas, record,
                            lambda ids, t: patch_logits(scorer, packet, index[ids], t))
    video, tactile = native_scores(selected, maps)
    return execution, retained, target, video, tactile


class SelectionCache:
    def __init__(self, scorer, revision, budgets, patch_size):
        if scorer.training or any(p.requires_grad for p in scorer.parameters()):
            raise ValueError("A cached selection requires an immutable, frozen scorer")
        self.scorer = scorer
        self.revision = revision
        self.budgets = tuple(budgets)
        self.patch_size = tuple(patch_size)
        self.plans = {}

    @torch.no_grad()
    def plan(self, row_index, record, prepared):
        tactile = prepared["action_dict"].get("tactile_global_targets")
        key = (row_index, record.get("id"), tuple(prepared["latent_dict"]["targets"].shape),
               None if tactile is None else tuple(tactile.shape))
        if key in self.plans:
            return self.plans[key]

        if self.scorer is None:
            raise ValueError("Record or executor input shape differs from precomputed selection")
        packet = load_scorer_inputs(record, self.revision)
        if record.get("supervision") == "trajectory":
            from .stage3_trajectory import build_trajectory_plan
            result = build_trajectory_plan(self.scorer, packet, record, prepared,
                                           self.budgets, self.patch_size)
        else:
            result = build_plan(self.scorer, packet, record, prepared, self.budgets, self.patch_size)
        self.plans[key] = result
        return result


def _input_signature(rows, indices, revision, budgets, patch_size):
    order = [(i, rows[i].get("id"), rows[i].get("n0_batch"),
              rows[i].get("query_frame"), rows[i].get("target_raw_frame"), rows[i].get("supervision")) for i in indices]
    config = (order, revision, list(budgets), list(patch_size))
    return hashlib.sha256(json.dumps(config, separators=(",", ":")).encode()).hexdigest()


def _plan_directory(rows, indices, budgets):
    # Two int64 read/commit vectors per frame plus query/target indices,
    # dense float scores and torch serialization headers.
    needed = 0
    for i in indices:
        row = rows[i]
        provenance = row.get("alignment_provenance")
        if not isinstance(provenance, dict) or not provenance.get("anchors"):
            return None
        frames = len(provenance["anchors"])
        native_count = len(row.get("video_candidate_map", ())) + len(row.get("tactile_candidate_map", ()))
        layouts = 4 if row.get("supervision") == "trajectory" else 1
        needed += layouts * (16 * (frames + 1) * (budgets[0] + budgets[2]) + 4 * native_count)
        needed += layouts * 4096 * (frames + 3)
    if shutil.disk_usage("/dev/shm").free > needed:
        return tempfile.mkdtemp(prefix="stage3-plans-", dir="/dev/shm")
    return None


def _check_replica_errors(error, world):
    import torch.distributed as dist

    errors = [None] * world
    dist.all_gather_object(errors, error)
    failures = [e for e in errors if e]
    if failures:
        raise RuntimeError("Stage 3 precomputation failed: " + "; ".join(failures))


def precompute_plans(scorer, revision, budgets, patch_size, rows, indices=None):
    """Build exact archive plans once per record across all GPUs on one node.

    All replicas load read-only, privately mapped CPU tensors backed by the
    same tmpfs files. Unlink those files after every rank has mapped them.
    The tensor storages stay valid until the final rank releases its mapping.
    """
    import torch.distributed as dist

    started = time.monotonic()
    distributed = dist.is_initialized()
    rank = dist.get_rank() if distributed else 0
    world = dist.get_world_size() if distributed else 1
    indices = list(range(len(rows))) if indices is None else sorted(set(indices))
    cache = SelectionCache(scorer, revision, budgets, patch_size)

    def prepare(i):
        record = rows[i]
        raw = load_executor_batch(record, patch_size)
        shape_input = {"latent_dict": {"targets": raw["latents"]},
                       "action_dict": {"tactile_global_targets": raw.get("tactile_global_latent")}}
        return cache.plan(i, record, shape_input)

    # A shared local tmpfs is an optional optimization. Replicas on separate
    # hosts can build their plans independently without exchanging large objects.
    directory = [None]
    if world > 1:
        # Catch different input order before assigning files to ranks.
        if any(i < 0 or i >= len(rows) for i in indices):
            signature = None
        else:
            signature = _input_signature(rows, indices, revision, budgets, patch_size)
        signatures = [None] * world
        dist.all_gather_object(signatures, signature)
        if None in signatures or len(set(signatures)) != 1:
            raise ValueError("Stage 3 ranks disagree on selection inputs or manifest order")
        if rank == 0 and world == int(os.environ.get("LOCAL_WORLD_SIZE", str(world))):
            try:
                directory[0] = _plan_directory(rows, indices, budgets)
            except OSError:
                pass
        dist.broadcast_object_list(directory, src=0)
    root = Path(directory[0]) if directory[0] is not None else None
    if root is not None:
        device = next(scorer.parameters()).device
        visible = torch.tensor(int(root.is_dir()), device=device)
        dist.all_reduce(visible, op=dist.ReduceOp.MIN)
        if not visible.item():
            if rank == 0:
                shutil.rmtree(root)
            root = None
    if root is None:
        error = None
        try:
            for i in indices:
                prepare(i)
        except Exception as exc:
            if world == 1:
                raise
            error = f"rank {rank} building row {i}: {type(exc).__name__}: {exc}"
        if world > 1:
            _check_replica_errors(error, world)
        cache.scorer = None
        if rank == 0:
            print(f"Frozen scorer precomputation: {len(indices)} records per replica, "
                  f"{time.monotonic()-started:.3f} seconds", flush=True)
        return cache

    # Spread the expensive longer prefixes over the workers first.
    def work(i):
        spec = rows[i].get("scorer_bank", {})
        provenance = rows[i].get("alignment_provenance", {})
        frames = len(provenance.get("anchors", ())) if isinstance(provenance, dict) else 1
        return frames * min(frames, 24)**2 * max(1, len(spec.get("views", ())))**2

    schedules = [[] for _ in range(world)]
    weights = [0] * world
    for i in sorted(indices, key=work, reverse=True):
        dst = min(range(world), key=weights.__getitem__)
        schedules[dst].append(i)
        weights[dst] += work(i)
    try:
        error = None
        try:
            for i in schedules[rank]:
                plan = prepare(i)
                key, = cache.plans.keys()
                torch.save((key, plan), root / f"{i}.pt")
                cache.plans.clear()
        except Exception as exc:
            error = f"rank {rank} building row {i}: {type(exc).__name__}: {exc}"
        _check_replica_errors(error, world)
        cache.scorer = None
        error = None
        try:
            for i in indices:
                key, plan = torch.load(root / f"{i}.pt", map_location="cpu",
                                       weights_only=True, mmap=True)
                if key[:2] != (i, rows[i].get("id")):
                    raise ValueError("Unexpected manifest row in selection plan")
                cache.plans[key] = plan
        except Exception as exc:
            error = f"rank {rank} mapping row {i}: {type(exc).__name__}: {exc}"
        # Ranks have finished mapping or reported an error before cleanup.
        _check_replica_errors(error, world)
    finally:
        if rank == 0:
            shutil.rmtree(root)
    if rank == 0:
        print(f"Frozen scorer precomputation: {len(indices)} records, {world} ranks, "
              f"{time.monotonic()-started:.3f} seconds", flush=True)
    return cache
