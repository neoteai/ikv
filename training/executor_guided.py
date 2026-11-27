"""Stage 3: executor FM loss conditioned on a frozen parallel scorer."""
import time

import torch

from training.parallel_scorer.stage3_plans import build_plan, precompute_plans, select_native_history
from training.parallel_scorer.stage3_inputs import load_executor_batch, load_scorer_inputs
from training.qwen_scorer.grpo.fm import executor_query_loss
from training.parallel_scorer.stage3_trajectory import (
    build_trajectory_plan, trajectory_loss, validate_trajectory_records, sample_trajectory_budgets,
)


def guided_loss(trainer, executor, scorer, packet, record, prepared, budgets):
    if not executor.training:
        raise ValueError("Stage 3 requires an executor in training mode")
    execution, retained, target, video, tactile = build_plan(
        scorer, packet, record, prepared, budgets, trainer.patch_size)
    prepared["ikv_training"].update(archive_execution=execution, query_retained=retained,
                                    target_history=target)
    losses, _ = executor_query_loss(trainer, executor, prepared, video, budgets,
                                    tactile if len(tactile) else None)
    if not losses["total_loss"].requires_grad:
        raise RuntimeError("Executor flow-matching loss has no gradient")
    return losses


def run_updates(trainer, scorer, revision, rows, budgets, steps, save_every, *, plans=None):
    from torch.utils.data import DistributedSampler
    from training.parallel_scorer.data import load_record
    config = trainer.config
    sampler = DistributedSampler(rows, num_replicas=config.world_size, rank=config.rank,
                                 shuffle=True, seed=config.seed)
    accumulation = trainer.gradient_accumulation_steps
    epoch = 0
    stream = iter(sampler)
    trainer.optimizer.zero_grad(set_to_none=True)
    while trainer.step < steps:
        started = time.monotonic()
        summed_loss = torch.zeros((), device=trainer.device)
        sampled_capacities = []
        for micro_step in range(accumulation):
            try:
                index = next(stream)
            except StopIteration:
                epoch += 1
                sampler.set_epoch(epoch)
                stream = iter(sampler)
                index = next(stream)
            record = rows[index]
            raw = (load_executor_batch(record, trainer.patch_size) if plans is not None or record.get("supervision") == "trajectory" else
                   torch.load(record["n0_batch"], map_location="cpu", weights_only=True))
            prepared = trainer._prepare_input_dict(trainer.convert_input_format(raw))
            prepared["ikv_training"].pop("history_cache_key", None)
            if record.get("supervision") == "trajectory":
                if hasattr(trainer.transformer, "set_requires_gradient_sync"):
                    # Match Stage 1: keep accumulated gradients sharded on every micro-batch.
                    trainer.transformer.set_requires_gradient_sync(True)
                current_budgets = budgets
                if getattr(config, "stage3_capacity_sampling", "fixed") == "stage1":
                    if plans is not None:
                        raise ValueError("Random capacities cannot reuse fixed-capacity eviction plans")
                    current_budgets = sample_trajectory_budgets(prepared, budgets, trainer.device)
                plan = (plans.plan(index, record, prepared) if plans is not None else
                        build_trajectory_plan(scorer, load_scorer_inputs(record, revision), record,
                                              prepared, current_budgets, trainer.patch_size,
                                              chunks=(prepared["chunk_size"],)))
                sampled_capacities.append(sum(current_budgets))
                losses = trajectory_loss(trainer, trainer.transformer, prepared, plan, current_budgets)
            else:
                prepared["chunk_size"] = 1
                prepared["window_size"] = 2 * prepared["latent_dict"]["targets"].shape[2] + 2
                prepared["ikv_training"].update(execution="masked", compact_attention=False,
                                                sample_capacity=False)
                if plans is None:
                    packet = load_record(record, revision)
                    losses = guided_loss(trainer, trainer.transformer, scorer, packet, record, prepared, budgets)
                else:
                    execution, retained, target, video, tactile = plans.plan(index, record, prepared)
                    prepared["ikv_training"].update(
                        archive_execution=execution, query_retained=retained, target_history=target,
                        lean_archive_inputs=True,
                        final_frame_only=not getattr(trainer.transformer, "use_contact_gate", False),
                    )
                    losses, _ = executor_query_loss(trainer, trainer.transformer, prepared, video,
                                                     budgets, tactile if len(tactile) else None)
            summed_loss += losses["total_loss"].detach()
            losses["total_loss"].backward()
        torch.nn.utils.clip_grad_norm_(trainer.transformer.parameters(), 2., error_if_nonfinite=True)
        trainer.optimizer.step()
        trainer.lr_scheduler.step()
        trainer.optimizer.zero_grad(set_to_none=True)
        trainer.step += 1
        torch.distributed.all_reduce(summed_loss)
        capacity_metrics = {}
        if sampled_capacities:
            capacity_stats = torch.tensor([sum(sampled_capacities) / accumulation,
                                           min(sampled_capacities), max(sampled_capacities)],
                                          device=trainer.device, dtype=torch.float32)
            torch.distributed.all_reduce(capacity_stats[:1])
            torch.distributed.all_reduce(capacity_stats[1:2], op=torch.distributed.ReduceOp.MIN)
            torch.distributed.all_reduce(capacity_stats[2:], op=torch.distributed.ReduceOp.MAX)
            capacity_metrics = dict(zip(("ikv/capacity_mean", "ikv/capacity_min", "ikv/capacity_max"),
                (capacity_stats[0].item() / config.world_size, capacity_stats[1].item(), capacity_stats[2].item())))
        if config.rank == 0:
            mean_loss = summed_loss.item() / config.world_size
            elapsed = time.monotonic() - started
            print(f"optimizer_step={trainer.step} loss={mean_loss:.8f}", flush=True)
            print(f"timing step={trainer.step} seconds={elapsed:.3f}", flush=True)
            if capacity_metrics:
                print(f"capacity step={trainer.step} {capacity_metrics}", flush=True)
            if config.enable_wandb:
                trainer.wandb.log({
                    **capacity_metrics,
                    "optimizer_step": trainer.step,
                    "loss_metrics/global_avg_total_loss": mean_loss,
                    "time/optimizer_step_seconds": elapsed,
                }, step=trainer.step, commit=True)
        if trainer.step % save_every == 0 or trainer.step == steps:
            trainer.save_checkpoint()


def main():
    import hashlib
    import argparse
    import json
    import os
    from pathlib import Path
    from training.parallel_scorer.data import records
    from training.parallel_scorer.model import load_scorer
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("task-config", "stage1-checkpoint", "scorer", "manifest", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--budgets", type=int, nargs=3, help="Override the task modality capacities", metavar=("VIDEO", "ACTION", "TACTILE"))
    parser.add_argument("--steps", type=int, default=2000)
    parser.add_argument("--save-every", type=int, default=100)
    parser.add_argument("--wandb", action="store_true", help="Log optimizer-step loss and time to W&B")
    parser.add_argument("--supervision", choices=("query", "trajectory"), default="query",
                        help="Train on final query targets or all frames of each complete trajectory")
    parser.add_argument("--capacity-sampling", choices=("stage1", "fixed"),
                        help="Trajectory default: native Stage 1 random capacities; query default: fixed")
    parser.add_argument("--reference-path", action="store_true",
                        help="Replay the frozen scorer per sample and use the full executor sequence")
    args = parser.parse_args()
    if args.capacity_sampling is None:
        args.capacity_sampling = "stage1" if args.supervision == "trajectory" else "fixed"
    if args.supervision != "trajectory" and args.capacity_sampling != "fixed":
        parser.error("Stage 1 capacity sampling requires trajectory supervision")
    if (args.budgets is not None and min(args.budgets) < 0) or min(args.steps, args.save_every) < 1:
        parser.error("Expected nonnegative budgets and positive step counts")
    if not (args.stage1_checkpoint / "transformer").is_dir():
        parser.error("Stage 1 checkpoint must contain the native transformer directory")
    from n0_twam.train import Trainer, init_distributed
    from n0_twam.task_pipeline.config import load_task, modality_budgets, training_config
    rank, local_rank, world = (int(os.environ.get(key, default)) for key, default in
                               (("RANK", "0"), ("LOCAL_RANK", "0"), ("WORLD_SIZE", "1")))
    init_distributed(world, local_rank, rank)
    config = training_config(load_task(args.task_config), "ikv", world)
    if args.budgets is None:
        args.budgets = modality_budgets(config)
    config.update(rank=rank, local_rank=local_rank, world_size=world, seed=getattr(config,"seed",42),
                  resume_from=str(args.stage1_checkpoint), save_root=str(args.output), num_steps=args.steps,
                  enable_wandb=args.wandb, tactile_cfg_prob=0., save_training_state=False)
    config.kv_retention = dict(config.kv_retention, video_capacity=args.budgets[0],
                               action_capacity=args.budgets[1], tactile_capacity=args.budgets[2])
    config.ikv_train_capacity = sum(args.budgets)
    config.ikv_train_sample_capacity = args.capacity_sampling == "stage1"
    config.ikv_train_execution = "masked"
    config.ikv_train_compact_attention = False
    config.parallel_scorer_sha256 = hashlib.sha256(args.scorer.read_bytes()).hexdigest()
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "recipe.json").write_text(json.dumps(vars(args), default=str, indent=2))
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
    rows = records(args.manifest)
    if args.supervision == "trajectory":
        validate_trajectory_records(rows)
    elif any(row.get("supervision") == "trajectory" for row in rows):
        raise ValueError("Full trajectories require --supervision trajectory")
    config.stage3_supervision = args.supervision
    config.stage3_capacity_sampling = args.capacity_sampling
    config.stage3_samples = len(rows)
    config.stage3_episodes = len({row["episode_id"] for row in rows})
    trainer = Trainer(config, build_loaders=False)
    # Reproducible, independent flow-time and noise draws on each replica.
    import random
    import numpy as np
    random.seed(config.seed + rank)
    np.random.seed(config.seed + rank)
    torch.manual_seed(config.seed + rank)
    scorer, info = load_scorer(args.scorer, trainer.device)
    scorer.eval().requires_grad_(False)
    revision = info["encoder_revision"]
    del info  # The checkpoint also contains a copy of the weights.
    plans = None
    if not args.reference_path and args.capacity_sampling == "fixed":
        plans = precompute_plans(scorer, revision, args.budgets, trainer.patch_size, rows)
        del scorer
        scorer = None
        torch.cuda.empty_cache()
    run_updates(trainer, scorer, revision, rows, args.budgets, args.steps, args.save_every,
                plans=plans)
    if config.enable_wandb and rank == 0:
        trainer.wandb.finish()
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
