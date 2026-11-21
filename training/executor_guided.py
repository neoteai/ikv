"""Stage 3: executor FM loss conditioned on a frozen parallel scorer."""
import torch

from training.parallel_scorer.archive import patch_logits, replay_history, commit_frame
from training.parallel_scorer.train_rl import native_domain, native_scores, partition_observation_slots, target_history
from training.qwen_scorer.grpo.fm import executor_query_loss


@torch.no_grad()
def select_native_history(scorer, packet, index, modes, budgets, execution=None):
    if scorer.training or any(parameter.requires_grad for parameter in scorer.parameters()):
        raise ValueError("Stage 3 requires a frozen scorer in evaluation mode")
    history, fixed, quotas = partition_observation_slots(packet, index, modes,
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


def guided_loss(trainer, executor, scorer, packet, record, prepared, budgets):
    if not executor.training:
        raise ValueError("Stage 3 requires an executor in training mode")
    index, modes, maps = native_domain(packet, record, prepared, trainer.patch_size)
    execution = []
    selected, retained = select_native_history(scorer, packet, index, modes, budgets, execution)
    prepared["ikv_training"]["archive_execution"] = execution
    prepared["ikv_training"]["query_retained"] = retained
    _, _, quotas = partition_observation_slots(packet, index, modes, [budgets[0], budgets[2]])
    prepared["ikv_training"]["target_history"] = target_history(
        retained, modes, quotas, record, lambda ids, t: patch_logits(scorer, packet, index[ids], t))
    video, tactile = native_scores(selected, maps)
    losses, _ = executor_query_loss(trainer, executor, prepared, video, budgets,
                                    tactile if len(tactile) else None)
    if not losses["total_loss"].requires_grad:
        raise RuntimeError("Executor flow-matching loss has no gradient")
    return losses


def run_updates(trainer, scorer, revision, rows, budgets, steps, save_every):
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
        for _ in range(accumulation):
            try:
                index = next(stream)
            except StopIteration:
                epoch += 1
                sampler.set_epoch(epoch)
                stream = iter(sampler)
                index = next(stream)
            record = rows[index]
            packet = load_record(record, revision)
            raw = torch.load(record["n0_batch"], map_location="cpu", weights_only=True)
            prepared = trainer._prepare_input_dict(trainer.convert_input_format(raw))
            prepared["chunk_size"] = 1
            prepared["window_size"] = 2 * prepared["latent_dict"]["targets"].shape[2] + 2
            prepared["ikv_training"].update(execution="masked", compact_attention=False,
                                            sample_capacity=False)
            prepared["ikv_training"].pop("history_cache_key", None)
            losses = guided_loss(trainer, trainer.transformer, scorer, packet, record, prepared, budgets)
            losses["total_loss"].backward()
        torch.nn.utils.clip_grad_norm_(trainer.transformer.parameters(), 2., error_if_nonfinite=True)
        trainer.optimizer.step()
        trainer.lr_scheduler.step()
        trainer.optimizer.zero_grad(set_to_none=True)
        trainer.step += 1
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
    args = parser.parse_args()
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
                  enable_wandb=False, tactile_cfg_prob=0., save_training_state=False)
    config.kv_retention = dict(config.kv_retention, video_capacity=args.budgets[0],
                               action_capacity=args.budgets[1], tactile_capacity=args.budgets[2])
    config.ikv_train_capacity = sum(args.budgets)
    config.ikv_train_sample_capacity = False
    config.ikv_train_execution = "masked"
    config.ikv_train_compact_attention = False
    config.parallel_scorer_sha256 = hashlib.sha256(args.scorer.read_bytes()).hexdigest()
    if rank == 0:
        args.output.mkdir(parents=True, exist_ok=False)
        (args.output / "recipe.json").write_text(json.dumps(vars(args), default=str, indent=2))
    if torch.distributed.is_initialized():
        torch.distributed.barrier()
    trainer = Trainer(config, build_loaders=False)
    # Reproducible, independent flow-time and noise draws on each replica.
    import random
    import numpy as np
    random.seed(config.seed + rank)
    np.random.seed(config.seed + rank)
    torch.manual_seed(config.seed + rank)
    scorer, info = load_scorer(args.scorer, trainer.device)
    scorer.eval().requires_grad_(False)
    run_updates(trainer, scorer, info["encoder_revision"], records(args.manifest),
                args.budgets, args.steps, args.save_every)


if __name__ == "__main__":
    main()
