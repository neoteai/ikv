"""Run a NeoSim-MEM closed-loop client in the active simulator environment."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
import sys


TASK_ARMS = {
    "neosim_mem_hidden_usb_slot": 1,
    "neosim_mem_symbol_to_slot": 1,
    "neosim_mem_ordered_gears": 2,
    "neosim_mem_tactile_chip_selection": 1,
    "neosim_mem_arx5_multi_cup_handover": 2,
}


def summarize(log_path, expected, start_seed):
    episode = re.compile(r"\[\s*\d+\s*\] Seed (\d+) (success|failed) after ")
    final = re.compile(r"Final(?: Result)?: (\d+)/(\d+)(?:\([\d.]+%\))? success\.")
    outcomes, totals = {}, []
    with log_path.open(errors="replace") as lines:
        for line in lines:
            match = episode.search(line)
            if match:
                seed = int(match[1])
                if seed < start_seed:
                    raise ValueError(f"Seed {seed} precedes requested evaluation range")
                if seed in outcomes:
                    raise ValueError(f"Duplicate evaluated seed: {seed}")
                outcomes[seed] = match[2] == "success"
            match = final.search(line)
            if match:
                totals.append((int(match[1]), int(match[2])))
    successes = sum(outcomes.values())
    if len(outcomes) != expected or totals != [(successes, expected)]:
        raise ValueError("Episode records and final totals do not match requested run")
    return dict(successes=successes, episodes=expected, success_rate=successes/expected,
                seed_outcomes=outcomes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--neosim-root", required=True, type=Path)
    parser.add_argument("--model", choices=("n0-twam", "lingbot-va"), required=True)
    parser.add_argument("--arms", type=int, choices=(1, 2), help="Defaults to the task embodiment")
    parser.add_argument("--task", choices=TASK_ARMS, required=True)
    parser.add_argument("--task-config", required=True)
    parser.add_argument("--prompt", help="Override the task instruction")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, required=True)
    parser.add_argument("--start-seed", type=int, required=True)
    parser.add_argument("--episodes", type=int, default=100, help="Paper protocol: 100 per task")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.episodes < 1 or args.start_seed < 0 or not 0 < args.port < 65536:
        parser.error("Expected positive episode count, nonnegative seed and valid port")
    if args.prompt is None:
        args.prompt = json.loads(Path(__file__).with_name("prompts.json").read_text())[args.task]
    prefix = {"n0-twam": "twam", "lingbot-va": "lbva"}[args.model]
    if args.arms is not None and args.arms != TASK_ARMS[args.task]:
        parser.error(f"{args.task} requires {TASK_ARMS[args.task]} arm(s)")
    args.arms = TASK_ARMS[args.task]
    suffix = "_dual" if args.arms == 2 else ""
    root = args.neosim_root.resolve()
    client = root / "eval" / f"eval_{prefix}_ee{suffix}_cl.py"
    task_source = root / "envs" / (args.task + ".py")
    if not task_source.is_file():
        parser.error(f"Missing NeoSim-MEM task implementation: {task_source}")
    digest = hashlib.sha256(client.read_bytes()).hexdigest()
    command = [sys.executable, str(client), args.task, args.task_config,
               "--prompt", args.prompt, "--server_host", args.host, "--server_port",
               str(args.port), "--start_seed", str(args.start_seed), "--total_num", str(args.episodes)]
    args.output.mkdir(parents=True, exist_ok=False)
    manifest = dict(model=args.model, arms=args.arms, task=args.task, start_seed=args.start_seed, episodes=args.episodes,
                    task_sha256=hashlib.sha256(task_source.read_bytes()).hexdigest(),
                    client_sha256=digest, command=command)
    (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2))
    if args.task == "neosim_mem_tactile_chip_selection":
        outcomes = {}
        for seed in range(args.start_seed, args.start_seed + args.episodes):
            episode_command = command.copy()
            episode_command[-3] = str(seed)
            episode_command[-1] = "1"
            log_path = args.output / f"seed-{seed}.log"
            with log_path.open("w") as log:
                subprocess.run(episode_command, cwd=root, stdout=log, stderr=subprocess.STDOUT,
                               env={**os.environ, "NEOSIM_CHIP_CREATION_SEED": str(seed)}, check=True)
            record = summarize(log_path, 1, seed)["seed_outcomes"]
            if seed not in record:
                raise ValueError(f"Expected chip episode for seed {seed}")
            outcomes.update(record)
        successes = sum(outcomes.values())
        summary = dict(successes=successes, episodes=args.episodes,
                       success_rate=successes / args.episodes, seed_outcomes=outcomes)
    else:
        with (args.output / "evaluation.log").open("w") as log:
            subprocess.run(command, cwd=root, stdout=log, stderr=subprocess.STDOUT, check=True)
        summary = summarize(args.output / "evaluation.log", args.episodes, args.start_seed)
    (args.output / "results.json").write_text(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
