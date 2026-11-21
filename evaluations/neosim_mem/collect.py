"""Collect successful NeoSim-MEM expert demonstrations in a patched NeoSim checkout."""
import argparse
from pathlib import Path
import subprocess
import sys

TASKS = (
    "neosim_mem_hidden_usb_slot",
    "neosim_mem_tactile_chip_selection",
    "neosim_mem_ordered_gears",
    "neosim_mem_symbol_to_slot",
    "neosim_mem_arx5_multi_cup_handover",
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--neosim-root", type=Path, required=True)
    parser.add_argument("--task", required=True, choices=TASKS)
    parser.add_argument("--episodes", type=int, required=True)
    parser.add_argument("--start-seed", type=int, required=True)
    parser.add_argument("--max-seed", type=int, required=True)
    args = parser.parse_args()
    if not 0 < args.episodes <= args.max_seed - args.start_seed + 1 or args.start_seed < 0:
        parser.error("Specify enough nonnegative seeds for the requested successes.")
    root = args.neosim_root.resolve()
    cup = args.task == "neosim_mem_arx5_multi_cup_handover"
    profile = "neosim_mem_arx5_collect" if cup else "neosim_mem_collect"
    required = ["scripts/collect_data.py", f"envs/{args.task}.py", f"task_config/{profile}.yml"]
    if cup:
        required.extend(["assets/robots/arx5/X5_gsmini.usd", "assets/embodiments/arx5/curobo.yml"])
    for relative in required:
        if not (root / relative).is_file():
            parser.error(f"Missing NeoSim prerequisite: {root / relative}")
    subprocess.run([
        sys.executable, "scripts/collect_data.py", args.task, profile,
        "--episode_num", str(args.episodes), "--start_seed", str(args.start_seed),
        "--max_seed", str(args.max_seed),
    ], cwd=root, check=True)


if __name__ == "__main__":
    main()
