import json
import sys
from pathlib import Path

import pytest

from evaluations.neosim_mem.run import TASK_ARMS, main, summarize
from n0_twam.task_pipeline.config import load_task, modality_budgets, training_config


@pytest.mark.parametrize("model,prefix,task,dual,isolated", [
    ("n0-twam", "twam", "hidden_usb_slot", "", False),
    ("n0-twam", "twam", "tactile_chip_selection", "", True),
    ("lingbot-va", "lbva", "ordered_gears", "_dual", False),
])
def test_seed_range_and_manifest(tmp_path, monkeypatch, model, prefix, task, dual, isolated):
    root = tmp_path / "neosim"
    for directory in ("eval", "envs", "task_config"):
        (root / directory).mkdir(parents=True)
    task = "neosim_mem_" + task
    (root / "envs" / (task + ".py")).touch()
    (root / "task_config" / "fixture.yml").write_text("decimation: 1")
    client = root / "eval" / f"eval_{prefix}_ee{dual}_cl.py"
    client.write_text("""
import os, sys
start, end, count = (int(sys.argv[sys.argv.index(flag) + 1])
                     for flag in ('--start_seed', '--max_seed', '--total_num'))
assert end - start + 1 == count
if 'eval_twam_' in sys.argv[0]:
    assert os.environ['UNIVTAC_TAC_KEY'] == 'rgb'
if sys.argv[1].endswith('chip_selection'):
    assert start == end == int(os.environ['NEOSIM_CHIP_CREATION_SEED'])
for seed in range(start, end + 1):
    print(f'[1] Seed {seed} failed after 1s.')
print(f'Final: 0/{count} success.')
""")
    output = tmp_path / "results"
    monkeypatch.setattr(sys, "argv", ["ikv-neosim", "--neosim-root", str(root), "--model", model,
                                     "--task", task, "--task-config", "fixture", "--port", "8000",
                                     "--start-seed", "42", "--episodes", "3", "--output", str(output)])
    monkeypatch.setenv("UNIVTAC_TAC_KEY", "gel_particle")
    main()
    assert json.loads((output / "results.json").read_text())["seed_outcomes"] == dict.fromkeys(("42","43","44"), False)
    runs = json.loads((output / "manifest.json").read_text())["runs"]
    assert len(runs) == (3 if isolated else 1)
    assert all((output / run["log"]).is_file() for run in runs)


def test_substitute_seed_cannot_complete_run(tmp_path):
    log = tmp_path / "eval.log"
    log.write_text("[1] Seed 7 success after 1s.\n[2] Seed 9 failed after 1s.\nFinal: 1/2 success.")
    with pytest.raises(ValueError, match="outside"):
        summarize(log, 2, 7)


@pytest.mark.parametrize("task", sorted(TASK_ARMS))
def test_training_matches_evaluation_task(task, tmp_path, monkeypatch):
    root = Path(__file__).resolve().parents[1]
    prompts = json.loads((root / "evaluations/neosim_mem/prompts.json").read_text())
    for variable in ("TASK_SOURCE", "TASK_WORK_ROOT", "BASE_CHECKPOINT",
                     "DINO_MODEL", "TASK_REFERENCE_IMAGE"):
        monkeypatch.setenv(variable, str(tmp_path / variable))
    training = load_task(root / "examples/tasks" / f"{task}.json")
    assert training["name"] == task
    assert training["prompt"] == prompts[task]
    robot = training["robot"]
    assert robot["arms"] == TASK_ARMS[task]
    assert len(robot["cameras"]) == 1 + robot["arms"]
    assert len(robot["tactile"]) == 2 * robot["arms"]
    cfg = training_config(training, "ikv", 1, require_ready=False)
    limits = cfg.kv_retention
    assert limits["video_capacity"] == 24 * 64 * len(robot["cameras"])
    assert limits["tactile_capacity"] == 24 * 16 * len(robot["tactile"])
    assert cfg.ikv_train_capacity == sum(limits[key] for key in
                                         ("video_capacity", "action_capacity", "tactile_capacity"))
    assert modality_budgets(cfg) == [limits["video_capacity"], 512, limits["tactile_capacity"]]
