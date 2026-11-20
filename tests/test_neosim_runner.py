import json
import sys

import pytest

from evaluations.neosim_mem.run import main, summarize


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
