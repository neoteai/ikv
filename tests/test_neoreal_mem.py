import sqlite3

import pytest

from evaluations.neoreal_mem.run import TASKS, TRIALS, initialize, record, summarize


def test_complete_five_task_protocol():
    with sqlite3.connect(":memory:") as db:
        initialize(db, "policy@revision")
        for task in TASKS:
            for trial in range(1, TRIALS + 1):
                record(db, task, trial, str(trial), trial % 2 == 0)
        assert summarize(db)["mean_sr_percent"] == 50


def test_trial_identity_and_incomplete_run():
    with sqlite3.connect(":memory:") as db:
        initialize(db, "first")
        record(db, "case", 1, "A", False)
        assert summarize(db)["mean_sr_percent"] is None
        with pytest.raises(sqlite3.IntegrityError):
            record(db, "case", 1, "B", True)
        with pytest.raises(ValueError):
            initialize(db, "second")
