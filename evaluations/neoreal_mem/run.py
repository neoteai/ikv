"""Operator-scored NeoReal-mem trials, one database per policy and revision."""

import argparse
import json
import sqlite3
from pathlib import Path

TRIALS = 30
TASKS = {
    "weight": "Lift the three boxes, then arrange them from lightest to heaviest.",
    "slot": "Move each board two slots in the prescribed direction, preserving order and spacing.",
    "tube": "Sort all tubes into their designated groups by whether each tube has a cap.",
    "case": "Add an eraser to the case with two pens and two pens to the case with an eraser.",
    "oden": "Serve the prescribed skewer sequence without omissions, repeats or substitutions.",
}


def initialize(db, policy):
    db.execute("CREATE TABLE IF NOT EXISTS run (id INTEGER PRIMARY KEY CHECK(id=1), policy TEXT NOT NULL)")
    db.execute("INSERT OR IGNORE INTO run VALUES (1, ?)", (policy,))
    if db.execute("SELECT policy FROM run").fetchone()[0] != policy:
        raise ValueError("Use a separate database for each policy and revision")
    db.execute("""CREATE TABLE IF NOT EXISTS trials (
        task TEXT NOT NULL, trial INTEGER NOT NULL, initial_state TEXT NOT NULL,
        success INTEGER NOT NULL CHECK(success IN (0, 1)), PRIMARY KEY(task, trial))""")


def record(db, task, trial, initial_state, success):
    if task not in TASKS or not 1 <= trial <= TRIALS or not initial_state.strip():
        raise ValueError("Expected a supported task, trial 1–30 and initial-state identifier")
    db.execute("INSERT INTO trials VALUES (?, ?, ?, ?)", (task, trial, initial_state, success))


def summarize(db):
    tasks = {}
    for task in TASKS:
        count, wins = db.execute(
            "SELECT COUNT(*), COALESCE(SUM(success), 0) FROM trials WHERE task=?", (task,)
        ).fetchone()
        tasks[task] = dict(trials=count, successes=wins,
                           sr_percent=100 * wins / count if count == TRIALS else None)
    complete = all(row["trials"] == TRIALS for row in tasks.values())
    return dict(tasks=tasks, complete=complete,
                mean_sr_percent=sum(row["sr_percent"] for row in tasks.values()) / len(tasks)
                if complete else None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--database", required=True, type=Path)
    parser.add_argument("--policy", required=True, help="Policy ID including checkpoint revisions")
    commands = parser.add_subparsers(dest="command", required=True)
    trial = commands.add_parser("trial", help="Start an operator-supervised physical trial")
    trial.add_argument("task", choices=TASKS)
    trial.add_argument("number", type=int, choices=range(1, TRIALS + 1), metavar="1..30")
    trial.add_argument("--initial-state", required=True)
    commands.add_parser("summary")
    args = parser.parse_args()
    args.database.parent.mkdir(parents=True, exist_ok=True)
    with sqlite3.connect(args.database) as db:
        try:
            initialize(db, args.policy)
            db.commit()
            if args.command == "trial":
                if db.execute("SELECT 1 FROM trials WHERE task=? AND trial=?",
                              (args.task, args.number)).fetchone():
                    parser.error("Trial already recorded")
                print(TASKS[args.task])
                print("Reset the physical scene and policy memory. Run one closed-loop episode.")
                answer = input("Observed outcome [success/failure]: ").strip().lower()
                if answer not in {"success", "failure"}:
                    parser.error("Expected success or failure")
                record(db, args.task, args.number, args.initial_state, answer == "success")
            print(json.dumps(summarize(db), indent=2))
        except (ValueError, sqlite3.IntegrityError) as error:
            parser.error(str(error))


if __name__ == "__main__":
    main()
