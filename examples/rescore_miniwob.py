"""Recompute MiniWoB++ full-credit rates from saved trials without starting a browser."""
import argparse
import json
from pathlib import Path

from webgnn.miniwob import ARMS, SEEDS, TASKS, summarize


def read_trials(files):
    for path in files:
        row = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(row, dict) or "steps" not in row:
            continue
        yield row


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("files", type=Path, nargs="+", help="Trial files from one experiment")
    p.add_argument("--tasks", choices=TASKS, nargs="+", default=TASKS)
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--arms", choices=ARMS, nargs="+", default=ARMS)
    a = p.parse_args()
    stats = summarize(read_trials(a.files), tasks=a.tasks, seeds=a.seeds, arms=a.arms)
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
