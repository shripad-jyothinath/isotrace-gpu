"""Command-line interface for safe, reproducible isolation measurements."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from .report import load_records, paired_slowdown, summarize
from .runner import load_experiment, run_experiment


def main() -> None:
    parser = argparse.ArgumentParser(description="Defensive GPU isolation-regression measurements.")
    subparsers = parser.add_subparsers(dest="action", required=True)
    run_parser = subparsers.add_parser("run", help="run a JSON experiment on authorized hardware")
    run_parser.add_argument("experiment", type=Path)
    run_parser.add_argument("--output", type=Path, default=Path("results.jsonl"))
    summary_parser = subparsers.add_parser("summary", help="summarize JSONL results")
    summary_parser.add_argument("results", type=Path)
    arguments = parser.parse_args()
    if arguments.action == "run":
        experiment = load_experiment(arguments.experiment)
        records = run_experiment(experiment, arguments.output)
        print(json.dumps({"written": str(arguments.output), "observations": len(records)}, indent=2))
    else:
        records = load_records(arguments.results)
        print(json.dumps({"conditions": summarize(records), "paired_slowdown": paired_slowdown(records)}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
