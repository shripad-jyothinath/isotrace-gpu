"""Run explicitly authorized, self-owned workloads and write JSONL observations."""

from __future__ import annotations

import json
import subprocess
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .telemetry import sample_gpu


@dataclass(frozen=True)
class Experiment:
    name: str
    mode: str
    command: list[str]
    repetitions: int
    warmups: int = 1

    @classmethod
    def from_mapping(cls, value: dict[str, Any]) -> "Experiment":
        command = value.get("command")
        if not isinstance(command, list) or not command or not all(isinstance(item, str) for item in command):
            raise ValueError("experiment.command must be a non-empty list of strings")
        repetitions = value.get("repetitions", 5)
        warmups = value.get("warmups", 1)
        if not isinstance(repetitions, int) or repetitions < 1 or not isinstance(warmups, int) or warmups < 0:
            raise ValueError("repetitions must be >= 1 and warmups must be >= 0")
        return cls(name=str(value.get("name", "unnamed")), mode=str(value.get("mode", "unspecified")), command=command, repetitions=repetitions, warmups=warmups)


def load_experiment(path: Path) -> Experiment:
    """Load an experiment from JSON to keep the base installation dependency-free."""
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON experiment file: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError("experiment file must contain a JSON object")
    return Experiment.from_mapping(value)


def _run_once(experiment: Experiment, iteration: int, warmup: bool) -> dict[str, object]:
    before = sample_gpu()
    started = time.perf_counter()
    completed = subprocess.run(experiment.command, capture_output=True, text=True, timeout=600, check=False)
    elapsed_ms = (time.perf_counter() - started) * 1000
    after = sample_gpu()
    return {
        "experiment": experiment.name,
        "mode": experiment.mode,
        "iteration": iteration,
        "warmup": warmup,
        "command": experiment.command,
        "elapsed_ms": round(elapsed_ms, 3),
        "return_code": completed.returncode,
        "stdout_tail": completed.stdout[-1000:],
        "stderr_tail": completed.stderr[-1000:],
        "telemetry_before": before,
        "telemetry_after": after,
    }


def run_experiment(experiment: Experiment, output_path: Path) -> list[dict[str, object]]:
    """Execute an experiment and append machine-readable observations to JSONL."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    for iteration in range(experiment.warmups):
        _run_once(experiment, iteration, warmup=True)
    for iteration in range(experiment.repetitions):
        record = _run_once(experiment, iteration, warmup=False)
        records.append(record)
    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    return records
