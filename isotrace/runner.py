"""Run explicitly authorized, self-owned workloads and write JSONL observations."""

from __future__ import annotations

import json
import subprocess
import time
from contextlib import suppress
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .telemetry import GpuSampler, sample_gpu


@dataclass(frozen=True)
class Experiment:
    name: str
    mode: str
    command: list[str]
    repetitions: int
    warmups: int = 1
    contender: list[str] | None = None
    sampling_interval_ms: int = 100

    @classmethod
    def from_mapping(cls, value: dict[str, Any]) -> "Experiment":
        command = value.get("command")
        if not isinstance(command, list) or not command or not all(isinstance(item, str) for item in command):
            raise ValueError("experiment.command must be a non-empty list of strings")
        repetitions = value.get("repetitions", 5)
        warmups = value.get("warmups", 1)
        if not isinstance(repetitions, int) or repetitions < 1 or not isinstance(warmups, int) or warmups < 0:
            raise ValueError("repetitions must be >= 1 and warmups must be >= 0")
        contender = value.get("contender")
        if contender is not None and (not isinstance(contender, list) or not contender or not all(isinstance(item, str) for item in contender)):
            raise ValueError("experiment.contender must be a non-empty list of strings")
        interval = value.get("sampling_interval_ms", 100)
        if not isinstance(interval, int) or interval < 20:
            raise ValueError("sampling_interval_ms must be an integer >= 20")
        return cls(name=str(value.get("name", "unnamed")), mode=str(value.get("mode", "researcher-reported")), command=command, repetitions=repetitions, warmups=warmups, contender=contender, sampling_interval_ms=interval)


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
        "condition": "baseline",
        "iteration": iteration,
        "warmup": warmup,
        "command": experiment.command,
        "elapsed_ms": round(elapsed_ms, 3),
        "return_code": completed.returncode,
        "stdout_tail": completed.stdout[-1000:],
        "stderr_tail": completed.stderr[-1000:],
        "telemetry_before": before,
        "telemetry_after": after,
        "telemetry_samples": [],
        "telemetry_backend": "snapshot-nvidia-smi",
    }


def _run_concurrent(experiment: Experiment, iteration: int, warmup: bool) -> dict[str, object]:
    """Run both researcher-supplied commands concurrently and time the victim."""
    assert experiment.contender is not None
    sampler = GpuSampler(experiment.sampling_interval_ms / 1000)
    victim = contender = None
    started = time.perf_counter()
    contender_started = started
    try:
        sampler.start()
        contender = subprocess.Popen(experiment.contender, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        contender_started = time.perf_counter()
        victim = subprocess.Popen(experiment.command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True)
        victim_out, victim_err = victim.communicate(timeout=600)
        victim_elapsed_ms = (time.perf_counter() - started) * 1000
        contender_out, contender_err = contender.communicate(timeout=600)
        contender_elapsed_ms = (time.perf_counter() - contender_started) * 1000
    except (OSError, subprocess.TimeoutExpired) as exc:
        for process in (victim, contender):
            if process is not None and process.poll() is None:
                process.kill()
                with suppress(subprocess.TimeoutExpired):
                    process.communicate(timeout=5)
        raise RuntimeError(f"co-run failed: {exc}") from exc
    finally:
        sampler.stop()
    return {
        "experiment": experiment.name,
        "mode": experiment.mode,
        "condition": "concurrent",
        "iteration": iteration,
        "warmup": warmup,
        "victim_command": experiment.command,
        "contender_command": experiment.contender,
        "elapsed_ms": round(victim_elapsed_ms, 3),
        "return_code": victim.returncode,
        "contender_elapsed_ms": round(contender_elapsed_ms, 3),
        "contender_return_code": contender.returncode,
        "stdout_tail": victim_out[-1000:],
        "stderr_tail": victim_err[-1000:],
        "contender_stdout_tail": contender_out[-1000:],
        "contender_stderr_tail": contender_err[-1000:],
        "telemetry_samples": sampler.samples,
        "telemetry_backend": sampler.backend,
        "sampling_interval_ms": experiment.sampling_interval_ms,
        "isolation_mode_verified": False,
    }


def run_experiment(experiment: Experiment, output_path: Path) -> list[dict[str, object]]:
    """Execute an experiment and append machine-readable observations to JSONL."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    for iteration in range(experiment.warmups):
        if experiment.contender:
            _run_once(experiment, iteration, warmup=True)
            _run_concurrent(experiment, iteration, warmup=True)
        else:
            _run_once(experiment, iteration, warmup=True)
    for iteration in range(experiment.repetitions):
        if experiment.contender:
            records.append(_run_once(experiment, iteration, warmup=False))
            records.append(_run_concurrent(experiment, iteration, warmup=False))
        else:
            records.append(_run_once(experiment, iteration, warmup=False))
    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    return records
