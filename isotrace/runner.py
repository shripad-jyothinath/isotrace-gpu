"""Run authorized workloads and write reproducible JSONL observations."""

from __future__ import annotations

import json
import os
import platform
import random
import subprocess
import tempfile
import time
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, BinaryIO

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
    seed: int = 0
    timeout_seconds: int = 600

    @classmethod
    def from_mapping(cls, value: dict[str, Any]) -> "Experiment":
        command = value.get("command")
        if not isinstance(command, list) or not command or not all(isinstance(item, str) for item in command):
            raise ValueError("experiment.command must be a non-empty list of strings")
        repetitions, warmups = value.get("repetitions", 5), value.get("warmups", 1)
        if not isinstance(repetitions, int) or repetitions < 1 or not isinstance(warmups, int) or warmups < 0:
            raise ValueError("repetitions must be >= 1 and warmups must be >= 0")
        contender = value.get("contender")
        if contender is not None and (not isinstance(contender, list) or not contender or not all(isinstance(item, str) for item in contender)):
            raise ValueError("experiment.contender must be a non-empty list of strings")
        interval = value.get("sampling_interval_ms", 100)
        seed, timeout = value.get("seed", 0), value.get("timeout_seconds", 600)
        if not isinstance(interval, int) or interval < 20:
            raise ValueError("sampling_interval_ms must be an integer >= 20")
        if not isinstance(seed, int) or not isinstance(timeout, int) or timeout < 1:
            raise ValueError("seed must be an integer and timeout_seconds must be >= 1")
        return cls(str(value.get("name", "unnamed")), str(value.get("mode", "researcher-reported")), command, repetitions, warmups, contender, interval, seed, timeout)


def load_experiment(path: Path) -> Experiment:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON experiment file: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError("experiment file must contain a JSON object")
    return Experiment.from_mapping(value)


def _environment() -> dict[str, object]:
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


def _tail(handle: BinaryIO, limit: int = 1000) -> str:
    handle.seek(0, os.SEEK_END)
    size = handle.tell()
    handle.seek(max(0, size - limit))
    return handle.read(limit).decode("utf-8", errors="replace")


def _run_single(experiment: Experiment, iteration: int, warmup: bool, pair_id: str) -> dict[str, object]:
    before = sample_gpu()
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    try:
        completed = subprocess.run(experiment.command, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=experiment.timeout_seconds, check=False)
        elapsed = (time.perf_counter() - started) * 1000
        return_code, timed_out = completed.returncode, False
        stdout, stderr = completed.stdout[-1000:].decode(errors="replace"), completed.stderr[-1000:].decode(errors="replace")
    except subprocess.TimeoutExpired as exc:
        elapsed = (time.perf_counter() - started) * 1000
        return_code, timed_out = 124, True
        stdout = (exc.stdout or b"")[-1000:].decode(errors="replace") if isinstance(exc.stdout, bytes) else str(exc.stdout or "")[-1000:]
        stderr = (exc.stderr or b"")[-1000:].decode(errors="replace") if isinstance(exc.stderr, bytes) else str(exc.stderr or "")[-1000:]
    except OSError as exc:
        elapsed, return_code, timed_out = (time.perf_counter() - started) * 1000, 127, False
        stdout, stderr = "", str(exc)
    return {
        "schema_version": 1, "run_id": str(uuid.uuid4()), "pair_id": pair_id,
        "experiment": experiment.name, "mode": experiment.mode, "condition": "baseline",
        "iteration": iteration, "warmup": warmup, "condition_order": "baseline-first",
        "command": experiment.command, "started_at_utc": started_at,
        "elapsed_ms": round(elapsed, 3), "return_code": return_code, "timed_out": timed_out,
        "stdout_tail": stdout, "stderr_tail": stderr,
        "telemetry_before": before, "telemetry_after": sample_gpu(), "telemetry_samples": [],
        "telemetry_backend": "snapshot-nvidia-smi", "environment": _environment(),
        "isolation_mode_verified": False,
    }


def _run_concurrent(experiment: Experiment, iteration: int, warmup: bool, pair_id: str, order: str) -> dict[str, object]:
    assert experiment.contender is not None
    sampler = GpuSampler(experiment.sampling_interval_ms / 1000)
    with tempfile.TemporaryFile() as victim_out, tempfile.TemporaryFile() as victim_err, tempfile.TemporaryFile() as contender_out, tempfile.TemporaryFile() as contender_err:
        victim = contender = None
        try:
            sampler.start()
            first_command, second_command = (experiment.contender, experiment.command) if order == "contender-first" else (experiment.command, experiment.contender)
            first_start = time.perf_counter()
            first_utc = datetime.now(timezone.utc).isoformat()
            first_proc = subprocess.Popen(first_command, stdout=contender_out if first_command is experiment.contender else victim_out, stderr=contender_err if first_command is experiment.contender else victim_err)
            if first_command is experiment.contender:
                contender, contender_started, contender_started_utc = first_proc, first_start, first_utc
            else:
                victim, victim_started, victim_started_utc = first_proc, first_start, first_utc
            second_start = time.perf_counter()
            second_utc = datetime.now(timezone.utc).isoformat()
            second_proc = subprocess.Popen(second_command, stdout=contender_out if second_command is experiment.contender else victim_out, stderr=contender_err if second_command is experiment.contender else victim_err)
            if second_command is experiment.contender:
                contender, contender_started, contender_started_utc = second_proc, second_start, second_utc
            else:
                victim, victim_started, victim_started_utc = second_proc, second_start, second_utc
            victim_code = victim.wait(timeout=experiment.timeout_seconds)
            victim_ended = time.perf_counter()
            victim_elapsed = (victim_ended - victim_started) * 1000
            contender_code = contender.wait(timeout=experiment.timeout_seconds)
            contender_ended = time.perf_counter()
            contender_elapsed = (contender_ended - contender_started) * 1000
            timed_out = False
        except (OSError, subprocess.TimeoutExpired) as exc:
            for process in (victim, contender):
                if process is not None and process.poll() is None:
                    process.kill()
                    process.wait()
            victim_code = victim.returncode if victim else 127
            contender_code = contender.returncode if contender else 127
            victim_started = locals().get("victim_started", time.perf_counter())
            contender_started = locals().get("contender_started", time.perf_counter())
            victim_ended = contender_ended = time.perf_counter()
            victim_elapsed = max(0.0, (victim_ended - victim_started) * 1000)
            contender_elapsed = max(0.0, (contender_ended - contender_started) * 1000)
            timed_out = isinstance(exc, subprocess.TimeoutExpired)
            error = str(exc)
        finally:
            sampler.stop()
        return {
            "schema_version": 1, "run_id": str(uuid.uuid4()), "pair_id": pair_id,
            "experiment": experiment.name, "mode": experiment.mode, "condition": "concurrent",
            "iteration": iteration, "warmup": warmup, "condition_order": order,
            "command": experiment.command, "contender_command": experiment.contender,
            "victim_started_at_utc": locals().get("victim_started_utc"),
            "contender_started_at_utc": locals().get("contender_started_utc"),
            "victim_window_monotonic_ms": [round(victim_started * 1000, 3), round(victim_ended * 1000, 3)],
            "contender_window_monotonic_ms": [round(contender_started * 1000, 3), round(contender_ended * 1000, 3)],
            "overlap_ms": round(max(0.0, min(victim_ended, contender_ended) - max(victim_started, contender_started)) * 1000, 3),
            "elapsed_ms": round(victim_elapsed, 3), "return_code": victim_code,
            "contender_elapsed_ms": round(contender_elapsed, 3), "contender_return_code": contender_code,
            "timed_out": timed_out, "error": locals().get("error"),
            "stdout_tail": _tail(victim_out), "stderr_tail": _tail(victim_err),
            "contender_stdout_tail": _tail(contender_out), "contender_stderr_tail": _tail(contender_err),
            "telemetry_samples": sampler.samples, "telemetry_backend": sampler.backend,
            "sampling_interval_ms": experiment.sampling_interval_ms, "environment": _environment(),
            "isolation_mode_verified": False,
        }


def run_experiment(experiment: Experiment, output_path: Path) -> list[dict[str, object]]:
    """Run paired conditions in seeded randomized order and write JSONL."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []
    rng = random.Random(experiment.seed)
    for iteration in range(experiment.warmups + experiment.repetitions):
        warmup = iteration < experiment.warmups
        index = iteration if warmup else iteration - experiment.warmups
        pair_id = str(uuid.uuid4())
        if experiment.contender:
            order = rng.choice(["baseline-first", "concurrent-first"])
            conditions = ["baseline", "concurrent"]
            if order == "concurrent-first":
                conditions.reverse()
            for condition in conditions:
                row = _run_single(experiment, index, warmup, pair_id) if condition == "baseline" else _run_concurrent(experiment, index, warmup, pair_id, rng.choice(["victim-first", "contender-first"]))
                row["condition_order"] = order
                if not warmup:
                    records.append(row)
        else:
            row = _run_single(experiment, index, warmup, pair_id)
            if not warmup:
                records.append(row)
    with output_path.open("w", encoding="utf-8") as handle:
        for record in records:
            handle.write(json.dumps(record, sort_keys=True) + "\n")
    return records
