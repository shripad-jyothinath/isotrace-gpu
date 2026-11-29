"""Run authorized workloads and write reproducible JSONL observations."""

from __future__ import annotations

import json
import math
import os
import platform
import random
import signal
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
    requires_gpu: bool = False
    telemetry_device_index: int = 0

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
        requires_gpu = value.get("requires_gpu", False)
        telemetry_device_index = value.get("telemetry_device_index", 0)
        if not isinstance(interval, int) or interval < 20:
            raise ValueError("sampling_interval_ms must be an integer >= 20")
        if not isinstance(seed, int) or not isinstance(timeout, int) or timeout < 1:
            raise ValueError("seed must be an integer and timeout_seconds must be >= 1")
        if not isinstance(requires_gpu, bool):
            raise ValueError("requires_gpu must be a boolean")
        if not isinstance(telemetry_device_index, int) or telemetry_device_index < 0:
            raise ValueError("telemetry_device_index must be a non-negative integer")
        return cls(str(value.get("name", "unnamed")), str(value.get("mode", "researcher-reported")), command, repetitions, warmups, contender, interval, seed, timeout, requires_gpu, telemetry_device_index)


def load_experiment(path: Path) -> Experiment:
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except json.JSONDecodeError as exc:
        raise ValueError(f"invalid JSON experiment file: {path}") from exc
    if not isinstance(value, dict):
        raise ValueError("experiment file must contain a JSON object")
    return Experiment.from_mapping(value)


def _environment() -> dict[str, object]:
    try:
        cpu_affinity = sorted(os.sched_getaffinity(0))
    except (AttributeError, OSError):
        cpu_affinity = None
    return {
        "platform": platform.platform(),
        "python": platform.python_version(),
        "cpu_count": os.cpu_count(),
        "cpu_affinity": cpu_affinity,
        "cuda_visible_devices": os.environ.get("CUDA_VISIBLE_DEVICES"),
    }


def _tail(handle: BinaryIO, limit: int = 1000) -> str:
    handle.seek(0, os.SEEK_END)
    size = handle.tell()
    handle.seek(max(0, size - limit))
    return handle.read(limit).decode("utf-8", errors="replace")


def _stop_process(process: subprocess.Popen[bytes]) -> bool:
    if process.poll() is not None:
        return True
    try:
        os.killpg(process.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass
    except PermissionError:
        try:
            process.kill()
        except ProcessLookupError:
            pass
    try:
        process.wait(timeout=5)
        return True
    except subprocess.TimeoutExpired:
        return False


def _poll_until_exit(process: subprocess.Popen[bytes], started: float, timeout_seconds: int) -> tuple[int, float, bool, bool]:
    """Poll at the shared cadence used by baseline and co-run measurements."""
    deadline = started + timeout_seconds
    while True:
        return_code = process.poll()
        observed = time.perf_counter()
        if return_code is not None:
            return return_code, observed, False, True
        if observed >= deadline:
            stopped = _stop_process(process)
            return 124, time.perf_counter(), True, stopped
        time.sleep(0.005)


def _workload_metrics_file(handle: BinaryIO) -> dict[str, object]:
    """Find a metrics JSON line anywhere in the temporary output without loading it all."""
    handle.seek(0)
    found: dict[str, object] = {}
    while True:
        line = handle.readline(65536)
        if not line:
            break
        if len(line) >= 65536 and not line.endswith(b"\n"):
            while line and not line.endswith(b"\n"):
                line = handle.readline(65536)
            continue
        try:
            payload = json.loads(line.decode("utf-8"))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        metrics = payload.get("isotrace") if isinstance(payload, dict) else None
        if isinstance(metrics, dict):
            allowed = (
                "work_units", "work_units_kind", "work_elapsed_ms", "throughput",
                "device", "execution_backend", "cpu_affinity", "work_started_monotonic_ms", "work_ended_monotonic_ms",
            )
            found = {key: metrics[key] for key in allowed if key in metrics}
    return found


def _metric_window(metrics: dict[str, object]) -> list[float] | None:
    start, end = metrics.get("work_started_monotonic_ms"), metrics.get("work_ended_monotonic_ms")
    if (isinstance(start, (int, float)) and isinstance(end, (int, float))
            and math.isfinite(float(start)) and math.isfinite(float(end)) and end > start):
        return [float(start), float(end)]
    return None


def _work_coverage(victim: dict[str, object], contender: dict[str, object]) -> float | None:
    victim_window, contender_window = _metric_window(victim), _metric_window(contender)
    if victim_window is None or contender_window is None:
        return None
    duration = victim_window[1] - victim_window[0]
    overlap = max(0.0, min(victim_window[1], contender_window[1]) - max(victim_window[0], contender_window[0]))
    return overlap / duration


def _run_single(experiment: Experiment, iteration: int, warmup: bool, pair_id: str) -> dict[str, object]:
    before = sample_gpu(experiment.telemetry_device_index)
    started_at = datetime.now(timezone.utc).isoformat()
    started = time.perf_counter()
    timed_out = False
    with tempfile.TemporaryFile() as out_file, tempfile.TemporaryFile() as err_file:
        try:
            process = subprocess.Popen(experiment.command, stdout=out_file, stderr=err_file, start_new_session=True)
            return_code, ended, timed_out, cleanup_succeeded = _poll_until_exit(process, started, experiment.timeout_seconds)
            stdout, stderr = _tail(out_file), _tail(err_file)
            metrics = _workload_metrics_file(out_file)
        except (OSError, ValueError) as exc:
            elapsed, return_code = (time.perf_counter() - started) * 1000, 127
            stdout, stderr = "", str(exc)
            metrics = {}
        else:
            elapsed = (ended - started) * 1000
    return {
        "schema_version": 1, "run_id": str(uuid.uuid4()), "pair_id": pair_id,
        "experiment": experiment.name, "mode": experiment.mode, "condition": "baseline",
        "iteration": iteration, "warmup": warmup, "condition_order": "baseline-first",
        "command": experiment.command, "started_at_utc": started_at,
        "contender_command": experiment.contender,
        "telemetry_device_index": experiment.telemetry_device_index,
        "elapsed_ms": round(elapsed, 3), "return_code": return_code, "timed_out": timed_out,
        "seed": experiment.seed, "requires_gpu": experiment.requires_gpu,
        "cleanup_succeeded": locals().get("cleanup_succeeded", True), **metrics,
        "stdout_tail": stdout, "stderr_tail": stderr,
        "telemetry_before": before, "telemetry_after": sample_gpu(experiment.telemetry_device_index), "telemetry_samples": [],
        "telemetry_backend": "snapshot-nvidia-smi" if before is not None else "unavailable", "environment": _environment(),
        "isolation_mode_verified": False,
    }


def _run_concurrent(experiment: Experiment, iteration: int, warmup: bool, pair_id: str, order: str) -> dict[str, object]:
    assert experiment.contender is not None
    sampler = GpuSampler(experiment.sampling_interval_ms / 1000, device_index=experiment.telemetry_device_index)
    with tempfile.TemporaryFile() as victim_out, tempfile.TemporaryFile() as victim_err, tempfile.TemporaryFile() as contender_out, tempfile.TemporaryFile() as contender_err:
        victim = contender = None
        starts: dict[str, float] = {}
        starts_utc: dict[str, str] = {}
        ends: dict[str, float] = {}
        codes: dict[str, int] = {}
        timeouts: set[str] = set()
        errors: list[str] = []
        try:
            sampler.start()
            launch_plan = (("contender", experiment.contender), ("victim", experiment.command)) if order == "contender-first" else (("victim", experiment.command), ("contender", experiment.contender))
            for role, command in launch_plan:
                starts[role] = time.perf_counter()
                starts_utc[role] = datetime.now(timezone.utc).isoformat()
                proc = subprocess.Popen(
                    command,
                    stdout=contender_out if role == "contender" else victim_out,
                    stderr=contender_err if role == "contender" else victim_err,
                    start_new_session=True,
                )
                if role == "victim":
                    victim = proc
                else:
                    contender = proc
            processes = {"victim": victim, "contender": contender}
            deadlines = {role: starts[role] + experiment.timeout_seconds for role in processes}
            while len(ends) < len(processes):
                now = time.perf_counter()
                for role, proc in processes.items():
                    if role in ends:
                        continue
                    return_code = proc.poll()
                    observed = time.perf_counter()
                    if return_code is not None:
                        ends[role], codes[role] = observed, return_code
                    elif observed >= deadlines[role]:
                        stopped = _stop_process(proc)
                        ends[role], codes[role] = time.perf_counter(), 124
                        timeouts.add(role)
                        if not stopped:
                            errors.append(f"{role} process did not exit after kill timeout")
                if len(ends) < len(processes):
                    time.sleep(0.005)
        except (OSError, ValueError, subprocess.TimeoutExpired) as exc:
            errors.append(str(exc))
            for role, proc in (("victim", victim), ("contender", contender)):
                if proc is None:
                    continue
                if proc.poll() is None:
                    stopped = _stop_process(proc)
                    timeouts.add(role)
                    if not stopped:
                        errors.append(f"{role} process did not exit after kill timeout")
                ends.setdefault(role, time.perf_counter())
                codes[role] = proc.returncode if proc.returncode is not None else 127
        finally:
            sampler.stop()
        now = time.perf_counter()
        for role in ("victim", "contender"):
            starts.setdefault(role, now)
            ends.setdefault(role, now)
            codes.setdefault(role, 127)
        victim_elapsed = max(0.0, (ends["victim"] - starts["victim"]) * 1000)
        contender_elapsed = max(0.0, (ends["contender"] - starts["contender"]) * 1000)
        victim_stdout, victim_stderr = _tail(victim_out), _tail(victim_err)
        contender_stdout, contender_stderr = _tail(contender_out), _tail(contender_err)
        victim_metrics = _workload_metrics_file(victim_out)
        contender_metrics = _workload_metrics_file(contender_out)
        return {
            "schema_version": 1, "run_id": str(uuid.uuid4()), "pair_id": pair_id,
            "experiment": experiment.name, "mode": experiment.mode, "condition": "concurrent",
            "iteration": iteration, "warmup": warmup, "condition_order": order,
            "command": experiment.command, "contender_command": experiment.contender,
            "telemetry_device_index": experiment.telemetry_device_index,
            "victim_started_at_utc": starts_utc.get("victim"),
            "contender_started_at_utc": starts_utc.get("contender"),
            "victim_window_monotonic_ms": [round(starts["victim"] * 1000, 3), round(ends["victim"] * 1000, 3)],
            "contender_window_monotonic_ms": [round(starts["contender"] * 1000, 3), round(ends["contender"] * 1000, 3)],
            "overlap_ms": round(max(0.0, min(ends["victim"], ends["contender"]) - max(starts["victim"], starts["contender"])) * 1000, 3),
            "elapsed_ms": round(victim_elapsed, 3), "return_code": codes["victim"],
            "contender_elapsed_ms": round(contender_elapsed, 3), "contender_return_code": codes["contender"],
            "timed_out": bool(timeouts), "victim_timed_out": "victim" in timeouts,
            "contender_timed_out": "contender" in timeouts, "error": "; ".join(errors) or None,
            "seed": experiment.seed, "requires_gpu": experiment.requires_gpu,
            "cleanup_succeeded": not any("did not exit" in error for error in errors), **victim_metrics,
            "stdout_tail": victim_stdout, "stderr_tail": victim_stderr,
            "contender_stdout_tail": contender_stdout, "contender_stderr_tail": contender_stderr,
            "contender_workload_metrics": contender_metrics,
            "victim_work_window_monotonic_ms": _metric_window(victim_metrics),
            "contender_work_window_monotonic_ms": _metric_window(contender_metrics),
            "victim_work_coverage": _work_coverage(victim_metrics, contender_metrics),
            "telemetry_samples": sampler.samples, "telemetry_backend": sampler.backend,
            "sampler_started_monotonic_ms": sampler.started_monotonic_ms,
            "sampling_interval_ms": experiment.sampling_interval_ms, "environment": _environment(),
            "isolation_mode_verified": False,
        }


def run_experiment(experiment: Experiment, output_path: Path) -> list[dict[str, object]]:
    """Run paired conditions, appending and flushing each observation to JSONL."""
    output_path.parent.mkdir(parents=True, exist_ok=True)
    records: list[dict[str, object]] = []

    def persist(row: dict[str, object]) -> None:
        records.append(row)
        with output_path.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, sort_keys=True) + "\n")
            handle.flush()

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
                    persist(row)
        else:
            row = _run_single(experiment, index, warmup, pair_id)
            if not warmup:
                persist(row)
    return records
