"""Best-effort, aggregate GPU telemetry collection through nvidia-smi."""

from __future__ import annotations

import csv
import io
import importlib.util
import shutil
import subprocess
import threading
import time
from datetime import datetime, timezone


def sample_gpu(device_index: int = 0) -> dict[str, object] | None:
    """Return aggregate GPU state, or ``None`` when NVIDIA tooling is absent.

    This deliberately collects no process identifiers, command lines, memory
    contents, or tenant data. It is meant for experiments run only on hardware
    the researcher is authorized to use.
    """
    if not shutil.which("nvidia-smi"):
        return None
    query = "index,name,utilization.gpu,utilization.memory,memory.used,power.draw,temperature.gpu"
    command = ["nvidia-smi", f"--query-gpu={query}", "--format=csv,noheader,nounits"]
    try:
        output = subprocess.check_output(command, text=True, stderr=subprocess.DEVNULL, timeout=5)
        rows = list(csv.reader(io.StringIO(output)))
        row = next((row for row in rows if row and row[0].strip() == str(device_index)), None)
        if row is None or len(row) != 7:
            return None
    except (OSError, subprocess.SubprocessError, csv.Error, ValueError):
        return None
    keys = ["gpu_index", "gpu_name", "gpu_utilization_pct", "memory_utilization_pct", "memory_used_mib", "power_watts", "temperature_c"]
    values: list[object] = []
    for index, item in enumerate(row):
        item = item.strip()
        if index == 1:
            values.append(item)
        elif item in {"N/A", "[N/A]", ""}:
            values.append(None)
        else:
            try:
                values.append(float(item) if index == 5 else int(float(item)))
            except ValueError:
                return None
    return {"timestamp_utc": datetime.now(timezone.utc).isoformat(), **dict(zip(keys, values, strict=True))}


class GpuSampler:
    """Collect low-frequency aggregate NVML samples during a co-run.

    NVML exposes utilization, memory allocation, power, and temperature here;
    it does not provide a portable memory-bandwidth measurement.
    """

    def __init__(self, interval_seconds: float = 0.1, device_index: int = 0) -> None:
        self.interval_seconds = interval_seconds
        self.device_index = device_index
        self.samples: list[dict[str, object]] = []
        self.backend = "unavailable"
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None
        self._nvml = None
        self._started_at = 0.0
        if importlib.util.find_spec("pynvml"):
            try:
                import pynvml
                pynvml.nvmlInit()
                self._nvml = pynvml
                self.backend = "nvml"
            except Exception:
                self._nvml = None

    def start(self) -> None:
        if self._nvml is None:
            return
        self._started_at = time.perf_counter()
        self._thread = threading.Thread(target=self._sample_loop, daemon=True)
        self._thread.start()

    @property
    def started_monotonic_ms(self) -> float | None:
        return self._started_at * 1000 if self._started_at else None

    def stop(self) -> None:
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=max(1.0, self.interval_seconds * 3))
        if self._nvml is not None and (self._thread is None or not self._thread.is_alive()):
            try:
                self._nvml.nvmlShutdown()
            except Exception:
                pass

    def _sample_loop(self) -> None:
        try:
            handle = self._nvml.nvmlDeviceGetHandleByIndex(self.device_index)
        except Exception:
            self.backend = "unavailable"
            return
        while not self._stop.is_set():
            try:
                utilization = self._nvml.nvmlDeviceGetUtilizationRates(handle)
                memory = self._nvml.nvmlDeviceGetMemoryInfo(handle)
                power_milliwatts = self._optional_call("nvmlDeviceGetPowerUsage", handle)
                self.samples.append({
                    "timestamp_utc": datetime.now(timezone.utc).isoformat(),
                    "elapsed_monotonic_ms": round((time.perf_counter() - self._started_at) * 1000, 3),
                    "gpu_utilization_pct": utilization.gpu,
                    "memory_utilization_pct": utilization.memory,
                    "memory_used_mib": round(memory.used / (1024 * 1024), 3),
                    "power_watts": power_milliwatts / 1000 if power_milliwatts is not None else None,
                    "temperature_c": self._optional_call("nvmlDeviceGetTemperature", handle, self._nvml.NVML_TEMPERATURE_GPU),
                })
            except Exception:
                self.backend = "nvml-partial"
                return
            self._stop.wait(self.interval_seconds)

    def _optional_call(self, function_name: str, *args: object) -> int | None:
        try:
            return int(getattr(self._nvml, function_name)(*args))
        except Exception:
            return None
