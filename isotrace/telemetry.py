"""Best-effort, aggregate GPU telemetry collection through nvidia-smi."""

from __future__ import annotations

import csv
import shutil
import subprocess
from datetime import datetime, timezone


def sample_gpu() -> dict[str, object] | None:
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
        row = next(csv.reader([output.splitlines()[0]]))
    except (OSError, subprocess.SubprocessError, StopIteration):
        return None
    keys = ["gpu_index", "gpu_name", "gpu_utilization_pct", "memory_utilization_pct", "memory_used_mib", "power_watts", "temperature_c"]
    return {"timestamp_utc": datetime.now(timezone.utc).isoformat(), **dict(zip(keys, (item.strip() for item in row), strict=True))}
