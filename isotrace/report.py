"""Small, dependency-free summaries for IsoTrace JSONL results."""

from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Iterable


def percentile(values: list[float], fraction: float) -> float:
    if not values:
        raise ValueError("cannot calculate a percentile of an empty collection")
    ordered = sorted(values)
    index = (len(ordered) - 1) * fraction
    low, high = math.floor(index), math.ceil(index)
    if low == high:
        return ordered[low]
    return ordered[low] + (ordered[high] - ordered[low]) * (index - low)


def load_records(path: Path) -> list[dict[str, object]]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def summarize(records: Iterable[dict[str, object]]) -> dict[str, dict[str, float | int]]:
    groups: dict[str, list[float]] = defaultdict(list)
    failures: dict[str, int] = defaultdict(int)
    for record in records:
        mode = str(record["mode"])
        condition = record.get("condition")
        key = f"{mode} / {condition}" if condition is not None else mode
        groups[key].append(float(record["elapsed_ms"]))
        failures[key] += int(record["return_code"] != 0)
    return {
        key: {
            "samples": len(values),
            "failures": failures[key],
            "median_ms": round(median(values), 3),
            "p95_ms": round(percentile(values, 0.95), 3),
            "min_ms": round(min(values), 3),
            "max_ms": round(max(values), 3),
        }
        for key, values in sorted(groups.items())
    }
