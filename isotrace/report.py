"""Small, dependency-free summaries for IsoTrace JSONL results."""

from __future__ import annotations

import json
import math
import random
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


def summarize(records: Iterable[dict[str, object]]) -> dict[str, dict[str, float | int | None]]:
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
            "p95_ms": round(percentile(values, 0.95), 3) if len(values) >= 20 else None,
            "min_ms": round(min(values), 3),
            "max_ms": round(max(values), 3),
        }
        for key, values in sorted(groups.items())
    }


def paired_slowdown(records: Iterable[dict[str, object]], *, bootstrap_samples: int = 2000, seed: int = 0) -> dict[str, dict[str, float | int | None]]:
    """Summarize paired concurrent/baseline latency ratios for successful pairs."""
    pairs: dict[str, dict[str, dict[str, object]]] = defaultdict(dict)
    for record in records:
        pair_id = record.get("pair_id")
        condition = record.get("condition")
        if pair_id is not None and condition in {"baseline", "concurrent"}:
            pairs[str(pair_id)][str(condition)] = record
    grouped: dict[str, list[float]] = defaultdict(list)
    for pair in pairs.values():
        if set(pair) != {"baseline", "concurrent"}:
            continue
        baseline, concurrent = pair["baseline"], pair["concurrent"]
        if baseline.get("return_code") != 0 or concurrent.get("return_code") != 0:
            continue
        base_ms, co_ms = float(baseline["elapsed_ms"]), float(concurrent["elapsed_ms"])
        if base_ms > 0 and co_ms > 0:
            grouped[str(concurrent["mode"])].append(co_ms / base_ms)

    result: dict[str, dict[str, float | int | None]] = {}
    rng = random.Random(seed)
    for mode, ratios in sorted(grouped.items()):
        log_ratios = [math.log(value) for value in ratios]
        estimate = math.exp(sum(log_ratios) / len(log_ratios))
        if len(ratios) >= 2:
            estimates = []
            for _ in range(bootstrap_samples):
                draw = [rng.choice(log_ratios) for _ in log_ratios]
                estimates.append(math.exp(sum(draw) / len(draw)))
            ci_low, ci_high = percentile(estimates, 0.025), percentile(estimates, 0.975)
        else:
            ci_low = ci_high = None
        result[mode] = {
            "successful_pairs": len(ratios),
            "geometric_mean_slowdown": round(estimate, 4),
            "bootstrap_95ci_low": round(ci_low, 4) if ci_low is not None else None,
            "bootstrap_95ci_high": round(ci_high, 4) if ci_high is not None else None,
        }
    return result
