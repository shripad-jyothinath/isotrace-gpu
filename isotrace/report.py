"""Small, dependency-free summaries for IsoTrace JSONL results."""

from __future__ import annotations

import hashlib
import json
import math
import random
from collections import defaultdict
from pathlib import Path
from statistics import median
from typing import Iterable


def _configuration_tag(record: dict[str, object]) -> str:
    command = record.get("command")
    if not isinstance(command, list):
        return ""
    config = json.dumps(
        [command, record.get("contender_command"), record.get("telemetry_device_index", 0), record.get("requires_gpu", False)],
        sort_keys=True,
        separators=(",", ":"),
    )
    return f" [config={hashlib.sha256(config.encode('utf-8')).hexdigest()[:8]}]"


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
    totals: dict[str, int] = defaultdict(int)
    failures: dict[str, int] = defaultdict(int)
    telemetry: dict[str, dict[str, list[float]]] = defaultdict(lambda: defaultdict(list))
    for record in records:
        mode = str(record.get("mode", "unknown"))
        condition = record.get("condition")
        experiment = str(record.get("experiment", "unknown"))
        metric_kind = "work" if "work_elapsed_ms" in record else "process"
        if record.get("requires_gpu") and metric_kind == "process":
            metric_kind = "invalid"
        key = f"{experiment} / {mode}{_configuration_tag(record)} [metric={metric_kind}]"
        if condition is not None:
            key += f" / {condition}"
        if record.get("warmup"):
            continue
        totals[key] += 1
        samples = record.get("telemetry_samples")
        telemetry_rows = [item for item in samples if isinstance(item, dict)] if isinstance(samples, list) and samples else []
        if not telemetry_rows:
            telemetry_rows = [record.get("telemetry_before"), record.get("telemetry_after")]
        for item in telemetry_rows:
            if not isinstance(item, dict):
                continue
            for field, metric in (
                ("gpu_utilization_pct", "gpu_utilization_pct"),
                ("memory_used_mib", "memory_used_mib"),
                ("power_watts", "power_watts"),
                ("temperature_c", "temperature_c"),
            ):
                value = item.get(field)
                if isinstance(value, (int, float)) and math.isfinite(float(value)):
                    telemetry[key][metric].append(float(value))
        invalid_gpu_run = bool(record.get("requires_gpu") and (
            record.get("execution_backend") != "cuda"
            or not isinstance(record.get("device"), str)
            or "work_elapsed_ms" not in record
            or not isinstance(record.get("work_elapsed_ms"), (int, float))
            or not isinstance(record.get("work_units"), (int, float))
            or not math.isfinite(float(record.get("work_units", 0)))
            or record.get("work_units", 0) <= 0
            or not isinstance(record.get("work_units_kind"), str)
            or not record.get("work_units_kind")
        ))
        if record.get("requires_gpu") and condition == "concurrent":
            contender_metrics = record.get("contender_workload_metrics")
            coverage = record.get("victim_work_coverage")
            invalid_gpu_run = invalid_gpu_run or not isinstance(contender_metrics, dict)
            if isinstance(contender_metrics, dict):
                invalid_gpu_run = invalid_gpu_run or (
                    contender_metrics.get("execution_backend") != "cuda"
                    or contender_metrics.get("device") != record.get("device")
                )
            invalid_gpu_run = invalid_gpu_run or (
                not isinstance(coverage, (int, float))
                or not math.isfinite(float(coverage))
                or not 0.8 <= coverage <= 1.0
            )
        failed = (
            record.get("return_code") != 0
            or bool(record.get("timed_out"))
            or record.get("cleanup_succeeded") is False
            or invalid_gpu_run
        )
        failures[key] += int(failed)
        if not failed:
            has_work_metric = "work_elapsed_ms" in record
            value = record.get("work_elapsed_ms") if has_work_metric else record.get("elapsed_ms")
            if isinstance(value, (int, float)) and math.isfinite(float(value)) and float(value) > 0:
                groups[key].append(float(value))
            else:
                failures[key] += 1
    return {
        key: {
            "samples": totals[key],
            "successful_samples": len(values),
            "failures": failures[key],
            "median_ms": round(median(values), 3) if values else None,
            "p95_ms": round(percentile(values, 0.95), 3) if len(values) >= 100 else None,
            "min_ms": round(min(values), 3) if values else None,
            "max_ms": round(max(values), 3) if values else None,
            "telemetry_observations": len(telemetry[key]["gpu_utilization_pct"]),
            "gpu_utilization_mean_pct": round(sum(telemetry[key]["gpu_utilization_pct"]) / len(telemetry[key]["gpu_utilization_pct"]), 2) if telemetry[key]["gpu_utilization_pct"] else None,
            "gpu_utilization_max_pct": round(max(telemetry[key]["gpu_utilization_pct"]), 2) if telemetry[key]["gpu_utilization_pct"] else None,
            "memory_used_peak_mib": round(max(telemetry[key]["memory_used_mib"]), 3) if telemetry[key]["memory_used_mib"] else None,
            "power_mean_watts": round(sum(telemetry[key]["power_watts"]) / len(telemetry[key]["power_watts"]), 3) if telemetry[key]["power_watts"] else None,
            "temperature_max_c": round(max(telemetry[key]["temperature_c"]), 2) if telemetry[key]["temperature_c"] else None,
        }
        for key in sorted(totals)
        for values in [groups.get(key, [])]
    }


def paired_slowdown(records: Iterable[dict[str, object]], *, bootstrap_samples: int = 2000, seed: int = 0) -> dict[str, dict[str, float | int | None]]:
    """Summarize matched paired ratios; reject mismatched or unverifiable pairs."""
    pairs: dict[str, dict[str, dict[str, object]]] = defaultdict(dict)
    for record in records:
        pair_id = record.get("pair_id")
        condition = record.get("condition")
        if pair_id is not None and condition in {"baseline", "concurrent"}:
            pairs[str(pair_id)][str(condition)] = record
    grouped: dict[str, list[float]] = defaultdict(list)
    total_pairs: dict[str, int] = defaultdict(int)
    failed_pairs: dict[str, int] = defaultdict(int)
    overlap_pairs: dict[str, int] = defaultdict(int)
    insufficient_overlap: dict[str, int] = defaultdict(int)
    for pair in pairs.values():
        concurrent = pair.get("concurrent")
        baseline = pair.get("baseline")
        representative = concurrent or baseline
        if representative is None:
            continue
        experiment = str(representative.get("experiment", "unknown"))
        mode = str(representative.get("mode", "unknown"))
        base_key = f"{experiment} / {mode}{_configuration_tag(representative)}"
        if concurrent is None or baseline is None:
            if not representative.get("warmup"):
                key = f"{base_key} [metric=invalid]"
                total_pairs[key] += 1
                failed_pairs[key] += 1
            continue
        if baseline.get("warmup") or concurrent.get("warmup"):
            continue
        base_has_work = "work_elapsed_ms" in baseline
        concurrent_has_work = "work_elapsed_ms" in concurrent
        metric_kind = "work" if base_has_work and concurrent_has_work else "process"
        if base_has_work != concurrent_has_work or (representative.get("requires_gpu") and not base_has_work):
            metric_kind = "invalid"
        key = f"{base_key} [metric={metric_kind}]"
        total_pairs[key] += 1
        if (
            baseline.get("return_code") != 0
            or concurrent.get("return_code") != 0
            or concurrent.get("contender_return_code") != 0
            or baseline.get("timed_out")
            or concurrent.get("timed_out")
            or concurrent.get("cleanup_succeeded") is False
            or not isinstance(baseline.get("command"), list)
            or concurrent.get("command") != baseline.get("command")
        ):
            failed_pairs[key] += 1
            continue

        if base_has_work != concurrent_has_work:
            failed_pairs[key] += 1
            continue
        if representative.get("requires_gpu") and not base_has_work:
            insufficient_overlap[key] += 1
            failed_pairs[key] += 1
            continue
        if base_has_work:
            base_elapsed = baseline.get("work_elapsed_ms")
            concurrent_elapsed = concurrent.get("work_elapsed_ms")
            units = baseline.get("work_units")
            if (
                not isinstance(base_elapsed, (int, float))
                or not isinstance(concurrent_elapsed, (int, float))
                or not isinstance(units, (int, float))
                or not math.isfinite(float(units))
                or units <= 0
                or not isinstance(baseline.get("work_units_kind"), str)
                or not baseline.get("work_units_kind")
            ):
                failed_pairs[key] += 1
                continue
            if (
                baseline.get("work_units") != concurrent.get("work_units")
                or baseline.get("work_units_kind") != concurrent.get("work_units_kind")
                or baseline.get("execution_backend") != concurrent.get("execution_backend")
                or baseline.get("device") != concurrent.get("device")
                or baseline.get("cpu_affinity") != concurrent.get("cpu_affinity")
            ):
                failed_pairs[key] += 1
                continue
            if representative.get("requires_gpu"):
                contender_metrics = concurrent.get("contender_workload_metrics")
                coverage = concurrent.get("victim_work_coverage")
                if (
                    baseline.get("execution_backend") != "cuda"
                    or concurrent.get("execution_backend") != "cuda"
                    or not isinstance(contender_metrics, dict)
                    or contender_metrics.get("execution_backend") != "cuda"
                    or contender_metrics.get("device") != concurrent.get("device")
                    or not isinstance(coverage, (int, float))
                    or not math.isfinite(float(coverage))
                    or not 0.8 <= coverage <= 1.0
                ):
                    insufficient_overlap[key] += 1
                    failed_pairs[key] += 1
                    continue
                overlap_pairs[key] += 1
            base_value, concurrent_value = base_elapsed, concurrent_elapsed
        else:
            base_value, concurrent_value = baseline.get("elapsed_ms"), concurrent.get("elapsed_ms")
        if not isinstance(base_value, (int, float)) or not isinstance(concurrent_value, (int, float)):
            failed_pairs[key] += 1
            continue
        base_ms, co_ms = float(base_value), float(concurrent_value)
        if base_ms > 0 and co_ms > 0 and math.isfinite(base_ms) and math.isfinite(co_ms):
            grouped[key].append(co_ms / base_ms)
        else:
            failed_pairs[key] += 1

    result: dict[str, dict[str, float | int | None]] = {}
    rng = random.Random(seed)
    for mode in sorted(total_pairs):
        ratios = grouped[mode]
        log_ratios = [math.log(value) for value in ratios]
        estimate = math.exp(sum(log_ratios) / len(log_ratios)) if log_ratios else None
        if len(ratios) >= 10:
            estimates = []
            for _ in range(bootstrap_samples):
                draw = [rng.choice(log_ratios) for _ in log_ratios]
                estimates.append(math.exp(sum(draw) / len(draw)))
            ci_low, ci_high = percentile(estimates, 0.025), percentile(estimates, 0.975)
        else:
            ci_low = ci_high = None
        result[mode] = {
            "total_pairs": total_pairs[mode],
            "failed_pairs": failed_pairs[mode],
            "successful_pairs": len(ratios),
            "verified_overlap_pairs": overlap_pairs[mode],
            "insufficient_overlap_pairs": insufficient_overlap[mode],
            "bootstrap_seed": seed,
            "bootstrap_samples": bootstrap_samples,
            "geometric_mean_slowdown": round(estimate, 4) if estimate is not None else None,
            "bootstrap_95ci_low": round(ci_low, 4) if ci_low is not None else None,
            "bootstrap_95ci_high": round(ci_high, 4) if ci_high is not None else None,
        }
    return result
