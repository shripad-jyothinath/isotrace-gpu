import math

from isotrace.report import paired_slowdown, percentile, summarize


def test_percentile_interpolates() -> None:
    assert math.isclose(percentile([1.0, 2.0, 3.0, 4.0], 0.95), 3.85)


def test_summary_groups_modes_and_failures() -> None:
    result = summarize([
        {"mode": "mig", "elapsed_ms": 10.0, "return_code": 0},
        {"mode": "mig", "elapsed_ms": 20.0, "return_code": 1},
        {"mode": "mps", "elapsed_ms": 5.0, "return_code": 0},
    ])
    assert result["unknown / mig [metric=process]"]["samples"] == 2
    assert result["unknown / mig [metric=process]"]["failures"] == 1
    assert result["unknown / mig [metric=process]"]["median_ms"] == 10.0
    assert result["unknown / mps [metric=process]"]["p95_ms"] is None


def test_summary_aggregates_normalized_device_telemetry() -> None:
    result = summarize([{
        "mode": "gpu", "experiment": "telemetry", "condition": "concurrent",
        "elapsed_ms": 20, "return_code": 0,
        "telemetry_samples": [
            {"gpu_utilization_pct": 20, "memory_used_mib": 100, "power_watts": 50.0, "temperature_c": 40},
            {"gpu_utilization_pct": 80, "memory_used_mib": 200, "power_watts": 100.0, "temperature_c": 60},
        ],
    }])
    metrics = next(iter(result.values()))
    assert metrics["gpu_utilization_mean_pct"] == 50
    assert metrics["memory_used_peak_mib"] == 200
    assert metrics["power_mean_watts"] == 75
    assert metrics["temperature_max_c"] == 60


def test_paired_slowdown_uses_successful_pairs() -> None:
    rows = [
        {"pair_id": "a", "condition": "baseline", "mode": "mps", "command": ["victim"], "elapsed_ms": 100, "return_code": 0},
        {"pair_id": "a", "condition": "concurrent", "mode": "mps", "command": ["victim"], "elapsed_ms": 120, "return_code": 0, "contender_return_code": 0},
        {"pair_id": "b", "condition": "baseline", "mode": "mps", "command": ["victim"], "elapsed_ms": 100, "return_code": 0},
        {"pair_id": "b", "condition": "concurrent", "mode": "mps", "command": ["victim"], "elapsed_ms": 200, "return_code": 1},
    ]
    result = paired_slowdown(rows)
    metrics = next(iter(result.values()))
    assert metrics["successful_pairs"] == 1
    assert metrics["geometric_mean_slowdown"] == 1.2
    assert metrics["bootstrap_95ci_low"] is None


def test_slowdown_uses_workload_time_and_suppresses_small_ci() -> None:
    rows = []
    for i in range(3):
        for condition, elapsed, work in (("baseline", 1000, 100), ("concurrent", 1500, 125)):
            rows.append({"pair_id": str(i), "experiment": "fixed", "condition": condition,
                         "mode": "mps", "command": ["victim"], "elapsed_ms": elapsed, "work_elapsed_ms": work,
                         "work_units": 100, "work_units_kind": "units",
                         "return_code": 0, "contender_return_code": 0, "warmup": False})
    result = paired_slowdown(rows)
    metrics = next(iter(result.values()))
    assert metrics["geometric_mean_slowdown"] == 1.25
    assert metrics["bootstrap_95ci_low"] is None


def test_gpu_pairs_reject_cpu_execution_and_short_work_overlap() -> None:
    rows = [
        {"pair_id": "a", "experiment": "gpu", "condition": "baseline", "mode": "a100",
         "command": ["victim"], "elapsed_ms": 100, "return_code": 0, "requires_gpu": True,
         "execution_backend": "cpu", "work_elapsed_ms": 100, "work_units": 10,
         "work_units_kind": "flops", "device": "cpu"},
        {"pair_id": "a", "experiment": "gpu", "condition": "concurrent", "mode": "a100",
         "command": ["victim"], "elapsed_ms": 100, "return_code": 0, "contender_return_code": 0,
         "requires_gpu": True, "execution_backend": "cpu", "work_elapsed_ms": 100,
         "work_units": 10, "work_units_kind": "flops", "device": "cpu",
         "contender_workload_metrics": {"execution_backend": "cpu"}, "victim_work_coverage": 1.0},
    ]
    result = next(iter(paired_slowdown(rows).values()))
    assert result["successful_pairs"] == 0
    assert result["failed_pairs"] == 1


def test_gpu_pair_without_workload_metrics_is_rejected() -> None:
    rows = [
        {"pair_id": "a", "experiment": "gpu", "condition": "baseline", "mode": "a100",
         "command": ["victim"], "elapsed_ms": 100, "return_code": 0, "requires_gpu": True},
        {"pair_id": "a", "experiment": "gpu", "condition": "concurrent", "mode": "a100",
         "command": ["victim"], "elapsed_ms": 100, "return_code": 0, "contender_return_code": 0,
         "requires_gpu": True, "victim_work_coverage": None},
    ]
    result = next(iter(paired_slowdown(rows).values()))
    assert result["successful_pairs"] == 0
    assert result["failed_pairs"] == 1


def test_gpu_pair_requires_matching_device_and_work_window_coverage() -> None:
    rows = [
        {"pair_id": "a", "experiment": "gpu", "condition": "baseline", "mode": "a100",
         "command": ["victim"], "elapsed_ms": 100, "return_code": 0, "requires_gpu": True,
         "execution_backend": "cuda", "device": "cuda:0", "work_elapsed_ms": 100,
         "work_units": 10, "work_units_kind": "flops"},
        {"pair_id": "a", "experiment": "gpu", "condition": "concurrent", "mode": "a100",
         "command": ["victim"], "elapsed_ms": 100, "return_code": 0, "contender_return_code": 0,
         "requires_gpu": True, "execution_backend": "cuda", "device": "cuda:0", "work_elapsed_ms": 100,
         "work_units": 10, "work_units_kind": "flops", "victim_work_coverage": 0.5,
         "contender_workload_metrics": {"execution_backend": "cuda"}},
    ]
    result = next(iter(paired_slowdown(rows).values()))
    assert result["successful_pairs"] == 0
    assert result["insufficient_overlap_pairs"] == 1


def test_incomplete_and_mixed_metric_pairs_are_not_summarized() -> None:
    rows = [
        {"pair_id": "incomplete", "experiment": "x", "condition": "baseline", "mode": "m",
         "elapsed_ms": 100, "return_code": 0},
        {"pair_id": "mixed", "experiment": "x", "condition": "baseline", "mode": "m",
         "elapsed_ms": 100, "work_elapsed_ms": 100, "work_units": 10, "work_units_kind": "x", "return_code": 0},
        {"pair_id": "mixed", "experiment": "x", "condition": "concurrent", "mode": "m",
         "elapsed_ms": 100, "return_code": 0, "contender_return_code": 0, "command": None},
        {"pair_id": "units", "experiment": "x", "condition": "baseline", "mode": "m",
         "command": ["victim"], "elapsed_ms": 100, "work_elapsed_ms": 100, "work_units": 10,
         "work_units_kind": "steps", "return_code": 0},
        {"pair_id": "units", "experiment": "x", "condition": "concurrent", "mode": "m",
         "command": ["victim"], "elapsed_ms": 100, "work_elapsed_ms": 100, "work_units": 20,
         "work_units_kind": "steps", "return_code": 0, "contender_return_code": 0},
    ]
    result = list(paired_slowdown(rows).values())
    assert sum(item["total_pairs"] for item in result) == 3
    assert sum(item["successful_pairs"] for item in result) == 0
    assert sum(item["failed_pairs"] for item in result) == 3
