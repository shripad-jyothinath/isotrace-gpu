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
    assert result["unknown / mig"]["samples"] == 2
    assert result["unknown / mig"]["failures"] == 1
    assert result["unknown / mig"]["median_ms"] == 10.0
    assert result["unknown / mps"]["p95_ms"] is None


def test_paired_slowdown_uses_successful_pairs() -> None:
    rows = [
        {"pair_id": "a", "condition": "baseline", "mode": "mps", "elapsed_ms": 100, "return_code": 0},
        {"pair_id": "a", "condition": "concurrent", "mode": "mps", "elapsed_ms": 120, "return_code": 0},
        {"pair_id": "b", "condition": "baseline", "mode": "mps", "elapsed_ms": 100, "return_code": 0},
        {"pair_id": "b", "condition": "concurrent", "mode": "mps", "elapsed_ms": 200, "return_code": 1},
    ]
    result = paired_slowdown(rows)
    assert result["unknown / mps"]["successful_pairs"] == 1
    assert result["unknown / mps"]["geometric_mean_slowdown"] == 1.2
    assert result["unknown / mps"]["bootstrap_95ci_low"] is None


def test_slowdown_uses_workload_time_and_suppresses_small_ci() -> None:
    rows = []
    for i in range(3):
        for condition, elapsed, work in (("baseline", 1000, 100), ("concurrent", 1500, 125)):
            rows.append({"pair_id": str(i), "experiment": "fixed", "condition": condition,
                         "mode": "mps", "elapsed_ms": elapsed, "work_elapsed_ms": work,
                         "return_code": 0, "warmup": False})
    result = paired_slowdown(rows)
    assert result["fixed / mps"]["geometric_mean_slowdown"] == 1.25
    assert result["fixed / mps"]["bootstrap_95ci_low"] is None
