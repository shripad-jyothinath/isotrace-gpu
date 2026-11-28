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
    assert result["mig"]["samples"] == 2
    assert result["mig"]["failures"] == 1
    assert result["mig"]["median_ms"] == 15.0
    assert result["mps"]["p95_ms"] is None


def test_paired_slowdown_uses_successful_pairs() -> None:
    rows = [
        {"pair_id": "a", "condition": "baseline", "mode": "mps", "elapsed_ms": 100, "return_code": 0},
        {"pair_id": "a", "condition": "concurrent", "mode": "mps", "elapsed_ms": 120, "return_code": 0},
        {"pair_id": "b", "condition": "baseline", "mode": "mps", "elapsed_ms": 100, "return_code": 0},
        {"pair_id": "b", "condition": "concurrent", "mode": "mps", "elapsed_ms": 200, "return_code": 1},
    ]
    result = paired_slowdown(rows)
    assert result["mps"]["successful_pairs"] == 1
    assert result["mps"]["geometric_mean_slowdown"] == 1.2
    assert result["mps"]["bootstrap_95ci_low"] is None
