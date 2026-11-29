import json
import sys
import tempfile
import time

from isotrace.report import load_records, paired_slowdown
from isotrace.runner import Experiment, _run_concurrent, _run_single, _workload_metrics_file, load_experiment, run_experiment


def test_load_and_run_safe_experiment(tmp_path) -> None:
    config = tmp_path / "experiment.json"
    config.write_text(json.dumps({"name": "test", "mode": "baseline", "command": [sys.executable, "-c", "print('ok')"], "repetitions": 1, "warmups": 0}))
    output = tmp_path / "result.jsonl"
    experiment = load_experiment(config)
    records = run_experiment(experiment, output)
    assert records[0]["return_code"] == 0
    assert output.exists()
    run_experiment(experiment, output)
    assert len(load_records(output)) == 2


def test_rejects_empty_command() -> None:
    try:
        Experiment.from_mapping({"command": []})
    except ValueError as exc:
        assert "non-empty" in str(exc)
    else:
        raise AssertionError("empty commands must not be accepted")


def test_corun_captures_large_output_and_emits_pairs(tmp_path) -> None:
    config = tmp_path / "experiment.json"
    config.write_text(json.dumps({
        "name": "pair", "command": [sys.executable, "-c", "print('v' * 100000)"],
        "contender": [sys.executable, "-c", "print('c' * 100000)"],
        "repetitions": 1, "warmups": 0, "seed": 17,
    }))
    records = run_experiment(load_experiment(config), tmp_path / "pairs.jsonl")
    assert len(records) == 2
    assert {record["condition"] for record in records} == {"baseline", "concurrent"}
    assert records[0]["pair_id"] == records[1]["pair_id"]
    concurrent_rec = next(r for r in records if r["condition"] == "concurrent")
    assert concurrent_rec["contender_return_code"] == 0
    assert len(concurrent_rec["contender_stdout_tail"]) <= 1000


def test_contender_timeout_preserves_completed_victim_duration() -> None:
    experiment = Experiment(
        name="timeout-regression", mode="test",
        command=[sys.executable, "-c", "import time; time.sleep(.1)"],
        contender=[sys.executable, "-c", "import time; time.sleep(3)"],
        repetitions=1, warmups=0, timeout_seconds=1,
    )
    started = time.perf_counter()
    record = _run_concurrent(experiment, 0, False, "test-pair", "victim-first")
    assert record["elapsed_ms"] < 500
    assert record["contender_elapsed_ms"] >= 900
    assert record["victim_timed_out"] is False
    assert record["contender_timed_out"] is True
    assert record["timed_out"] is True
    assert time.perf_counter() - started < 2


def test_generic_null_contender_uses_matched_polling(tmp_path) -> None:
    experiment = Experiment(
        name="null-timing", mode="test",
        command=[sys.executable, "-c", "import time; time.sleep(.02)"],
        contender=[sys.executable, "-c", "import time; time.sleep(.06)"],
        repetitions=30, warmups=0, timeout_seconds=2,
    )
    records = run_experiment(experiment, tmp_path / "null.jsonl")
    result = next(iter(paired_slowdown(records).values()))
    assert result["bootstrap_95ci_low"] is not None
    # Permit sub-percent timer granularity noise while catching the prior ~17% false speedup.
    assert result["bootstrap_95ci_low"] <= 1.01
    assert result["bootstrap_95ci_high"] >= 0.99


def test_metrics_are_found_even_with_later_progress_output() -> None:
    with tempfile.TemporaryFile() as output:
        output.write(b'{"isotrace":{"work_units":10,"work_units_kind":"steps","work_elapsed_ms":2.5}}\n')
        output.write(b"progress " + b"x" * 3000 + b"\n")
        assert _workload_metrics_file(output)["work_elapsed_ms"] == 2.5


def test_cpu_example_records_the_pinned_affinity() -> None:
    experiment = Experiment(
        name="pinned-cpu", mode="cpu",
        command=[sys.executable, "examples/workloads/synthetic.py", "--iterations", "100", "--pin-to-first-allowed-cpu"],
        repetitions=1, warmups=0,
    )
    record = _run_single(experiment, 0, False, "cpu-pair")
    assert record["return_code"] == 0
    assert record["execution_backend"] == "cpu"
    assert isinstance(record["cpu_affinity"], list) and len(record["cpu_affinity"]) == 1
