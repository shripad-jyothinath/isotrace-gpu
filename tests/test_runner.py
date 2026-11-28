import json
import sys
import time

from isotrace.runner import Experiment, _run_concurrent, load_experiment, run_experiment


def test_load_and_run_safe_experiment(tmp_path) -> None:
    config = tmp_path / "experiment.json"
    config.write_text(json.dumps({"name": "test", "mode": "baseline", "command": [sys.executable, "-c", "print('ok')"], "repetitions": 1, "warmups": 0}))
    output = tmp_path / "result.jsonl"
    experiment = load_experiment(config)
    records = run_experiment(experiment, output)
    assert records[0]["return_code"] == 0
    assert output.exists()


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
