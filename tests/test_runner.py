import json
import sys

from isotrace.runner import Experiment, load_experiment, run_experiment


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
