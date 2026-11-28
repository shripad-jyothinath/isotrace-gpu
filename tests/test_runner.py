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
