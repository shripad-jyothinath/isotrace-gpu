from isotrace import telemetry


def test_sample_gpu_selects_requested_physical_index_and_parses_numbers(monkeypatch) -> None:
    monkeypatch.setattr(telemetry.shutil, "which", lambda _: "/usr/bin/nvidia-smi")
    output = '0,"GPU, Zero",20,30,1024,100.5,55\n1,"GPU One",40,50,2048,150.0,60\n'
    monkeypatch.setattr(telemetry.subprocess, "check_output", lambda *args, **kwargs: output)
    sample = telemetry.sample_gpu(1)
    assert sample is not None
    assert sample["gpu_index"] == 1
    assert sample["gpu_name"] == "GPU One"
    assert sample["memory_used_mib"] == 2048
    assert sample["power_watts"] == 150.0


def test_sample_gpu_returns_none_for_missing_index(monkeypatch) -> None:
    monkeypatch.setattr(telemetry.shutil, "which", lambda _: "/usr/bin/nvidia-smi")
    monkeypatch.setattr(telemetry.subprocess, "check_output", lambda *args, **kwargs: "0,GPU,20,30,1024,100,55\n")
    assert telemetry.sample_gpu(3) is None
