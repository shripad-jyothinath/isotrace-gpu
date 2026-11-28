# IsoTrace-GPU

**Defensive isolation-regression measurements for self-owned GPU workloads.**

IsoTrace-GPU is a small, reproducible harness for asking a systems-security
question without claiming a vulnerability up front: how do authorized,
self-owned workloads behave under different GPU isolation configurations?

It records per-run latency, return status, and optional **aggregate**
`nvidia-smi` telemetry. It does not inspect GPU memory, collect process data,
attempt cross-tenant access, or include fault-injection functionality.

## Research framing

The intended use is a defensive comparison of configurations such as separate
processes, MPS, MIG, or time multiplexing. A credible study should use only
synthetic inputs and hardware the researcher is authorized to operate; include
null controls; avoid interpreting a performance difference as a confidentiality
finding without a rigorous threat model and review.

Suggested question:

> Which authorized GPU-serving configurations minimize observable performance
> interference for mixed, self-owned workloads while preserving service-level
> objectives?

## Quick start

```bash
python3 -m pip install -e . pytest
pytest -q
isotrace run examples/safe_cpu_baseline.json --output results.jsonl
isotrace summary results.jsonl
```

The included experiment is CPU-only so the project can be tested anywhere.
When `nvidia-smi` is available, GPU aggregate telemetry is added automatically.

## Experiment format

Experiments are dependency-free JSON files. The command is supplied by the
researcher and is run locally:

```json
{
  "name": "authorized-workload",
  "mode": "mig-1g.10gb",
  "command": ["python", "my_owned_workload.py"],
  "warmups": 2,
  "repetitions": 20
}
```

Results are JSON Lines and retain the command, latency, exit status, truncated
standard output/error, and before/after aggregate telemetry. Treat outputs as
research records: do not commit sensitive prompts, credentials, identifiers,
or data.

## Study checklist

1. State the hardware, driver, CUDA runtime, isolation mode, and serving stack.
2. Define only self-owned baseline and contention workloads.
3. Randomize trial order and run enough repetitions for uncertainty estimates.
4. Include a null condition and report failed runs.
5. Report medians, tail latency, and peak memory—not only a best-case mean.
6. Obtain institutional approval before evaluating any shared environment.

## Project status

`0.1.0` is an intentionally conservative scaffold. Planned work includes an
optional serving-adapter interface, randomized trial manifests, statistical
confidence intervals, and reproducible environment capture.

## License

Apache-2.0. See [LICENSE](LICENSE).

## Responsible disclosure

See [SECURITY.md](SECURITY.md). This repository is for defensive research and
authorized experiments only.
