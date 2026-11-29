# IsoTrace-GPU

**Defensive isolation-regression measurements for self-owned GPU workloads.**

IsoTrace-GPU is a small, reproducible harness for asking a systems-security
question without claiming a vulnerability up front: how do authorized,
self-owned workloads behave under different GPU isolation configurations?

It records per-run latency, return status, and optional **aggregate**
GPU telemetry. In co-run experiments, optional NVML sampling records aggregate
utilization, allocated memory, power, and temperature during execution. It does not inspect GPU memory, collect process data,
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
python3 -m venv .venv
. .venv/bin/activate
python -m pip install -e . pytest
pytest -q
isotrace run examples/safe_cpu_baseline.json --output results.jsonl
isotrace summary results.jsonl
```

The included experiment is CPU-only so the project can be tested anywhere.
For time-series telemetry, install `isotrace-gpu[nvml]` on an NVIDIA host.
Without NVML, co-run measurements still work and record that telemetry is
unavailable. Existing single-command experiments retain before/after
`nvidia-smi` snapshots. The GPU example also requires a PyTorch build with CUDA
support; it exits with an error if CUDA is unavailable rather than substituting
a CPU workload.

## Experiment format

Experiments are dependency-free JSON files. The command is supplied by the
researcher and is run locally:

```json
{
  "name": "authorized-workload",
  "mode": "mig-1g.10gb",
  "command": ["python", "my_owned_workload.py"],
  "warmups": 2,
  "repetitions": 20,
  "requires_gpu": false,
  "telemetry_device_index": 0
}
```

To compare the victim alone against a concurrent self-owned contender, add
`contender`. Each repetition emits one baseline record and one co-run record;
the summary keeps those conditions separate. `mode` is a researcher supplied label; the
harness does not configure or verify MPS, MIG, or device visibility.

```json
{
  "name": "synthetic-co-run",
  "mode": "researcher-reported-mps",
  "command": ["python3", "examples/workloads/synthetic.py", "--iterations", "10000000"],
  "contender": ["python3", "examples/workloads/synthetic.py", "--iterations", "30000000"],
  "sampling_interval_ms": 100,
  "seed": 17,
  "warmups": 0,
  "repetitions": 3
}
```

Time-series samples are aggregate device readings, not per-process attribution
or memory-bandwidth measurements. Sampling can miss short bursts and adds some
measurement overhead. Compare against runs with telemetry disabled or at a
coarser interval when quantifying that overhead.

The included workloads use fixed iteration counts and emit an `isotrace` JSON
record with `work_units`, `work_units_kind`, `work_elapsed_ms`, throughput, and
work-window timestamps. FLOPs, bytes transferred, mixed iterations, and CPU
steps are distinct units; compare throughput only within the same unit kind.
Paired summaries use workload time only when both sides have matching valid
metrics, otherwise they use process elapsed time measured with the same polling
cadence. The memory workload copies between separate buffers. The GPU workload
fails when CUDA is unavailable instead of silently switching to CPU. Set
`requires_gpu` to `true` to exclude non-CUDA, mismatched, or <80% victim work
window coverage pairs from GPU summaries.

These measurements still do not prove GPU kernel overlap or verify MIG/MPS
configuration. `overlap_ms` is process overlap; work-window coverage is a
stronger timing check, but is not proof that kernels executed concurrently.
`telemetry_device_index` selects the physical `nvidia-smi`/NVML index. Telemetry
is aggregate for that GPU and does not identify a MIG slice; on MIG systems it
must not be read as per-instance usage. The synthetic CPU example pins both
processes to the first CPU in their allowed set as a simple CPU positive
control; it does not support GPU contention claims. Other CPU interference
studies should record and control placement explicitly.

Results are JSON Lines and retain schema version, run and pair IDs, condition
order, command, latency, exit status, bounded output tails, environment basics,
and telemetry. Output streams go to temporary files. Each completed observation
is flushed to the output JSONL, and later runs append instead of replacing it.
The summary reports failed
pairs separately and suppresses bootstrap intervals below 10 successful pairs;
p95 is withheld below 100 observations. These are pilot statistics, not a power
analysis. Treat outputs as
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

The current prototype uses seeded condition order, paired IDs, fixed-work
examples, and best-effort aggregate telemetry. It does not establish
confidentiality or isolation guarantees, verify MIG/MPS configuration, or
prove that the measured processes execute overlapping GPU kernels. Its related
work section is a short orientation rather than a current systematic review;
the 2026 OpenCode review identified a 2020-era general performance-isolation
direction as historical context, which should not be used to support a novelty
claim. Current related work and novelty need a fresh literature search before
any paper claim.

## Related work

MIGPerf benchmarks deep-learning workloads across MIG profiles and compares
MIG/MPS behavior ([paper](https://lacuna.tiptreesystems.com/work/migperf-a-comprehensive-benchmark-for-deep-learning-training/version/art_cd9de4bb797f450da500f1ecb1cb62e4)).
MISO studies performance prediction across MPS and MIG ([paper](https://lacuna.tiptreesystems.com/work/miso-exploiting-multi-instance-gpu-capability/version/art_db107ab896654d77ae54332220dade4c)).
Recent adjacent work includes 2026 research on token-latency fairness and
performance isolation for multi-tenant LLM serving
([paper](https://lacuna.tiptreesystems.com/work/token-latency-fairness-performance-isolation));
it focuses on serving scheduling and KV-cache policy, unlike this local
measurement harness, but it is directly relevant to any serving-level framing.
Both are starting points, not an exhaustive or up-to-date related-work review.
They overlap with GPU-sharing measurement; IsoTrace currently offers a small,
local paired-run harness, not a new GPU partitioning technique or a validated
benchmark suite.

## Fresh-session DeepSeek review

`tools/deepseek_review.py` starts a new, read-only review each time it runs. It
opens a new Lacuna MCP session, exposes repository listing/reading/search and
read-only Git inspection, then calls OrcaRouter's free DeepSeek V4.1 Flash route
(`deepseek/deepseek-v4.1-flash-free`) through its OpenAI-compatible endpoint. It
does not reuse chat history or modify project files.

Repository snippets returned by the local tools are sent to OrcaRouter for
review, and Lacuna is queried for related work. Common credential patterns are
redacted, but this is best-effort; do not run it on code you cannot share with
those services.

```bash
uv run --with-requirements tools/requirements-review.txt \
  python tools/deepseek_review.py --root .
```

Set `ORCAROUTER_API_KEY` in the process environment before running. The key is
not stored in this repository. Review output goes to standard output; each run
is a fresh API conversation and fresh Lacuna MCP connection.

## License

Apache-2.0. See [LICENSE](LICENSE).

## Responsible disclosure

See [SECURITY.md](SECURITY.md). This repository is for defensive research and
authorized experiments only.
