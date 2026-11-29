"""Portable CPU activity generator for exercising the co-run harness."""

from __future__ import annotations

import argparse
import json
import os
import time


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=10_000_000)
    parser.add_argument("--pin-to-first-allowed-cpu", action="store_true")
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be >= 1")
    affinity = None
    if args.pin_to_first_allowed_cpu:
        if not hasattr(os, "sched_getaffinity") or not hasattr(os, "sched_setaffinity"):
            parser.error("CPU affinity control is unavailable on this platform")
        affinity = [min(os.sched_getaffinity(0))]
        os.sched_setaffinity(0, set(affinity))
    started = time.perf_counter()
    value = 0
    for _ in range(args.iterations):
        value = (value * 1664525 + 1013904223) & 0xFFFFFFFF
    ended = time.perf_counter()
    elapsed_ms = (ended - started) * 1000
    print(json.dumps({"isotrace": {
        "work_units": args.iterations, "work_units_kind": "lcg_steps",
        "work_elapsed_ms": round(elapsed_ms, 3), "throughput": args.iterations / (elapsed_ms / 1000),
        "work_started_monotonic_ms": started * 1000, "work_ended_monotonic_ms": ended * 1000,
        "execution_backend": "cpu", "cpu_affinity": affinity,
    }, "result": value}))


if __name__ == "__main__":
    main()
