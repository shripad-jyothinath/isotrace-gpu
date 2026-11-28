"""Portable CPU activity generator for exercising the co-run harness."""

from __future__ import annotations

import argparse
import json
import time


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--iterations", type=int, default=10_000_000)
    args = parser.parse_args()
    if args.iterations < 1:
        parser.error("--iterations must be >= 1")
    started = time.perf_counter()
    value = 0
    for _ in range(args.iterations):
        value = (value * 1664525 + 1013904223) & 0xFFFFFFFF
    elapsed_ms = (time.perf_counter() - started) * 1000
    print(json.dumps({"isotrace": {"work_units": args.iterations, "work_elapsed_ms": round(elapsed_ms, 3), "throughput": args.iterations / (elapsed_ms / 1000)}, "result": value}))


if __name__ == "__main__":
    main()
