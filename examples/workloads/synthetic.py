"""Portable CPU activity generator for exercising the co-run harness."""

from __future__ import annotations

import argparse
import time


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--seconds", type=float, default=1.0)
    args = parser.parse_args()
    deadline = time.monotonic() + max(0.0, args.seconds)
    value = 0
    while time.monotonic() < deadline:
        value = (value * 1664525 + 1013904223) & 0xFFFFFFFF
    print(value)


if __name__ == "__main__":
    main()
