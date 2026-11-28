"""GPU memory and compute stress workload for multi-tenant isolation benchmarking."""

from __future__ import annotations

import argparse
import json
import time


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU stress workload for multi-tenant isolation benchmarking.")
    parser.add_argument("--mode", choices=["gemm", "memory", "hybrid"], default="gemm", help="Workload kernel type")
    parser.add_argument("--iterations", type=int, default=10, help="Fixed number of measured work iterations")
    parser.add_argument("--tensor-dim", type=int, default=4096, help="Square matrix dimension")
    parser.add_argument("--device", type=str, default="cuda:0", help="Target device (e.g. cuda:0 or cpu)")
    args = parser.parse_args()

    if args.iterations < 1:
        parser.error("--iterations must be >= 1")
    try:
        import torch

        has_cuda = torch.cuda.is_available() and "cuda" in args.device
        device = torch.device(args.device if has_cuda else "cpu")
        if args.mode in ("gemm", "hybrid"):
            a = torch.randn(args.tensor_dim, args.tensor_dim, device=device, dtype=torch.float32)
            b = torch.randn(args.tensor_dim, args.tensor_dim, device=device, dtype=torch.float32)
        if args.mode in ("memory", "hybrid"):
            buf_size = 64 * 1024 * 1024  # 64M floats = 256MB
            src = torch.empty(buf_size, device=device, dtype=torch.float32)
            dst = torch.empty_like(src)
            src.fill_(1.0)
        if has_cuda:
            torch.cuda.synchronize(device)
        started = time.perf_counter()
        for _ in range(args.iterations):
            if args.mode == "gemm":
                _ = torch.matmul(a, b)
            elif args.mode == "memory":
                dst.copy_(src)
            elif args.mode == "hybrid":
                _ = torch.matmul(a, b)
                dst.copy_(src)
        if has_cuda:
            torch.cuda.synchronize(device)
        elapsed_ms = (time.perf_counter() - started) * 1000
        units = args.iterations * (2 * args.tensor_dim ** 3 if args.mode == "gemm" else 1)
        print(json.dumps({"isotrace": {"work_units": units, "work_elapsed_ms": round(elapsed_ms, 3), "throughput": units / (elapsed_ms / 1000)}, "device": str(device), "mode": args.mode}))
    except ImportError:
        print("PyTorch not installed; running fixed-work synthetic fallback.")
        started = time.perf_counter()
        val = 0
        for _ in range(args.iterations * 100_000):
            val = (val * 1664525 + 1013904223) & 0xFFFFFFFF
        elapsed_ms = (time.perf_counter() - started) * 1000
        units = args.iterations * 100_000
        print(json.dumps({"isotrace": {"work_units": units, "work_elapsed_ms": round(elapsed_ms, 3), "throughput": units / (elapsed_ms / 1000)}, "fallback_value": val}))


if __name__ == "__main__":
    main()
