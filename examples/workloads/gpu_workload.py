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
    except ImportError as exc:
        parser.error(f"PyTorch is required for this workload: {exc}")
    try:
        device = torch.device(args.device)
    except (RuntimeError, ValueError) as exc:
        parser.error(f"invalid --device: {exc}")
    has_cuda = device.type == "cuda"
    if has_cuda and not torch.cuda.is_available():
        parser.error("CUDA was requested but is unavailable; refusing to report a CPU run as GPU work")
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
        else:
            _ = torch.matmul(a, b)
            dst.copy_(src)
    if has_cuda:
        torch.cuda.synchronize(device)
    ended = time.perf_counter()
    elapsed_ms = (ended - started) * 1000
    if args.mode == "gemm":
        units, unit_kind = args.iterations * 2 * args.tensor_dim ** 3, "flops"
    elif args.mode == "memory":
        units, unit_kind = args.iterations * 2 * buf_size * 4, "bytes_transferred"
    else:
        units, unit_kind = args.iterations, "mixed_iterations"
    print(json.dumps({"isotrace": {
        "work_units": units, "work_units_kind": unit_kind,
        "work_elapsed_ms": round(elapsed_ms, 3), "throughput": units / (elapsed_ms / 1000),
        "work_started_monotonic_ms": started * 1000, "work_ended_monotonic_ms": ended * 1000,
        "device": str(device), "execution_backend": "cuda" if has_cuda else "cpu",
    }, "mode": args.mode}))


if __name__ == "__main__":
    main()
