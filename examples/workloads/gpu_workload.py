"""GPU memory and compute stress workload for multi-tenant isolation benchmarking."""

from __future__ import annotations

import argparse
import time


def main() -> None:
    parser = argparse.ArgumentParser(description="GPU stress workload for multi-tenant isolation benchmarking.")
    parser.add_argument("--mode", choices=["gemm", "memory", "hybrid"], default="gemm", help="Workload kernel type")
    parser.add_argument("--seconds", type=float, default=2.0, help="Target run duration in seconds")
    parser.add_argument("--tensor-dim", type=int, default=4096, help="Square matrix dimension")
    parser.add_argument("--device", type=str, default="cuda:0", help="Target device (e.g. cuda:0 or cpu)")
    args = parser.parse_args()

    try:
        import torch

        has_cuda = torch.cuda.is_available() and "cuda" in args.device
        device = torch.device(args.device if has_cuda else "cpu")
        print(f"Running {args.mode} on {device} for {args.seconds}s...")

        if args.mode in ("gemm", "hybrid"):
            a = torch.randn(args.tensor_dim, args.tensor_dim, device=device, dtype=torch.float32)
            b = torch.randn(args.tensor_dim, args.tensor_dim, device=device, dtype=torch.float32)
        if args.mode in ("memory", "hybrid"):
            buf_size = 64 * 1024 * 1024  # 64M floats = 256MB
            buf = torch.empty(buf_size, device=device, dtype=torch.float32)

        deadline = time.monotonic() + max(0.0, args.seconds)
        ops = 0
        while time.monotonic() < deadline:
            if args.mode == "gemm":
                _ = torch.matmul(a, b)
            elif args.mode == "memory":
                buf.copy_(buf)
            elif args.mode == "hybrid":
                _ = torch.matmul(a, b)
                buf.copy_(buf)
            if has_cuda:
                torch.cuda.synchronize(device)
            ops += 1
        print(f"Completed {ops} iterations on {device}.")
    except ImportError:
        print("PyTorch not installed; running synthetic fallback.")
        deadline = time.monotonic() + max(0.0, args.seconds)
        val = 0
        while time.monotonic() < deadline:
            val = (val * 1664525 + 1013904223) & 0xFFFFFFFF
        print(f"Fallback complete: {val}")


if __name__ == "__main__":
    main()
