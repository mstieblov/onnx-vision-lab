"""CLI benchmark for measuring ONNX Runtime CPU latency, FPS, and RAM."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import psutil


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Benchmark an ONNX model on CPU.")
    parser.add_argument("--model", required=True, type=Path, help="Path to .onnx model")
    parser.add_argument("--imgsz", type=int, default=640, help="Square input size")
    parser.add_argument("--warmup", type=int, default=15, help="Warmup iterations")
    parser.add_argument("--runs", type=int, default=100, help="Timed iterations")
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="intra_op_num_threads (0 = ORT default)",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.model.exists():
        raise SystemExit(f"Model not found: {args.model}")

    sess_opts = ort.SessionOptions()
    sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    if args.threads > 0:
        sess_opts.intra_op_num_threads = args.threads

    session = ort.InferenceSession(
        str(args.model),
        sess_options=sess_opts,
        providers=["CPUExecutionProvider"],
    )
    inp = session.get_inputs()[0]
    dtype = np.float16 if "float16" in inp.type else np.float32
    dummy = np.random.rand(1, 3, args.imgsz, args.imgsz).astype(dtype)

    for _ in range(args.warmup):
        session.run(None, {inp.name: dummy})

    times_ms: list[float] = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        session.run(None, {inp.name: dummy})
        times_ms.append((time.perf_counter() - t0) * 1000.0)

    arr = np.array(times_ms, dtype=np.float64)
    rss_mb = psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)
    size_mb = args.model.stat().st_size / (1024.0 * 1024.0)

    print(f"Model      : {args.model.name} ({size_mb:.2f} MB)")
    print(f"Input      : (1, 3, {args.imgsz}, {args.imgsz}) {dtype.__name__}")
    print(f"Providers  : {session.get_providers()}")
    print(f"Threads    : {args.threads or 'default'}")
    print(f"Latency p50: {np.percentile(arr, 50):.2f} ms")
    print(f"Latency p95: {np.percentile(arr, 95):.2f} ms")
    print(f"Mean / FPS : {arr.mean():.2f} ms  ({1000.0 / arr.mean():.1f} FPS)")
    print(f"Peak RSS   : {rss_mb:.1f} MB")


if __name__ == "__main__":
    main()
