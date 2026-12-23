"""Apples-to-apples CPU benchmark: PyTorch eager (.pt) vs ONNX Runtime (.onnx)."""

from __future__ import annotations

import argparse
import os
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort
import psutil


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Compare PyTorch CPU vs ONNX Runtime CPU.")
    parser.add_argument("--pt", required=True, type=Path, help="Path to YOLO .pt checkpoint")
    parser.add_argument("--onnx", required=True, type=Path, help="Path to matching .onnx model")
    parser.add_argument("--imgsz", type=int, default=320, help="Square input size")
    parser.add_argument("--threads", type=int, default=4, help="CPU thread count")
    parser.add_argument("--warmup", type=int, default=15, help="Warmup iterations")
    parser.add_argument("--runs", type=int, default=80, help="Timed iterations")
    return parser.parse_args()


def _stats(times_ms: list[float]) -> tuple[float, float, float]:
    arr = np.array(times_ms, dtype=np.float64)
    return float(np.percentile(arr, 50)), float(np.percentile(arr, 95)), float(1000.0 / arr.mean())


def main() -> None:
    args = parse_args()
    import torch
    from ultralytics import YOLO

    if not args.pt.exists():
        raise SystemExit(f"PT model not found: {args.pt}")
    if not args.onnx.exists():
        raise SystemExit(f"ONNX model not found: {args.onnx}")

    # 1. PyTorch CPU eager (raw fused model forward pass)
    torch.set_num_threads(args.threads)
    yolo = YOLO(str(args.pt))
    pt_model = yolo.model.eval().cpu()
    pt_inp = torch.rand(1, 3, args.imgsz, args.imgsz, dtype=torch.float32)

    with torch.inference_mode():
        for _ in range(args.warmup):
            pt_model(pt_inp)
        pt_times: list[float] = []
        for _ in range(args.runs):
            t0 = time.perf_counter()
            pt_model(pt_inp)
            pt_times.append((time.perf_counter() - t0) * 1000.0)
    pt_rss = psutil.Process(os.getpid()).memory_info().rss / (1024.0 * 1024.0)
    pt_p50, pt_p95, pt_fps = _stats(pt_times)

    # 2. ONNX Runtime CPU
    opts = ort.SessionOptions()
    opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
    opts.intra_op_num_threads = args.threads
    sess = ort.InferenceSession(str(args.onnx), sess_options=opts, providers=["CPUExecutionProvider"])
    inp_name = sess.get_inputs()[0].name
    ort_inp = pt_inp.numpy()

    for _ in range(args.warmup):
        sess.run(None, {inp_name: ort_inp})
    ort_times: list[float] = []
    for _ in range(args.runs):
        t0 = time.perf_counter()
        sess.run(None, {inp_name: ort_inp})
        ort_times.append((time.perf_counter() - t0) * 1000.0)
    ort_p50, ort_p95, ort_fps = _stats(ort_times)

    print(f"Input: (1, 3, {args.imgsz}, {args.imgsz}) float32 | Threads: {args.threads} | Runs: {args.runs}")
    print(f"PyTorch eager (.pt)  : p50={pt_p50:.2f} ms | p95={pt_p95:.2f} ms | {pt_fps:.1f} FPS | size={args.pt.stat().st_size / 1e6:.2f} MB | rss={pt_rss:.1f} MB")
    print(f"ONNX Runtime (.onnx) : p50={ort_p50:.2f} ms | p95={ort_p95:.2f} ms | {ort_fps:.1f} FPS | size={args.onnx.stat().st_size / 1e6:.2f} MB")
    print(f"Speedup (ORT / PT)   : {pt_p50 / ort_p50:.2f}x faster")


if __name__ == "__main__":
    main()
