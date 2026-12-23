"""Dynamic INT8 quantization helper for ONNX Runtime CPU deployment."""

from __future__ import annotations

import argparse
from pathlib import Path

from onnxruntime.quantization import QuantType, quantize_dynamic


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Quantize an ONNX model to INT8 (dynamic).")
    parser.add_argument("--input", required=True, type=Path, help="Input FP32 .onnx path")
    parser.add_argument("--output", required=True, type=Path, help="Output INT8 .onnx path")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.input.exists():
        raise SystemExit(f"Input model not found: {args.input}")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    quantize_dynamic(
        model_input=str(args.input),
        model_output=str(args.output),
        weight_type=QuantType.QUInt8,
    )

    in_mb = args.input.stat().st_size / (1024.0 * 1024.0)
    out_mb = args.output.stat().st_size / (1024.0 * 1024.0)
    ratio = in_mb / out_mb if out_mb > 0 else 0.0
    print(f"Quantized: {args.input.name} ({in_mb:.2f} MB) -> {args.output.name} ({out_mb:.2f} MB, {ratio:.2f}x smaller)")


if __name__ == "__main__":
    main()
