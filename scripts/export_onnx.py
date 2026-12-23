"""Export a trained YOLO .pt checkpoint to a static ONNX model.

Requires optional dependencies:
    uv sync --extra export
"""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Export YOLO .pt weights to ONNX.")
    parser.add_argument("--weights", required=True, type=str, help="Path or model name (e.g. yolo11n.pt)")
    parser.add_argument("--imgsz", type=int, default=640, help="Square export resolution")
    parser.add_argument("--opset", type=int, default=17, help="ONNX opset version")
    parser.add_argument("--simplify", action="store_true", help="Run onnxsim simplification if installed")
    parser.add_argument("--out", type=Path, default=None, help="Optional destination path for .onnx file")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    try:
        from ultralytics import YOLO
    except ImportError as exc:
        raise SystemExit(
            "Missing export dependencies. Run: uv sync --extra export"
        ) from exc

    model = YOLO(args.weights)
    exported = Path(
        model.export(
            format="onnx",
            imgsz=args.imgsz,
            opset=args.opset,
            simplify=args.simplify,
            dynamic=False,
        )
    )

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(exported, args.out)
        print(f"Saved ONNX model to: {args.out}")
    else:
        print(f"Exported ONNX model: {exported}")


if __name__ == "__main__":
    main()
