"""Extract evenly spaced frames from a video file into a dataset folder."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Extract frames from a video file.")
    parser.add_argument("--video", required=True, type=Path, help="Input video (.mp4, etc.)")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/custom/raw"),
        help="Output folder for extracted JPG frames",
    )
    parser.add_argument("--every", type=int, default=10, help="Save 1 frame every N frames")
    parser.add_argument("--max-frames", type=int, default=150, help="Max frames to extract (0 = all)")
    parser.add_argument("--prefix", default="vid", help="Filename prefix")
    parser.add_argument("--jpeg-quality", type=int, default=92, help="JPG quality (1-100)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if not args.video.exists():
        raise SystemExit(f"Video not found: {args.video}")

    args.out.mkdir(parents=True, exist_ok=True)
    cap = cv2.VideoCapture(str(args.video))
    if not cap.isOpened():
        raise SystemExit(f"Could not open video: {args.video}")

    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), args.jpeg_quality]
    frame_idx = 0
    saved = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if frame_idx % max(1, args.every) == 0:
                out_path = args.out / f"{args.prefix}_{saved:04d}.jpg"
                cv2.imwrite(str(out_path), frame, encode_params)
                saved += 1
                if args.max_frames and saved >= args.max_frames:
                    break
            frame_idx += 1
    finally:
        cap.release()

    print(f"Extracted {saved} frames (from {frame_idx} scanned) -> {args.out}")


if __name__ == "__main__":
    main()
