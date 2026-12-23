"""Capture frames from a webcam or video file for building a small custom dataset.

Controls (when --show is enabled, default):
    SPACE : capture current frame immediately
    a     : toggle auto-capture mode (uses --interval-sec)
    q     : quit
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Capture dataset frames from a camera.")
    parser.add_argument("--source", default="4", help="Camera index (e.g. 4) or video path")
    parser.add_argument(
        "--out",
        type=Path,
        default=Path("data/custom/raw"),
        help="Output directory for captured JPG frames",
    )
    parser.add_argument("--prefix", default="frame", help="Filename prefix")
    parser.add_argument(
        "--interval-sec",
        type=float,
        default=0.5,
        help="Seconds between captures when auto-capture is enabled",
    )
    parser.add_argument("--jpeg-quality", type=int, default=92, help="JPG quality (1-100)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source: int | str = int(args.source) if args.source.isdigit() else args.source
    args.out.mkdir(parents=True, exist_ok=True)

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open source: {args.source}")

    auto = False
    saved = 0
    last_save = 0.0
    encode_params = [int(cv2.IMWRITE_JPEG_QUALITY), args.jpeg_quality]

    print(f"Saving frames to: {args.out}")
    print("Controls: SPACE = snap | a = auto-capture | q = quit")

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            now = time.monotonic()
            if auto and (now - last_save) >= args.interval_sec:
                path = args.out / f"{args.prefix}_{int(time.time() * 1000)}_{saved:04d}.jpg"
                cv2.imwrite(str(path), frame, encode_params)
                saved += 1
                last_save = now

            preview = frame.copy()
            mode = "AUTO" if auto else "MANUAL"
            cv2.rectangle(preview, (6, 6), (360, 42), (20, 20, 20), -1)
            cv2.putText(
                preview,
                f"Mode: {mode} | Saved: {saved}  [SPACE/a/q]",
                (12, 30),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (0, 220, 120) if auto else (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow("capture-frames", preview)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                break
            elif key == ord("a"):
                auto = not auto
                last_save = 0.0
            elif key == ord(" "):
                path = args.out / f"{args.prefix}_{int(time.time() * 1000)}_{saved:04d}.jpg"
                cv2.imwrite(str(path), frame, encode_params)
                saved += 1
                last_save = now
    finally:
        cap.release()
        cv2.destroyAllWindows()

    print(f"Done. Saved {saved} frames to {args.out}")


if __name__ == "__main__":
    main()
