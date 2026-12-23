"""Split labeled YOLO images (.jpg/.png) and matching .txt labels into train/val."""

from __future__ import annotations

import argparse
import random
import shutil
from pathlib import Path

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Split raw images+labels into train/val.")
    parser.add_argument("--images", type=Path, default=Path("data/custom/raw"))
    parser.add_argument("--labels", type=Path, default=Path("data/custom/raw"))
    parser.add_argument("--out", type=Path, default=Path("data/custom"))
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=42)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    images = sorted(p for p in args.images.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        raise SystemExit(f"No images found in {args.images}")

    rng = random.Random(args.seed)
    rng.shuffle(images)

    n_val = max(1, int(round(len(images) * args.val_ratio))) if len(images) > 1 else 0
    splits = {"val": images[:n_val], "train": images[n_val:]}

    for split, items in splits.items():
        img_dir = args.out / "images" / split
        lbl_dir = args.out / "labels" / split
        img_dir.mkdir(parents=True, exist_ok=True)
        lbl_dir.mkdir(parents=True, exist_ok=True)

        for img_path in items:
            shutil.copy2(img_path, img_dir / img_path.name)
            lbl_path = args.labels / f"{img_path.stem}.txt"
            if lbl_path.exists():
                shutil.copy2(lbl_path, lbl_dir / lbl_path.name)
            else:
                # Empty label file treats frame as a negative/background example
                (lbl_dir / f"{img_path.stem}.txt").write_text("")

    print(f"Split {len(images)} images -> train: {len(splits['train'])}, val: {len(splits['val'])}")
    print(f"Dataset ready at: {args.out}")


if __name__ == "__main__":
    main()
