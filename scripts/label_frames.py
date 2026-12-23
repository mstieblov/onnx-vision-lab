"""Fast local YOLO bounding-box labeler (single class 0 by default).

Controls:
    Mouse drag : draw bounding box
    n / SPACE  : save label (.txt) and move to next image (empty = negative frame)
    b          : go back to previous image
    d          : copy boxes from previous image (handy for sequential captures)
    u          : undo last box
    c          : clear all boxes on current image
    q          : save current and quit (resumes at first unlabeled image)
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

IMAGE_EXTS = {".jpg", ".jpeg", ".png", ".bmp", ".webp"}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Simple OpenCV YOLO box labeler.")
    parser.add_argument("--dir", type=Path, default=Path("data/custom/raw"))
    parser.add_argument("--class-id", type=int, default=0)
    parser.add_argument("--class-name", default="drone")
    parser.add_argument("--restart", action="store_true", help="Start from image 0")
    return parser.parse_args()


def load_yolo_boxes(lbl_path: Path, w: int, h: int) -> list[tuple[int, int, int, int]]:
    if not lbl_path.exists():
        return []
    boxes: list[tuple[int, int, int, int]] = []
    for line in lbl_path.read_text(encoding="utf-8").splitlines():
        parts = line.strip().split()
        if len(parts) != 5:
            continue
        _, cx, cy, bw, bh = map(float, parts)
        x1 = int(round((cx - bw / 2.0) * w))
        y1 = int(round((cy - bh / 2.0) * h))
        x2 = int(round((cx + bw / 2.0) * w))
        y2 = int(round((cy + bh / 2.0) * h))
        boxes.append((max(0, x1), max(0, y1), min(w - 1, x2), min(h - 1, y2)))
    return boxes


def save_yolo_boxes(
    lbl_path: Path, boxes: list[tuple[int, int, int, int]], w: int, h: int, class_id: int
) -> None:
    lines: list[str] = []
    for x1, y1, x2, y2 in boxes:
        lx1, lx2 = min(x1, x2), max(x1, x2)
        ly1, ly2 = min(y1, y2), max(y1, y2)
        if (lx2 - lx1) < 3 or (ly2 - ly1) < 3:
            continue
        cx = ((lx1 + lx2) / 2.0) / w
        cy = ((ly1 + ly2) / 2.0) / h
        bw = (lx2 - lx1) / w
        bh = (ly2 - ly1) / h
        lines.append(f"{class_id} {cx:.6f} {cy:.6f} {bw:.6f} {bh:.6f}")
    lbl_path.write_text("\n".join(lines) + ("\n" if lines else ""), encoding="utf-8")


def main() -> None:
    args = parse_args()
    images = sorted(p for p in args.dir.iterdir() if p.suffix.lower() in IMAGE_EXTS)
    if not images:
        raise SystemExit(f"No images found in {args.dir}")

    idx = 0
    if not args.restart:
        for i, p in enumerate(images):
            if not (args.dir / f"{p.stem}.txt").exists():
                idx = i
                break

    drawing = False
    start_pt = (0, 0)
    curr_pt = (0, 0)
    boxes: list[tuple[int, int, int, int]] = []
    prev_boxes: list[tuple[int, int, int, int]] = []

    win = "label-frames"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    cv2.resizeWindow(win, 1280, 720)

    def on_mouse(event: int, x: int, y: int, flags: int, param: object) -> None:
        nonlocal drawing, start_pt, curr_pt, boxes
        if event == cv2.EVENT_LBUTTONDOWN:
            drawing = True
            start_pt = (x, y)
            curr_pt = (x, y)
        elif event == cv2.EVENT_MOUSEMOVE and drawing:
            curr_pt = (x, y)
        elif event == cv2.EVENT_LBUTTONUP and drawing:
            drawing = False
            curr_pt = (x, y)
            if abs(curr_pt[0] - start_pt[0]) >= 4 and abs(curr_pt[1] - start_pt[1]) >= 4:
                boxes.append((start_pt[0], start_pt[1], curr_pt[0], curr_pt[1]))

    cv2.setMouseCallback(win, on_mouse)

    while 0 <= idx < len(images):
        img_path = images[idx]
        lbl_path = args.dir / f"{img_path.stem}.txt"
        img = cv2.imread(str(img_path))
        if img is None:
            idx += 1
            continue
        h, w = img.shape[:2]
        boxes = load_yolo_boxes(lbl_path, w, h)

        while True:
            view = img.copy()
            for x1, y1, x2, y2 in boxes:
                cv2.rectangle(view, (x1, y1), (x2, y2), (0, 220, 120), 2)
                cv2.putText(
                    view,
                    args.class_name,
                    (min(x1, x2), max(16, min(y1, y2) - 5)),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.5,
                    (0, 220, 120),
                    1,
                    cv2.LINE_AA,
                )
            if drawing:
                cv2.rectangle(view, start_pt, curr_pt, (0, 180, 255), 2)

            cv2.rectangle(view, (6, 6), (w - 6, 40), (20, 20, 20), -1)
            cv2.putText(
                view,
                f"[{idx + 1}/{len(images)}] boxes={len(boxes)} | n/SPACE:save+next  b:back  d:prev-box  u:undo  c:clear  q:quit",
                (12, 28),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.48,
                (255, 255, 255),
                1,
                cv2.LINE_AA,
            )
            cv2.imshow(win, view)

            key = cv2.waitKey(20) & 0xFF
            if key in (ord("n"), ord(" "), 13):
                save_yolo_boxes(lbl_path, boxes, w, h, args.class_id)
                prev_boxes = list(boxes)
                idx += 1
                break
            elif key == ord("b"):
                save_yolo_boxes(lbl_path, boxes, w, h, args.class_id)
                idx = max(0, idx - 1)
                break
            elif key == ord("d") and prev_boxes:
                boxes = list(prev_boxes)
            elif key == ord("u") and boxes:
                boxes.pop()
            elif key == ord("c"):
                boxes.clear()
            elif key == ord("q"):
                save_yolo_boxes(lbl_path, boxes, w, h, args.class_id)
                cv2.destroyAllWindows()
                print(f"Saved and stopped at image {idx + 1}/{len(images)}.")
                return

    cv2.destroyAllWindows()
    print(f"Finished labeling {len(images)} images in {args.dir}.")


if __name__ == "__main__":
    main()
