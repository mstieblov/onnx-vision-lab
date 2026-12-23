"""End-to-end CLI pipeline: capture -> ONNX detect (single or 3-class) -> tracking -> HUD."""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import numpy as np

from edge_cv.detector import DetectionResult, OnnxYoloDetector, StageTimings
from edge_cv.labels import COCO_CLASSES, class_name, load_labels
from edge_cv.motion import CameraMotionEstimator
from edge_cv.noise import apply_rf_noise, denoise_frame
from edge_cv.tracker import TargetTracker, TrackedState, _compute_iou_matrix

# BGR colors per unified class when running 3-class mode (0=drone, 1=person, 2=car)
DEFAULT_CLASS_COLORS: dict[int, tuple[int, int, int]] = {
    0: (0, 220, 120),   # green  (drone)
    1: (255, 210, 0),   # cyan   (person)
    2: (0, 230, 255),   # yellow (car)
}
COAST_COLOR = (0, 140, 255)  # orange


def suppress_drone_over_person_car(
    drone_det: DetectionResult,
    coco_det: DetectionResult,
    iou_threshold: float = 0.25,
) -> DetectionResult:
    """Drop candidate ``drone`` boxes that heavily overlap a confident person/car.

    Mitigates dual-model false positives (e.g. a compact shadow or wheel on a
    car/person triggering a separate 1-class drone model) until replaced by a
    single unified 3-class model.
    """
    if len(drone_det.scores) == 0 or len(coco_det.scores) == 0:
        return drone_det

    iou_mat = _compute_iou_matrix(drone_det.boxes_xyxy, coco_det.boxes_xyxy)
    keep = np.ones(len(drone_det.scores), dtype=bool)
    for i in range(len(drone_det.scores)):
        max_j = int(np.argmax(iou_mat[i]))
        if iou_mat[i, max_j] >= iou_threshold and coco_det.scores[max_j] >= drone_det.scores[i]:
            keep[i] = False

    if np.all(keep):
        return drone_det
    return DetectionResult(
        boxes_xyxy=drone_det.boxes_xyxy[keep],
        scores=drone_det.scores[keep],
        class_ids=drone_det.class_ids[keep],
    )


def _merge_detections(first: DetectionResult, second: DetectionResult) -> DetectionResult:
    if len(first.scores) == 0:
        return second
    if len(second.scores) == 0:
        return first
    return DetectionResult(
        boxes_xyxy=np.concatenate([first.boxes_xyxy, second.boxes_xyxy], axis=0),
        scores=np.concatenate([first.scores, second.scores], axis=0),
        class_ids=np.concatenate([first.class_ids, second.class_ids], axis=0),
    )


def _remap_coco_person_car(det: DetectionResult, min_conf: float) -> DetectionResult:
    """Keep only COCO person (0 -> 1) and car (2 -> 2) above ``min_conf``."""
    keep_mask = np.isin(det.class_ids, [0, 2]) & (det.scores >= min_conf)
    if not np.any(keep_mask):
        return DetectionResult(
            boxes_xyxy=np.empty((0, 4), dtype=np.float32),
            scores=np.empty((0,), dtype=np.float32),
            class_ids=np.empty((0,), dtype=np.int32),
        )
    remapped = np.where(det.class_ids[keep_mask] == 0, 1, 2).astype(np.int32)
    return DetectionResult(
        boxes_xyxy=det.boxes_xyxy[keep_mask],
        scores=det.scores[keep_mask],
        class_ids=remapped,
    )


def draw_hud(
    frame: np.ndarray,
    state: TrackedState,
    fps: float,
    timings: StageTimings,
    labels: tuple[str, ...] = COCO_CLASSES,
) -> np.ndarray:
    """Draw bounding boxes, readable class labels, trails, and stage timings."""
    out = frame.copy()

    for item in state.tracks:
        x1, y1, x2, y2 = [int(round(v)) for v in item.box_xyxy]
        color = COAST_COLOR if item.coasting else DEFAULT_CLASS_COLORS.get(
            item.class_id, (0, 220, 120)
        )
        cv2.rectangle(out, (x1, y1), (x2, y2), color, 2)

        tag = "coast" if item.coasting else f"{item.score:.2f}"
        label = f"#{item.track_id} {class_name(item.class_id, labels)} {tag}"
        cv2.putText(
            out,
            label,
            (x1, max(18, y1 - 6)),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.55,
            color,
            2,
            cv2.LINE_AA,
        )

        for i in range(1, len(item.trail)):
            cv2.line(out, item.trail[i - 1], item.trail[i], color, 2)

    line1 = f"FPS: {fps:.1f} | Total: {timings.total_ms:.1f} ms | Tracks: {len(state)}"
    line2 = (
        f"prep {timings.prep_ms:.1f} | infer {timings.infer_ms:.1f} | "
        f"nms {timings.post_ms:.1f} | track {timings.track_ms:.1f} ms"
    )
    cv2.rectangle(out, (6, 6), (470, 56), (20, 20, 20), -1)
    cv2.putText(
        out, line1, (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA
    )
    cv2.putText(
        out, line2, (12, 48), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 230, 255), 1, cv2.LINE_AA
    )
    return out


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run ONNX detection + tracking pipeline.")
    parser.add_argument("--model", required=True, type=Path, help="Path to primary .onnx model")
    parser.add_argument(
        "--coco-model",
        type=Path,
        default=None,
        help="Optional COCO .onnx model to add 'person' (id=1) and 'car' (id=2) tracking",
    )
    parser.add_argument(
        "--coco-imgsz",
        type=int,
        default=640,
        help="Input size for --coco-model (640 catches small distant people/cars)",
    )
    parser.add_argument(
        "--coco-every",
        type=int,
        default=1,
        help="Run --coco-model every N frames (tracker bridges in between for higher FPS)",
    )
    parser.add_argument(
        "--source",
        required=True,
        help="Path to video file or integer camera index (e.g. 0)",
    )
    parser.add_argument("--imgsz", type=int, default=320, help="Square model input size")
    parser.add_argument("--conf", type=float, default=0.50, help="High confidence threshold (spawn track)")
    parser.add_argument(
        "--low-conf",
        type=float,
        default=0.25,
        help="Low confidence threshold (keep confirmed track alive under noise)",
    )
    parser.add_argument("--iou", type=float, default=0.45, help="NMS IoU threshold")
    parser.add_argument("--min-hits", type=int, default=3, help="Consecutive hits to confirm a track")
    parser.add_argument("--lost-buffer", type=int, default=8, help="Max frames to coast a lost track")
    parser.add_argument(
        "--rf-noise",
        type=float,
        default=0.0,
        help="Simulate RF/analog noise intensity [0.0..1.0]",
    )
    parser.add_argument(
        "--denoise",
        choices=["none", "median", "gaussian"],
        default="none",
        help="Optional fast denoise filter before detection",
    )
    parser.add_argument(
        "--no-cmc",
        action="store_true",
        help="Disable global camera-motion compensation (optical flow)",
    )
    parser.add_argument(
        "--threads",
        type=int,
        default=0,
        help="ONNX Runtime intra_op_num_threads (0 = default)",
    )
    parser.add_argument(
        "--labels",
        type=str,
        default=None,
        help="Optional YOLO data.yaml or .txt file with custom class names",
    )
    parser.add_argument("--output", type=Path, default=None, help="Optional output .mp4 path")
    parser.add_argument("--show", action="store_true", help="Display live OpenCV window")
    parser.add_argument("--max-frames", type=int, default=0, help="Stop after N frames (0 = all)")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    source: int | str = int(args.source) if args.source.isdigit() else args.source

    cap = cv2.VideoCapture(source)
    if not cap.isOpened():
        raise SystemExit(f"Could not open video source: {args.source}")

    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))

    writer = None
    if args.output is not None:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(str(args.output), fourcc, src_fps, (width, height))

    min_conf = min(args.conf, args.low_conf)
    detector = OnnxYoloDetector(
        args.model,
        imgsz=args.imgsz,
        conf_threshold=min_conf,
        iou_threshold=args.iou,
        intra_op_threads=args.threads,
    )
    coco_detector = (
        OnnxYoloDetector(
            args.coco_model,
            imgsz=args.coco_imgsz,
            conf_threshold=min_conf,
            iou_threshold=args.iou,
            intra_op_threads=args.threads,
        )
        if args.coco_model is not None
        else None
    )

    tracker = TargetTracker(
        track_activation_threshold=args.conf,
        track_maintain_threshold=args.low_conf,
        min_hits=args.min_hits,
        lost_track_buffer=args.lost_buffer,
    )

    labels = load_labels(args.labels) if args.coco_model is None else ("drone", "person", "car")
    cmc = None if args.no_cmc else CameraMotionEstimator(work_width=320)

    rng = np.random.default_rng(42)

    frame_times_ms: list[float] = []
    confirmed_frames = 0
    green_frames = 0
    counts_by_class: dict[str, int] = {name: 0 for name in labels}
    frame_idx = 0

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            if args.rf_noise > 0.0:
                frame = apply_rf_noise(frame, args.rf_noise, rng)
            if args.denoise != "none":
                frame = denoise_frame(frame, args.denoise)

            det, det_timings = detector.detect_timed(frame)
            prep_ms = det_timings.prep_ms
            infer_ms = det_timings.infer_ms
            post_ms = det_timings.post_ms

            active_classes: set[int] | None = None
            if coco_detector is not None:
                if frame_idx % max(1, args.coco_every) == 0:
                    c_det, c_timings = coco_detector.detect_timed(frame)
                    c_det = _remap_coco_person_car(c_det, min_conf)
                    det = suppress_drone_over_person_car(det, c_det)
                    det = _merge_detections(det, c_det)
                    prep_ms += c_timings.prep_ms
                    infer_ms += c_timings.infer_ms
                    post_ms += c_timings.post_ms
                    active_classes = {0, 1, 2}
                else:
                    active_classes = {0}

            camera_shift = cmc.estimate(frame) if cmc is not None else (0.0, 0.0)
            t_track0 = time.perf_counter()
            state = tracker.update(det, active_classes=active_classes, camera_shift=camera_shift)
            track_ms = (time.perf_counter() - t_track0) * 1000.0

            if len(state) > 0:
                confirmed_frames += 1
                if any(not t.coasting for t in state.tracks):
                    green_frames += 1
                for t in state.tracks:
                    cname = class_name(t.class_id, labels)
                    counts_by_class[cname] = counts_by_class.get(cname, 0) + 1

            timings = StageTimings(
                prep_ms=prep_ms,
                infer_ms=infer_ms,
                post_ms=post_ms,
                track_ms=track_ms,
            )
            dt_ms = timings.total_ms
            frame_times_ms.append(dt_ms)

            fps = 1000.0 / dt_ms if dt_ms > 0 else 0.0
            if writer is not None or args.show:
                annotated = draw_hud(frame, state, fps, timings, labels)
                if writer is not None:
                    writer.write(annotated)
                if args.show:
                    cv2.imshow("edge-cv", annotated)
                    if cv2.waitKey(1) & 0xFF == ord("q"):
                        break

            frame_idx += 1
            if args.max_frames and frame_idx >= args.max_frames:
                break
    finally:
        cap.release()
        if writer is not None:
            writer.release()
        if args.show:
            cv2.destroyAllWindows()

    if frame_times_ms:
        arr = np.array(frame_times_ms, dtype=np.float64)
        print(f"Processed  : {len(arr)} frames")
        print(f"Active lock: {green_frames}/{len(arr)} ({100.0 * green_frames / len(arr):.1f}%)")
        print(f"Any track  : {confirmed_frames}/{len(arr)} ({100.0 * confirmed_frames / len(arr):.1f}%)")
        if args.coco_model is not None:
            print(f"Track hits : {counts_by_class}")
        print(f"Latency p50: {np.percentile(arr, 50):.2f} ms")
        print(f"Latency p95: {np.percentile(arr, 95):.2f} ms")
        print(f"Mean FPS   : {1000.0 / arr.mean():.1f}")


if __name__ == "__main__":
    main()
