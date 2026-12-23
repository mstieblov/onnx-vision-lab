"""Raw ONNX Runtime object detector (YOLOv8/v11 output format).

Implements letterboxing, normalization, and NMS directly with NumPy + OpenCV
so inference has zero Ultralytics runtime overhead and runs cleanly on edge CPUs.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import time
from typing import Sequence

import cv2
import numpy as np
import onnxruntime as ort


@dataclass(frozen=True)
class DetectionResult:
    """Standardized detection batch returned by :class:`OnnxYoloDetector`."""

    boxes_xyxy: np.ndarray  # (N, 4) float32 in original frame coordinates
    scores: np.ndarray  # (N,) float32
    class_ids: np.ndarray  # (N,) int32


@dataclass(frozen=True)
class StageTimings:
    """Per-stage latency breakdown (milliseconds) for one frame."""

    prep_ms: float
    infer_ms: float
    post_ms: float
    track_ms: float = 0.0

    @property
    def total_ms(self) -> float:
        return self.prep_ms + self.infer_ms + self.post_ms + self.track_ms


def letterbox(
    image: np.ndarray,
    new_shape: int | tuple[int, int] = 640,
    color: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Resize image preserving aspect ratio with constant padding.

    Returns (padded_image, scale_ratio, (pad_w, pad_h)).
    """
    h, w = image.shape[:2]
    target_h, target_w = (new_shape, new_shape) if isinstance(new_shape, int) else new_shape

    ratio = min(target_w / w, target_h / h)
    resized_w, resized_h = int(round(w * ratio)), int(round(h * ratio))
    pad_w = (target_w - resized_w) / 2.0
    pad_h = (target_h - resized_h) / 2.0

    if (w, h) != (resized_w, resized_h):
        image = cv2.resize(image, (resized_w, resized_h), interpolation=cv2.INTER_LINEAR)

    top, bottom = int(round(pad_h - 0.1)), int(round(pad_h + 0.1))
    left, right = int(round(pad_w - 0.1)), int(round(pad_w + 0.1))
    padded = cv2.copyMakeBorder(
        image, top, bottom, left, right, cv2.BORDER_CONSTANT, value=color
    )
    return padded, ratio, (pad_w, pad_h)


class OnnxYoloDetector:
    """Lightweight ONNX Runtime wrapper for single-output YOLOv8/v11 detectors.

    Expects model output shape ``(1, 4 + num_classes, num_anchors)`` or
    ``(1, num_anchors, 4 + num_classes)``.
    """

    def __init__(
        self,
        model_path: str | Path,
        imgsz: int = 640,
        conf_threshold: float = 0.25,
        iou_threshold: float = 0.45,
        providers: Sequence[str] | None = None,
        intra_op_threads: int = 0,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"ONNX model not found: {self.model_path}")

        self.imgsz = imgsz
        self.conf_threshold = conf_threshold
        self.iou_threshold = iou_threshold

        sess_opts = ort.SessionOptions()
        sess_opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if intra_op_threads > 0:
            sess_opts.intra_op_num_threads = intra_op_threads

        available = ort.get_available_providers()
        selected = list(providers) if providers else ["CPUExecutionProvider"]
        selected = [p for p in selected if p in available] or available

        self.session = ort.InferenceSession(
            str(self.model_path), sess_options=sess_opts, providers=selected
        )
        self.input_name = self.session.get_inputs()[0].name
        self.input_type = self.session.get_inputs()[0].type
        self.output_name = self.session.get_outputs()[0].name
        self.active_providers = self.session.get_providers()

    def preprocess(
        self, frame_bgr: np.ndarray
    ) -> tuple[np.ndarray, float, tuple[float, float]]:
        """Convert BGR frame to NCHW float tensor ready for ONNX Runtime."""
        padded, ratio, pad = letterbox(frame_bgr, self.imgsz)
        rgb = cv2.cvtColor(padded, cv2.COLOR_BGR2RGB)
        tensor = rgb.astype(np.float32) * (1.0 / 255.0)
        tensor = np.transpose(tensor, (2, 0, 1))[np.newaxis, ...]  # NCHW
        if "float16" in self.input_type:
            tensor = tensor.astype(np.float16)
        return np.ascontiguousarray(tensor), ratio, pad

    def postprocess(
        self,
        raw_output: np.ndarray,
        orig_shape: tuple[int, int],
        ratio: float,
        pad: tuple[float, float],
    ) -> DetectionResult:
        """Decode raw YOLO output tensor into xyxy boxes in original frame space."""
        preds = np.squeeze(raw_output, axis=0)
        if preds.ndim != 2:
            raise ValueError(f"Unexpected output shape: {raw_output.shape}")

        # Ensure shape is (num_anchors, 4 + num_classes)
        if preds.shape[0] < preds.shape[1]:
            preds = preds.T

        if preds.shape[1] < 5:
            raise ValueError(f"Expected >=5 columns (xywh + classes), got {preds.shape[1]}")

        xywh = preds[:, :4]
        class_scores = preds[:, 4:]
        class_ids = np.argmax(class_scores, axis=1)
        scores = class_scores[np.arange(len(class_scores)), class_ids]

        mask = scores >= self.conf_threshold
        if not np.any(mask):
            return DetectionResult(
                boxes_xyxy=np.empty((0, 4), dtype=np.float32),
                scores=np.empty((0,), dtype=np.float32),
                class_ids=np.empty((0,), dtype=np.int32),
            )

        xywh = xywh[mask]
        scores = scores[mask].astype(np.float32)
        class_ids = class_ids[mask].astype(np.int32)

        # Convert center xywh -> top-left xywh for cv2.dnn.NMSBoxes
        tl_x = xywh[:, 0] - xywh[:, 2] / 2.0
        tl_y = xywh[:, 1] - xywh[:, 3] / 2.0
        boxes_tlwh = np.stack([tl_x, tl_y, xywh[:, 2], xywh[:, 3]], axis=1).tolist()

        keep = cv2.dnn.NMSBoxes(
            boxes_tlwh, scores.tolist(), self.conf_threshold, self.iou_threshold
        )
        if len(keep) == 0:
            return DetectionResult(
                boxes_xyxy=np.empty((0, 4), dtype=np.float32),
                scores=np.empty((0,), dtype=np.float32),
                class_ids=np.empty((0,), dtype=np.int32),
            )

        keep_idx = np.array(keep, dtype=np.int32).reshape(-1)
        xywh = xywh[keep_idx]
        scores = scores[keep_idx]
        class_ids = class_ids[keep_idx]

        # Undo letterbox padding & scaling
        pad_w, pad_h = pad
        h_orig, w_orig = orig_shape
        x1 = np.clip((xywh[:, 0] - xywh[:, 2] / 2.0 - pad_w) / ratio, 0, w_orig)
        y1 = np.clip((xywh[:, 1] - xywh[:, 3] / 2.0 - pad_h) / ratio, 0, h_orig)
        x2 = np.clip((xywh[:, 0] + xywh[:, 2] / 2.0 - pad_w) / ratio, 0, w_orig)
        y2 = np.clip((xywh[:, 1] + xywh[:, 3] / 2.0 - pad_h) / ratio, 0, h_orig)

        boxes_xyxy = np.stack([x1, y1, x2, y2], axis=1).astype(np.float32)
        return DetectionResult(boxes_xyxy=boxes_xyxy, scores=scores, class_ids=class_ids)

    def detect(self, frame_bgr: np.ndarray) -> DetectionResult:
        """Run full preprocess -> ONNX inference -> postprocess on one BGR frame."""
        det, _ = self.detect_timed(frame_bgr)
        return det

    def detect_timed(self, frame_bgr: np.ndarray) -> tuple[DetectionResult, StageTimings]:
        """Run detection and return both detections and per-stage timings (ms)."""
        t0 = time.perf_counter()
        tensor, ratio, pad = self.preprocess(frame_bgr)
        t1 = time.perf_counter()
        raw = self.session.run([self.output_name], {self.input_name: tensor})[0]
        t2 = time.perf_counter()
        det = self.postprocess(raw, frame_bgr.shape[:2], ratio, pad)
        t3 = time.perf_counter()
        timings = StageTimings(
            prep_ms=(t1 - t0) * 1000.0,
            infer_ms=(t2 - t1) * 1000.0,
            post_ms=(t3 - t2) * 1000.0,
        )
        return det, timings
