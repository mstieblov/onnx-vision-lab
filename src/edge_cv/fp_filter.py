"""Stage-2 binary crop verifier (drone vs not_drone) via ONNX Runtime.

Takes candidate bounding boxes from the stage-1 detector, crops each patch
from the original BGR frame, runs a lightweight CNN classifier, and drops
boxes scoring below ``threshold``.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import onnxruntime as ort

from edge_cv.detector import DetectionResult


class OnnxCropFilter:
    """Runs a binary ONNX classifier on candidate detector crops."""

    def __init__(
        self,
        model_path: str | Path,
        target_class_id: int = 0,
        input_size: int = 64,
        threshold: float = 0.5,
        intra_op_threads: int = 2,
    ) -> None:
        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Crop filter ONNX model not found: {self.model_path}")

        self.target_class_id = target_class_id
        self.input_size = input_size
        self.threshold = threshold

        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        if intra_op_threads > 0:
            opts.intra_op_num_threads = intra_op_threads

        self.session = ort.InferenceSession(
            str(self.model_path), sess_options=opts, providers=["CPUExecutionProvider"]
        )
        self.input_name = self.session.get_inputs()[0].name
        self.output_name = self.session.get_outputs()[0].name

    def _preprocess_crop(self, crop_bgr: np.ndarray) -> np.ndarray:
        resized = cv2.resize(
            crop_bgr, (self.input_size, self.input_size), interpolation=cv2.INTER_LINEAR
        )
        rgb = cv2.cvtColor(resized, cv2.COLOR_BGR2RGB).astype(np.float32) * (1.0 / 255.0)
        return np.transpose(rgb, (2, 0, 1))[np.newaxis, ...]

    def score_crop(self, frame_bgr: np.ndarray, box_xyxy: np.ndarray) -> float:
        """Return probability [0..1] that ``box_xyxy`` is a true target."""
        h, w = frame_bgr.shape[:2]
        x1 = int(max(0, min(w - 1, round(float(box_xyxy[0])))))
        y1 = int(max(0, min(h - 1, round(float(box_xyxy[1])))))
        x2 = int(max(x1 + 1, min(w, round(float(box_xyxy[2])))))
        y2 = int(max(y1 + 1, min(h, round(float(box_xyxy[3])))))
        crop = frame_bgr[y1:y2, x1:x2]
        tensor = np.ascontiguousarray(self._preprocess_crop(crop))
        logits = np.squeeze(self.session.run([self.output_name], {self.input_name: tensor})[0])
        val = float(logits) if logits.ndim == 0 else float(logits.ravel()[0])
        # Support either raw logit or already-sigmoid probability
        if val < 0.0 or val > 1.0:
            val = float(1.0 / (1.0 + np.exp(-val)))
        return val

    def filter(self, frame_bgr: np.ndarray, det: DetectionResult) -> DetectionResult:
        """Filter ``target_class_id`` detections; leave other classes untouched."""
        if len(det.scores) == 0:
            return det

        keep = np.ones(len(det.scores), dtype=bool)
        for idx, (box, cid) in enumerate(zip(det.boxes_xyxy, det.class_ids)):
            if int(cid) != self.target_class_id:
                continue
            if self.score_crop(frame_bgr, box) < self.threshold:
                keep[idx] = False

        if np.all(keep):
            return det
        return DetectionResult(
            boxes_xyxy=det.boxes_xyxy[keep],
            scores=det.scores[keep],
            class_ids=det.class_ids[keep],
        )
