"""Unit tests for detector preprocessing and postprocessing."""

from __future__ import annotations

import numpy as np

from edge_cv.detector import OnnxYoloDetector, letterbox


def test_letterbox_preserves_square_output_and_ratio() -> None:
    frame = np.zeros((360, 640, 3), dtype=np.uint8)
    padded, ratio, (pad_w, pad_h) = letterbox(frame, 320)

    assert padded.shape == (320, 320, 3)
    assert np.isclose(ratio, 0.5)
    assert np.isclose(pad_w, 0.0)
    assert np.isclose(pad_h, 70.0)


def test_postprocess_handles_single_class_and_unletterboxes() -> None:
    # Build a dummy detector instance bypassing ONNX session loading
    det = OnnxYoloDetector.__new__(OnnxYoloDetector)
    det.conf_threshold = 0.4
    det.iou_threshold = 0.45

    # Original frame 640x360 letterboxed to 320x320 -> ratio=0.5, pad=(0, 70)
    # Center (160, 160), size (40, 40) in 320x320 maps to center (320, 180), size (80, 80)
    raw = np.zeros((1, 5, 8), dtype=np.float32)
    # High-conf detection
    raw[0, :, 0] = [160.0, 160.0, 40.0, 40.0, 0.85]
    # Overlapping duplicate (should be suppressed by NMS)
    raw[0, :, 1] = [162.0, 161.0, 40.0, 40.0, 0.70]
    # Low-conf detection (should be filtered out)
    raw[0, :, 2] = [50.0, 50.0, 20.0, 20.0, 0.20]

    res = det.postprocess(raw, orig_shape=(360, 640), ratio=0.5, pad=(0.0, 70.0))

    assert len(res.scores) == 1
    assert res.class_ids[0] == 0
    assert np.isclose(res.scores[0], 0.85, atol=1e-4)
    np.testing.assert_allclose(res.boxes_xyxy[0], [280.0, 140.0, 360.0, 220.0], atol=1.0)


def test_postprocess_empty_when_below_threshold() -> None:
    det = OnnxYoloDetector.__new__(OnnxYoloDetector)
    det.conf_threshold = 0.5
    det.iou_threshold = 0.45

    raw = np.zeros((1, 5, 8), dtype=np.float32)
    raw[0, :, 0] = [100.0, 100.0, 20.0, 20.0, 0.30]

    res = det.postprocess(raw, orig_shape=(320, 320), ratio=1.0, pad=(0.0, 0.0))
    assert len(res.scores) == 0
    assert res.boxes_xyxy.shape == (0, 4)
