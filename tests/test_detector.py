"""Unit tests for detector preprocessing and postprocessing."""

from __future__ import annotations

import numpy as np
import pytest

from edge_cv.detector import OnnxYoloDetector, letterbox


class _FakeIO:
    def __init__(self, name: str, typ: str = "tensor(float)") -> None:
        self.name = name
        self.type = typ


class _FakeSession:
    def __init__(self, output: np.ndarray, input_type: str = "tensor(float)") -> None:
        self._output = output
        self._input_type = input_type

    def get_inputs(self) -> list[_FakeIO]:
        return [_FakeIO("images", self._input_type)]

    def get_outputs(self) -> list[_FakeIO]:
        return [_FakeIO("output0")]

    def get_providers(self) -> list[str]:
        return ["CPUExecutionProvider"]

    def run(self, output_names: object, feed: dict[str, np.ndarray]) -> list[np.ndarray]:
        return [self._output]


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


def test_postprocess_invalid_shapes_raise() -> None:
    det = OnnxYoloDetector.__new__(OnnxYoloDetector)
    det.conf_threshold = 0.3
    det.iou_threshold = 0.45

    with pytest.raises(ValueError, match="Unexpected output shape"):
        det.postprocess(np.zeros((1, 2, 3, 4), dtype=np.float32), (320, 320), 1.0, (0.0, 0.0))

    with pytest.raises(ValueError, match="Expected >=5 columns"):
        det.postprocess(np.zeros((1, 4, 10), dtype=np.float32), (320, 320), 1.0, (0.0, 0.0))


def test_init_missing_model_raises(tmp_path: object) -> None:
    with pytest.raises(FileNotFoundError, match="ONNX model not found"):
        OnnxYoloDetector(f"{tmp_path}/does_not_exist.onnx")


def test_init_preprocess_fp16_and_detect_timed(
    monkeypatch: pytest.MonkeyPatch, tmp_path: object
) -> None:
    from pathlib import Path

    model_file = Path(str(tmp_path)) / "fake.onnx"
    model_file.write_bytes(b"fake")

    raw = np.zeros((1, 5, 10), dtype=np.float32)
    raw[0, :, 0] = [160.0, 160.0, 40.0, 40.0, 0.90]
    fake_sess = _FakeSession(raw, input_type="tensor(float16)")
    monkeypatch.setattr("edge_cv.detector.ort.InferenceSession", lambda *a, **kw: fake_sess)

    det = OnnxYoloDetector(model_file, imgsz=320, conf_threshold=0.4, intra_op_threads=2)
    assert det.active_providers == ["CPUExecutionProvider"]

    frame = np.full((320, 320, 3), 128, dtype=np.uint8)
    tensor, ratio, pad = det.preprocess(frame)
    assert tensor.shape == (1, 3, 320, 320)
    assert tensor.dtype == np.float16
    assert ratio == 1.0 and pad == (0.0, 0.0)

    res = det.detect(frame)
    assert len(res.scores) == 1
    res_t, timings = det.detect_timed(frame)
    assert len(res_t.scores) == 1
    assert timings.total_ms >= 0.0
