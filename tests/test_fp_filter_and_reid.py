"""Unit tests for stage-2 OnnxCropFilter and lightweight Re-ID embeddings."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

from edge_cv.detector import DetectionResult
from edge_cv.fp_filter import OnnxCropFilter
from edge_cv.reid import cosine_similarity, extract_appearance
from edge_cv.tracker import TargetTracker


class _FakeIO:
    def __init__(self, name: str) -> None:
        self.name = name


class _FakeFilterSession:
    def __init__(self, scores: list[float]) -> None:
        self._scores = scores
        self._i = 0

    def get_inputs(self) -> list[_FakeIO]:
        return [_FakeIO("image")]

    def get_outputs(self) -> list[_FakeIO]:
        return [_FakeIO("logit")]

    def run(self, *args: object, **kwargs: object) -> list[np.ndarray]:
        val = self._scores[self._i % len(self._scores)]
        self._i += 1
        return [np.array([[val]], dtype=np.float32)]


def test_crop_filter_missing_model_raises(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError, match="Crop filter ONNX model not found"):
        OnnxCropFilter(tmp_path / "missing.onnx")


def test_crop_filter_filters_only_target_class(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    model_file = tmp_path / "fp.onnx"
    model_file.write_bytes(b"fake")

    # Logit +3.0 -> sigmoid ~0.95 (keep); logit -3.0 -> sigmoid ~0.05 (drop)
    fake_sess = _FakeFilterSession([3.0, -3.0])
    monkeypatch.setattr("edge_cv.fp_filter.ort.InferenceSession", lambda *a, **kw: fake_sess)

    flt = OnnxCropFilter(model_file, target_class_id=0, input_size=64, threshold=0.5)
    frame = np.full((120, 160, 3), 128, dtype=np.uint8)
    det = DetectionResult(
        boxes_xyxy=np.array(
            [
                [10, 10, 40, 40],  # drone -> keep (+3.0)
                [60, 10, 90, 40],  # drone -> drop (-3.0)
                [100, 10, 140, 50],  # person -> untouched
            ],
            dtype=np.float32,
        ),
        scores=np.array([0.8, 0.7, 0.6], dtype=np.float32),
        class_ids=np.array([0, 0, 1], dtype=np.int32),
    )

    out = flt.filter(frame, det)
    assert out.class_ids.tolist() == [0, 1]
    assert np.isclose(out.scores[0], 0.8)

    empty = DetectionResult(
        boxes_xyxy=np.empty((0, 4), dtype=np.float32),
        scores=np.empty((0,), dtype=np.float32),
        class_ids=np.empty((0,), dtype=np.int32),
    )
    assert flt.filter(frame, empty) is empty


def test_reid_appearance_similarity_and_tracker_reacquire() -> None:
    frame = np.full((120, 200, 3), 200, dtype=np.uint8)
    # Red target vs distinct dark/blue distractor (color + brightness + shape differ)
    frame[20:60, 20:60] = (0, 0, 255)
    frame[20:60, 100:140] = (120, 0, 0)
    frame[20:40, 100:140] = (10, 10, 10)

    emb_red = extract_appearance(frame, np.array([20, 20, 60, 60], dtype=np.float32))
    emb_red2 = extract_appearance(frame, np.array([21, 20, 61, 60], dtype=np.float32))
    emb_blue = extract_appearance(frame, np.array([100, 20, 140, 60], dtype=np.float32))

    assert np.isclose(np.linalg.norm(emb_red), 1.0, atol=1e-4)
    assert cosine_similarity(emb_red, emb_red2) > 0.95
    assert cosine_similarity(emb_red, emb_blue) < cosine_similarity(emb_red, emb_red2)
    assert cosine_similarity(None, emb_red) == 0.0
    assert cosine_similarity(np.zeros(4), emb_red[:4]) == 0.0

    # Tracker rejects visually orthogonal distractor during coasting re-acquisition
    e_target = np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32)
    e_other = np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32)
    tracker = TargetTracker(track_activation_threshold=0.4, min_hits=2, lost_track_buffer=5)
    det_red = DetectionResult(
        boxes_xyxy=np.array([[20, 20, 60, 60]], dtype=np.float32),
        scores=np.array([0.85], dtype=np.float32),
        class_ids=np.array([1], dtype=np.int32),
    )
    tracker.update(det_red, embeddings=[e_target])
    s = tracker.update(det_red, embeddings=[e_target])
    tid = s.tracks[0].track_id

    # Miss 1 frame -> coasting
    tracker.update(
        DetectionResult(
            boxes_xyxy=np.empty((0, 4), dtype=np.float32),
            scores=np.empty((0,), dtype=np.float32),
            class_ids=np.empty((0,), dtype=np.int32),
        )
    )
    # Distractor appears slightly shifted -> rejected by Re-ID (stays coasting)
    det_blue_shifted = DetectionResult(
        boxes_xyxy=np.array([[75, 20, 115, 60]], dtype=np.float32),
        scores=np.array([0.85], dtype=np.float32),
        class_ids=np.array([1], dtype=np.int32),
    )
    s_miss = tracker.update(det_blue_shifted, embeddings=[e_other])
    assert s_miss.tracks[0].track_id == tid
    assert s_miss.tracks[0].coasting

    # True target reappears shifted -> re-acquired with same ID!
    det_red_shifted = DetectionResult(
        boxes_xyxy=np.array([[75, 20, 115, 60]], dtype=np.float32),
        scores=np.array([0.85], dtype=np.float32),
        class_ids=np.array([1], dtype=np.int32),
    )
    s_back = tracker.update(det_red_shifted, embeddings=[e_target])
    assert s_back.tracks[0].track_id == tid
    assert not s_back.tracks[0].coasting
