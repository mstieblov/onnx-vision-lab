"""Unit tests for affine camera-motion estimation and cross-class suppression."""

from __future__ import annotations

import numpy as np

from edge_cv.detector import DetectionResult
from edge_cv.motion import CameraMotionEstimator
from edge_cv.pipeline import suppress_drone_over_person_car


def test_camera_motion_estimator_detects_translation() -> None:
    rng = np.random.default_rng(7)
    # Create a textured image with strong corners
    base = rng.integers(0, 256, size=(240, 320, 3), dtype=np.uint8)
    shifted = np.roll(base, shift=12, axis=1)  # shift right by +12 px

    cmc = CameraMotionEstimator(work_width=320)
    dx0, dy0 = cmc.estimate(base)
    assert (dx0, dy0) == (0.0, 0.0)

    dx1, dy1 = cmc.estimate(shifted)
    assert abs(dx1 - 12.0) < 2.0
    assert abs(dy1) < 2.0


def test_suppress_drone_over_higher_conf_person_or_car() -> None:
    drone_det = DetectionResult(
        boxes_xyxy=np.array(
            [
                [100, 100, 160, 160],  # overlaps person with lower score -> drop
                [300, 50, 350, 100],   # isolated real drone -> keep
            ],
            dtype=np.float32,
        ),
        scores=np.array([0.48, 0.62], dtype=np.float32),
        class_ids=np.array([0, 0], dtype=np.int32),
    )
    coco_det = DetectionResult(
        boxes_xyxy=np.array([[98, 95, 165, 170]], dtype=np.float32),
        scores=np.array([0.75], dtype=np.float32),
        class_ids=np.array([1], dtype=np.int32),
    )

    filtered = suppress_drone_over_person_car(drone_det, coco_det, iou_threshold=0.25)
    assert len(filtered.scores) == 1
    assert np.isclose(filtered.scores[0], 0.62)
    np.testing.assert_allclose(filtered.boxes_xyxy[0], [300, 50, 350, 100])


def test_motion_estimator_downscale_reset_and_median_fallback(
    monkeypatch: object,
) -> None:
    rng = np.random.default_rng(11)
    big = rng.integers(0, 256, size=(360, 640, 3), dtype=np.uint8)
    big_shifted = np.roll(big, shift=10, axis=1)

    cmc = CameraMotionEstimator(work_width=320)
    assert cmc.estimate(big) == (0.0, 0.0)
    cmc.reset()
    assert cmc.estimate(big) == (0.0, 0.0)

    # Force affine fallback to median shift
    monkeypatch.setattr("edge_cv.motion.cv2.estimateAffinePartial2D", lambda *a, **kw: (None, None))
    dx, dy = cmc.estimate(big_shifted)
    assert abs(dx - 10.0) < 3.0
    assert abs(dy) < 3.0


def test_merge_remap_and_suppress_edge_cases() -> None:
    from edge_cv.pipeline import _merge_detections, _remap_coco_person_car

    empty = DetectionResult(
        boxes_xyxy=np.empty((0, 4), dtype=np.float32),
        scores=np.empty((0,), dtype=np.float32),
        class_ids=np.empty((0,), dtype=np.int32),
    )
    one = DetectionResult(
        boxes_xyxy=np.array([[10, 10, 30, 30]], dtype=np.float32),
        scores=np.array([0.8], dtype=np.float32),
        class_ids=np.array([0], dtype=np.int32),
    )
    assert _merge_detections(empty, one) is one
    assert _merge_detections(one, empty) is one
    merged = _merge_detections(one, one)
    assert len(merged.scores) == 2

    # Remap COCO: 0->1 (person), 2->2 (car), drop others & low conf
    coco = DetectionResult(
        boxes_xyxy=np.array(
            [[0, 0, 10, 10], [20, 20, 30, 30], [40, 40, 50, 50], [60, 60, 70, 70]],
            dtype=np.float32,
        ),
        scores=np.array([0.7, 0.6, 0.9, 0.1], dtype=np.float32),
        class_ids=np.array([0, 2, 16, 2], dtype=np.int32),
    )
    remapped = _remap_coco_person_car(coco, min_conf=0.3)
    assert remapped.class_ids.tolist() == [1, 2]
    assert len(_remap_coco_person_car(empty, 0.3).scores) == 0
    assert suppress_drone_over_person_car(empty, one) is empty
    assert suppress_drone_over_person_car(one, empty) is one
    # Non-overlapping keeps drone
    kept = suppress_drone_over_person_car(
        one,
        DetectionResult(
            boxes_xyxy=np.array([[200, 200, 240, 240]], dtype=np.float32),
            scores=np.array([0.99], dtype=np.float32),
            class_ids=np.array([1], dtype=np.int32),
        ),
    )
    assert len(kept.scores) == 1
