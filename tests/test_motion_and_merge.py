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
