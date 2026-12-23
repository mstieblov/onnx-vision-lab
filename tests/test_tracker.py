"""Unit tests for two-threshold hysteresis tracking and coasting."""

from __future__ import annotations

import numpy as np

from edge_cv.detector import DetectionResult
from edge_cv.tracker import TargetTracker


def _det(boxes: list[list[float]], scores: list[float], cids: list[int] | None = None) -> DetectionResult:
    if not boxes:
        return DetectionResult(
            boxes_xyxy=np.empty((0, 4), dtype=np.float32),
            scores=np.empty((0,), dtype=np.float32),
            class_ids=np.empty((0,), dtype=np.int32),
        )
    return DetectionResult(
        boxes_xyxy=np.array(boxes, dtype=np.float32),
        scores=np.array(scores, dtype=np.float32),
        class_ids=np.array(cids or [0] * len(boxes), dtype=np.int32),
    )


def test_single_frame_glitch_is_suppressed() -> None:
    tracker = TargetTracker(track_activation_threshold=0.45, min_hits=3, lost_track_buffer=5)

    state1 = tracker.update(_det([[100, 100, 140, 140]], [0.80]))
    assert len(state1) == 0  # not confirmed yet

    state2 = tracker.update(_det([], []))
    assert len(state2) == 0  # unconfirmed glitch dropped immediately


def test_hysteresis_keeps_confirmed_green_track_on_low_conf() -> None:
    tracker = TargetTracker(
        track_activation_threshold=0.45,
        track_maintain_threshold=0.25,
        min_hits=3,
        lost_track_buffer=5,
    )

    # Confirm track over 3 high-confidence frames moving +5 px/frame
    for i in range(3):
        x = 100 + i * 5
        state = tracker.update(_det([[x, 100, x + 40, 140]], [0.75]))
    assert len(state) == 1
    tid = state.tracks[0].track_id
    assert not state.tracks[0].coasting

    # Noise dips detection score to 0.30 (below high=0.45, above low=0.25)
    state_dip = tracker.update(_det([[115, 100, 155, 140]], [0.30]))
    assert len(state_dip) == 1
    assert state_dip.tracks[0].track_id == tid
    assert not state_dip.tracks[0].coasting  # still green!


def test_low_conf_alone_does_not_spawn_new_track() -> None:
    tracker = TargetTracker(
        track_activation_threshold=0.45,
        track_maintain_threshold=0.25,
        min_hits=2,
    )
    for _ in range(5):
        state = tracker.update(_det([[50, 50, 90, 90]], [0.30]))
        assert len(state) == 0


def test_coasting_advances_and_expires_after_buffer() -> None:
    tracker = TargetTracker(
        track_activation_threshold=0.45,
        min_hits=3,
        lost_track_buffer=2,
    )
    for i in range(3):
        x = 100 + i * 10
        state = tracker.update(_det([[x, 100, x + 40, 140]], [0.85]))
    last_x1 = state.tracks[0].box_xyxy[0]

    # Miss 1: coasting forward
    s1 = tracker.update(_det([], []))
    assert len(s1) == 1 and s1.tracks[0].coasting
    assert s1.tracks[0].box_xyxy[0] > last_x1

    # Miss 2: still within lost_track_buffer=2
    s2 = tracker.update(_det([], []))
    assert len(s2) == 1 and s2.tracks[0].coasting

    # Miss 3: exceeds lost_track_buffer -> dropped
    s3 = tracker.update(_det([], []))
    assert len(s3) == 0


def test_different_classes_do_not_steal_track_ids() -> None:
    tracker = TargetTracker(track_activation_threshold=0.45, min_hits=2, lost_track_buffer=3)

    # Confirm a drone (class 0)
    tracker.update(_det([[100, 100, 150, 150]], [0.85], cids=[0]))
    s = tracker.update(_det([[100, 100, 150, 150]], [0.85], cids=[0]))
    drone_id = s.tracks[0].track_id

    # A person (class 1) overlaps the exact same box -> must NOT steal drone_id
    s2 = tracker.update(_det([[100, 100, 150, 150]], [0.90], cids=[1]))
    assert s2.tracks[0].track_id == drone_id
    assert s2.tracks[0].class_id == 0
    assert s2.tracks[0].coasting


def test_skipped_class_preserves_unconfirmed_track_across_frames() -> None:
    tracker = TargetTracker(track_activation_threshold=0.45, min_hits=3, lost_track_buffer=2)

    # Frame 0: both detectors run; person (class 1) gets hit 1/3
    tracker.update(_det([[200, 200, 240, 260]], [0.80], cids=[1]), active_classes={0, 1, 2})
    # Frames 1 & 2: only drone detector runs (person skipped -> must NOT drop!)
    tracker.update(_det([], []), active_classes={0})
    tracker.update(_det([], []), active_classes={0})
    # Frame 3: both run; person gets hit 2/3
    tracker.update(_det([[200, 200, 240, 260]], [0.80], cids=[1]), active_classes={0, 1, 2})
    # Frames 4 & 5: skipped
    tracker.update(_det([], []), active_classes={0})
    tracker.update(_det([], []), active_classes={0})
    # Frame 6: both run; person gets hit 3/3 -> NOW confirmed!
    state = tracker.update(_det([[200, 200, 240, 260]], [0.80], cids=[1]), active_classes={0, 1, 2})
    assert len(state) == 1
    assert state.tracks[0].class_id == 1
    assert not state.tracks[0].coasting


def test_reacquires_same_person_id_after_occlusion_behind_drone() -> None:
    tracker = TargetTracker(track_activation_threshold=0.45, min_hits=3, lost_track_buffer=20)

    # Confirm both drone (0) and walking person (1) moving right
    for i in range(3):
        px = 100 + i * 6
        state = tracker.update(
            _det(
                [[200, 100, 260, 160], [px, 110, px + 30, 170]],
                [0.85, 0.80],
                cids=[0, 1],
            )
        )
    ids_before = {t.class_id: t.track_id for t in state.tracks}
    assert set(ids_before.keys()) == {0, 1}

    # Person disappears behind drone for 10 frames (drone stays visible)
    for _ in range(10):
        tracker.update(_det([[200, 100, 260, 160]], [0.85], cids=[0]))

    # Person re-emerges slightly shifted past the drone -> SAME person ID preserved!
    state_after = tracker.update(
        _det(
            [[200, 100, 260, 160], [185, 110, 215, 170]],
            [0.85, 0.80],
            cids=[0, 1],
        )
    )
    ids_after = {t.class_id: t.track_id for t in state_after.tracks}
    assert ids_after == ids_before


def test_stationary_jittery_car_does_not_drift_while_coasting() -> None:
    tracker = TargetTracker(
        track_activation_threshold=0.45,
        min_hits=3,
        lost_track_buffer=20,
        velocity_deadzone_px=1.5,
    )
    # Simulate a parked car with +/-1px detection jitter
    for dx in (0.0, 1.0, 0.0, 1.0):
        state = tracker.update(_det([[300 + dx, 200, 380 + dx, 250]], [0.85], cids=[2]))
    start_box = state.tracks[0].box_xyxy.copy()

    # Coast for 15 frames with zero detections -> box must stay pinned (zero drift!)
    for _ in range(15):
        state_coast = tracker.update(_det([], []))
    assert len(state_coast) == 1
    np.testing.assert_allclose(state_coast.tracks[0].box_xyxy, start_box, atol=1e-4)


def test_camera_motion_keeps_coasting_parked_car_glued_during_pan() -> None:
    tracker = TargetTracker(track_activation_threshold=0.45, min_hits=3, lost_track_buffer=10)
    # Confirm parked car staying at same world position while camera pans -20 px/frame
    for i in range(3):
        x = 500.0 - i * 20.0
        state = tracker.update(
            _det([[x, 200, x + 80, 250]], [0.85], cids=[2]),
            camera_shift=(-20.0, 0.0),
        )
    assert len(state) == 1
    # Now car is missed for 2 frames while camera continues panning -20 px/frame
    tracker.update(_det([], []), camera_shift=(-20.0, 0.0))
    s2 = tracker.update(_det([], []), camera_shift=(-20.0, 0.0))
    assert len(s2) == 1 and s2.tracks[0].coasting
    np.testing.assert_allclose(s2.tracks[0].box_xyxy[0], 460.0 - 40.0, atol=1.0)


def test_velocity_clamping_and_confirmed_skipped_class_coasting() -> None:
    from edge_cv.tracker import _compute_iou_matrix

    assert _compute_iou_matrix(np.empty((0, 4)), np.empty((0, 4))).shape == (0, 0)

    tracker = TargetTracker(
        track_activation_threshold=0.4,
        min_hits=2,
        lost_track_buffer=5,
        iou_threshold=0.2,
        velocity_alpha=1.0,
        max_velocity_px=5.0,
    )
    # 25 px jump overlaps enough to match while exceeding max_velocity_px=5.0
    tracker.update(_det([[100, 100, 140, 140]], [0.85], cids=[1]), active_classes={0, 1, 2})
    s = tracker.update(_det([[125, 100, 165, 140]], [0.85], cids=[1]), active_classes={0, 1, 2})
    vx, _ = s.tracks[0].velocity_px_per_frame
    assert np.isclose(vx, 5.0, atol=1e-4)

    # Skipped class (only class 0 active) coasts confirmed class 1 without incrementing misses
    s_skip = tracker.update(_det([], []), active_classes={0})
    assert len(s_skip) == 1
    assert s_skip.tracks[0].class_id == 1
    assert not s_skip.tracks[0].coasting
