"""Unit tests for RF noise simulation, denoising, label loading, and HUD."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from edge_cv.detector import StageTimings
from edge_cv.labels import class_name, load_labels
from edge_cv.noise import apply_rf_noise, denoise_frame
from edge_cv.pipeline import draw_hud
from edge_cv.tracker import TrackItem, TrackedState


def test_rf_noise_zero_is_passthrough() -> None:
    frame = np.full((64, 64, 3), 120, dtype=np.uint8)
    out = apply_rf_noise(frame, 0.0, np.random.default_rng(0))
    np.testing.assert_array_equal(out, frame)


def test_rf_noise_modifies_frame_and_preserves_shape_dtype() -> None:
    frame = np.full((120, 160, 3), 128, dtype=np.uint8)
    out = apply_rf_noise(frame, 0.5, np.random.default_rng(42))
    assert out.shape == frame.shape
    assert out.dtype == np.uint8
    assert not np.array_equal(out, frame)


def test_denoise_modes() -> None:
    frame = np.full((64, 64, 3), 100, dtype=np.uint8)
    frame[10, 10] = 255
    for mode in ("none", "median", "gaussian"):
        out = denoise_frame(frame, mode)
        assert out.shape == frame.shape
        assert out.dtype == np.uint8
    assert denoise_frame(frame, "median")[10, 10, 0] == 100


def test_load_labels_yaml_and_txt(tmp_path: Path) -> None:
    yaml_file = tmp_path / "data.yaml"
    yaml_file.write_text("names:\n  0: drone\n  1: bird\n", encoding="utf-8")
    assert load_labels(str(yaml_file)) == ("drone", "bird")

    txt_file = tmp_path / "labels.txt"
    txt_file.write_text("uav\nquad\n", encoding="utf-8")
    assert load_labels(str(txt_file)) == ("uav", "quad")
    assert class_name(5, ("uav",)) == "c=5"


def test_draw_hud_renders_active_and_coasting_tracks() -> None:
    frame = np.zeros((240, 320, 3), dtype=np.uint8)
    state = TrackedState(
        tracks=[
            TrackItem(
                track_id=1,
                box_xyxy=np.array([20, 40, 80, 100], dtype=np.float32),
                score=0.72,
                class_id=0,
                velocity_px_per_frame=(2.0, 0.0),
                coasting=False,
                trail=[(48, 70), (50, 70)],
            ),
            TrackItem(
                track_id=2,
                box_xyxy=np.array([120, 60, 170, 110], dtype=np.float32),
                score=0.50,
                class_id=0,
                velocity_px_per_frame=(0.0, 1.0),
                coasting=True,
                trail=[(145, 84), (145, 85)],
            ),
        ]
    )
    timings = StageTimings(prep_ms=1.1, infer_ms=8.5, post_ms=0.3, track_ms=0.1)
    out = draw_hud(frame, state, fps=100.0, timings=timings, labels=("drone",))
    assert out.shape == frame.shape
    assert not np.array_equal(out, frame)


def test_rf_noise_high_level_covers_bands_and_bursts() -> None:
    frame = np.full((120, 160, 3), 128, dtype=np.uint8)
    rng = np.random.default_rng(0)
    # Run multiple frames at level=1.0 to deterministically hit scanline + dropout paths
    outputs = [apply_rf_noise(frame, 1.0, rng) for _ in range(120)]
    assert all(o.shape == frame.shape and o.dtype == np.uint8 for o in outputs)
    assert any(float(o.mean()) < 100.0 for o in outputs)


def test_load_labels_edge_cases(tmp_path: Path) -> None:
    import pytest
    from edge_cv.labels import COCO_CLASSES

    assert load_labels(None) == COCO_CLASSES
    with pytest.raises(FileNotFoundError):
        load_labels(str(tmp_path / "missing.yaml"))

    yaml_list = tmp_path / "list.yaml"
    yaml_list.write_text("names: [drone, person, car]\n", encoding="utf-8")
    assert load_labels(str(yaml_list)) == ("drone", "person", "car")

    yaml_bad = tmp_path / "bad.yaml"
    yaml_bad.write_text("names: invalid\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unsupported 'names' format"):
        load_labels(str(yaml_bad))
