"""Integration tests for benchmark.py and pipeline.py CLIs."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np
import pytest

from edge_cv import benchmark, pipeline


class _FakeIO:
    def __init__(self, name: str, typ: str = "tensor(float)") -> None:
        self.name = name
        self.type = typ


class _FakeOrtSession:
    def __init__(self, output: np.ndarray) -> None:
        self._output = output

    def get_inputs(self) -> list[_FakeIO]:
        return [_FakeIO("images")]

    def get_outputs(self) -> list[_FakeIO]:
        return [_FakeIO("output0")]

    def get_providers(self) -> list[str]:
        return ["CPUExecutionProvider"]

    def run(self, *args: object, **kwargs: object) -> list[np.ndarray]:
        return [self._output]


def _make_video(path: Path, frames: int = 6) -> Path:
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0, (320, 240))
    for i in range(frames):
        frame = np.full((240, 320, 3), 180, dtype=np.uint8)
        cv2.circle(frame, (80 + i * 10, 120), 12, (20, 20, 20), -1)
        writer.write(frame)
    writer.release()
    return path


def test_benchmark_main_prints_stats(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    model_path = tmp_path / "m.onnx"
    model_path.write_bytes(b"0" * 1024)
    raw = np.zeros((1, 5, 10), dtype=np.float32)
    monkeypatch.setattr("edge_cv.benchmark.ort.InferenceSession", lambda *a, **kw: _FakeOrtSession(raw))
    monkeypatch.setattr(
        "sys.argv",
        ["edge-cv-bench", "--model", str(model_path), "--imgsz", "320", "--warmup", "1", "--runs", "3", "--threads", "2"],
    )
    benchmark.main()
    out = capsys.readouterr().out
    assert "Latency p50:" in out
    assert "Mean / FPS :" in out


def test_benchmark_main_missing_model_exits(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr("sys.argv", ["edge-cv-bench", "--model", str(tmp_path / "missing.onnx")])
    with pytest.raises(SystemExit):
        benchmark.main()


def test_pipeline_main_dual_model_rf_and_output(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    video = _make_video(tmp_path / "clip.mp4", frames=6)
    out_video = tmp_path / "out.mp4"
    m1 = tmp_path / "drone.onnx"
    m2 = tmp_path / "coco.onnx"
    m1.write_bytes(b"1")
    m2.write_bytes(b"2")

    drone_raw = np.zeros((1, 5, 10), dtype=np.float32)
    drone_raw[0, :, 0] = [160.0, 160.0, 40.0, 40.0, 0.85]
    coco_raw = np.zeros((1, 84, 10), dtype=np.float32)
    coco_raw[0, :4, 0] = [60.0, 160.0, 30.0, 60.0]
    coco_raw[0, 4 + 0, 0] = 0.80  # COCO person

    def _fake_sess(path: str, **kw: object) -> _FakeOrtSession:
        return _FakeOrtSession(drone_raw if "drone" in path else coco_raw)

    monkeypatch.setattr("edge_cv.detector.ort.InferenceSession", _fake_sess)
    monkeypatch.setattr(
        "sys.argv",
        [
            "edge-cv",
            "--model", str(m1),
            "--coco-model", str(m2),
            "--coco-imgsz", "320",
            "--coco-every", "2",
            "--source", str(video),
            "--imgsz", "320",
            "--conf", "0.45",
            "--low-conf", "0.25",
            "--min-hits", "1",
            "--rf-noise", "0.2",
            "--denoise", "gaussian",
            "--output", str(out_video),
            "--max-frames", "5",
        ],
    )
    pipeline.main()
    stdout = capsys.readouterr().out
    assert "Processed  : 5 frames" in stdout
    assert "Track hits :" in stdout
    assert out_video.exists() and out_video.stat().st_size > 0


def test_pipeline_main_bad_source_exits(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    m1 = tmp_path / "m.onnx"
    m1.write_bytes(b"1")
    monkeypatch.setattr("sys.argv", ["edge-cv", "--model", str(m1), "--source", str(tmp_path / "nope.mp4")])
    with pytest.raises(SystemExit):
        pipeline.main()
