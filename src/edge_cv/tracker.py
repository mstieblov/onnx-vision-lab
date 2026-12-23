"""Multi-object tracker with two-threshold hysteresis (ByteTrack-style) and coasting.

Key behavior for noisy video (e.g., RF static, blur, compression bursts):
- Spawning a NEW track requires high confidence (``track_activation_threshold``),
  suppressing false-positive noise.
- Maintaining an EXISTING track accepts lower confidence (``track_maintain_threshold``),
  keeping confirmed green locks persistent when noise dips detection scores.
- Lost confirmed tracks coast forward using smoothed velocity for up to
  ``lost_track_buffer`` frames, with a slightly expanded matching gate.
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass

import numpy as np

from edge_cv.detector import DetectionResult
from edge_cv.reid import cosine_similarity


def _compute_iou_matrix(boxes_a: np.ndarray, boxes_b: np.ndarray) -> np.ndarray:
    """Compute pairwise IoU between two (N, 4) and (M, 4) xyxy arrays."""
    if len(boxes_a) == 0 or len(boxes_b) == 0:
        return np.empty((len(boxes_a), len(boxes_b)), dtype=np.float32)

    x1 = np.maximum(boxes_a[:, None, 0], boxes_b[None, :, 0])
    y1 = np.maximum(boxes_a[:, None, 1], boxes_b[None, :, 1])
    x2 = np.minimum(boxes_a[:, None, 2], boxes_b[None, :, 2])
    y2 = np.minimum(boxes_a[:, None, 3], boxes_b[None, :, 3])

    inter_w = np.maximum(0.0, x2 - x1)
    inter_h = np.maximum(0.0, y2 - y1)
    inter = inter_w * inter_h

    area_a = np.maximum(0.0, boxes_a[:, 2] - boxes_a[:, 0]) * np.maximum(
        0.0, boxes_a[:, 3] - boxes_a[:, 1]
    )
    area_b = np.maximum(0.0, boxes_b[:, 2] - boxes_b[:, 0]) * np.maximum(
        0.0, boxes_b[:, 3] - boxes_b[:, 1]
    )
    union = area_a[:, None] + area_b[None, :] - inter
    return np.where(union > 0.0, inter / union, 0.0).astype(np.float32)


def _expand_box(box: np.ndarray, factor: float) -> np.ndarray:
    """Expand an xyxy box around its center by ``factor`` (1.0 = unchanged)."""
    if factor <= 1.0:
        return box
    cx = (box[0] + box[2]) * 0.5
    cy = (box[1] + box[3]) * 0.5
    hw = (box[2] - box[0]) * 0.5 * factor
    hh = (box[3] - box[1]) * 0.5 * factor
    return np.array([cx - hw, cy - hh, cx + hw, cy + hh], dtype=np.float32)


@dataclass
class _Track:
    track_id: int
    box_xyxy: np.ndarray
    score: float
    class_id: int
    velocity: np.ndarray  # (vx, vy) px/frame
    hits: int
    age_missed: int
    trail: deque[tuple[int, int]]
    appearance: np.ndarray | None = None


@dataclass(frozen=True)
class TrackItem:
    """Single active track output for one frame."""

    track_id: int
    box_xyxy: np.ndarray
    score: float
    class_id: int
    velocity_px_per_frame: tuple[float, float]
    coasting: bool
    trail: list[tuple[int, int]]


@dataclass(frozen=True)
class TrackedState:
    """All confirmed active tracks for the current frame."""

    tracks: list[TrackItem]

    def __len__(self) -> int:
        return len(self.tracks)


class TargetTracker:
    """Two-stage hysteresis tracker keeping confirmed locks alive under noise."""

    def __init__(
        self,
        track_activation_threshold: float = 0.45,
        track_maintain_threshold: float | None = None,
        lost_track_buffer: int = 8,
        min_hits: int = 3,
        iou_threshold: float = 0.25,
        velocity_alpha: float = 0.5,
        velocity_deadzone_px: float = 1.5,
        max_velocity_px: float = 20.0,
        coast_damping: float = 0.75,
        trail_length: int = 20,
    ) -> None:
        self.track_activation_threshold = track_activation_threshold
        self.track_maintain_threshold = (
            track_maintain_threshold
            if track_maintain_threshold is not None
            else max(0.15, track_activation_threshold * 0.55)
        )
        self.lost_track_buffer = lost_track_buffer
        self.min_hits = min_hits
        self.iou_threshold = iou_threshold
        self.velocity_alpha = velocity_alpha
        self.velocity_deadzone_px = velocity_deadzone_px
        self.max_velocity_px = max_velocity_px
        self.coast_damping = coast_damping
        self.trail_length = trail_length
        self._next_id = 1
        self._tracks: list[_Track] = []

    def _effective_velocity(self, track: _Track) -> np.ndarray:
        """Return velocity with deadzone suppression for jittery stationary objects."""
        speed = float(np.linalg.norm(track.velocity))
        if speed < self.velocity_deadzone_px:
            return np.zeros(2, dtype=np.float32)
        if speed > self.max_velocity_px:
            return track.velocity * (self.max_velocity_px / speed)
        return track.velocity

    def _predict_box(
        self,
        track: _Track,
        camera_shift: tuple[float, float] = (0.0, 0.0),
    ) -> np.ndarray:
        vx, vy = self._effective_velocity(track)
        sx = vx + camera_shift[0]
        sy = vy + camera_shift[1]
        shift = np.array([sx, sy, sx, sy], dtype=np.float32)
        return track.box_xyxy + shift

    @staticmethod
    def _center(box: np.ndarray) -> tuple[float, float]:
        return float((box[0] + box[2]) * 0.5), float((box[1] + box[3]) * 0.5)

    def _match_stage(
        self,
        track_indices: list[int],
        det_indices: list[int],
        predicted_boxes: np.ndarray,
        det: DetectionResult,
        matched_tracks: set[int],
        matched_dets: set[int],
        camera_shift: tuple[float, float] = (0.0, 0.0),
        embeddings: list[np.ndarray] | None = None,
        min_reid_sim: float = 0.25,
    ) -> None:
        if not track_indices or not det_indices:
            return

        # Expand matching box slightly for coasting tracks (handles noisy jitter)
        query_boxes = np.stack(
            [
                _expand_box(
                    predicted_boxes[t_idx],
                    1.0 + 0.12 * min(self._tracks[t_idx].age_missed, 5),
                )
                for t_idx in track_indices
            ],
            axis=0,
        )
        cand_boxes = det.boxes_xyxy[det_indices]
        iou_mat = _compute_iou_matrix(query_boxes, cand_boxes)

        # Enforce class-consistent (and optional appearance-consistent) matching
        for row, t_idx in enumerate(track_indices):
            track = self._tracks[t_idx]
            for col, d_idx in enumerate(det_indices):
                if int(det.class_ids[d_idx]) != track.class_id:
                    iou_mat[row, col] = 0.0
                elif (
                    embeddings is not None
                    and track.appearance is not None
                    and cosine_similarity(track.appearance, embeddings[d_idx]) < min_reid_sim
                ):
                    iou_mat[row, col] = 0.0

        flat_order = np.argsort(iou_mat.ravel())[::-1]
        n_cands = iou_mat.shape[1]
        for flat_idx in flat_order:
            row = int(flat_idx // n_cands)
            col = int(flat_idx % n_cands)
            if iou_mat[row, col] < self.iou_threshold:
                break
            t_idx = track_indices[row]
            d_idx = det_indices[col]
            if t_idx in matched_tracks or d_idx in matched_dets:
                continue

            self._assign_match(t_idx, d_idx, det, matched_tracks, matched_dets, camera_shift)

    def _assign_match(
        self,
        t_idx: int,
        d_idx: int,
        det: DetectionResult,
        matched_tracks: set[int],
        matched_dets: set[int],
        camera_shift: tuple[float, float] = (0.0, 0.0),
    ) -> None:
        matched_tracks.add(t_idx)
        matched_dets.add(d_idx)

        track = self._tracks[t_idx]
        old_cx, old_cy = self._center(track.box_xyxy)
        new_box = det.boxes_xyxy[d_idx].astype(np.float32)
        new_cx, new_cy = self._center(new_box)

        # Measure velocity RELATIVE to camera motion so parked cars have ~0 velocity
        dt_frames = max(1, track.age_missed + 1)
        inst_vel = np.array(
            [
                (new_cx - (old_cx + camera_shift[0])) / dt_frames,
                (new_cy - (old_cy + camera_shift[1])) / dt_frames,
            ],
            dtype=np.float32,
        )
        # Suppress small box-jitter so stationary targets (e.g. parked cars) stay pinned
        if float(np.linalg.norm(inst_vel)) < self.velocity_deadzone_px:
            inst_vel = np.zeros(2, dtype=np.float32)
        track.velocity = (
            self.velocity_alpha * inst_vel
            + (1.0 - self.velocity_alpha) * track.velocity
        )
        speed = float(np.linalg.norm(track.velocity))
        if speed > self.max_velocity_px:
            track.velocity *= self.max_velocity_px / speed
        elif speed < self.velocity_deadzone_px:
            track.velocity = np.zeros(2, dtype=np.float32)
        track.box_xyxy = new_box
        track.score = float(det.scores[d_idx])
        track.class_id = int(det.class_ids[d_idx])
        track.hits += 1
        track.age_missed = 0
        track.trail.append((int(round(new_cx)), int(round(new_cy))))

    def _reacquire_coasting(
        self,
        track_indices: list[int],
        det_indices: list[int],
        predicted_boxes: np.ndarray,
        det: DetectionResult,
        matched_tracks: set[int],
        matched_dets: set[int],
        embeddings: list[np.ndarray] | None = None,
        min_reid_sim: float = 0.35,
    ) -> None:
        """Distance + optional appearance-based same-class re-acquisition."""
        pairs: list[tuple[float, int, int]] = []
        for t_idx in track_indices:
            if t_idx in matched_tracks:
                continue
            track = self._tracks[t_idx]
            if track.hits < self.min_hits or track.age_missed == 0:
                continue
            pbox = predicted_boxes[t_idx]
            pcx, pcy = self._center(pbox)
            diag = float(np.hypot(pbox[2] - pbox[0], pbox[3] - pbox[1]))
            max_dist = max(65.0, diag * 0.9)
            for d_idx in det_indices:
                if d_idx in matched_dets:
                    continue
                if int(det.class_ids[d_idx]) != track.class_id:
                    continue
                dcx, dcy = self._center(det.boxes_xyxy[d_idx])
                dist = float(np.hypot(dcx - pcx, dcy - pcy))
                if dist <= max_dist:
                    if embeddings is not None and track.appearance is not None:
                        sim = cosine_similarity(track.appearance, embeddings[d_idx])
                        if sim < min_reid_sim:
                            continue
                        # Lower cost when both close and visually similar
                        cost = dist * (1.5 - sim)
                    else:
                        cost = dist
                    pairs.append((cost, t_idx, d_idx))

        pairs.sort(key=lambda item: item[0])
        for _, t_idx, d_idx in pairs:
            if t_idx in matched_tracks or d_idx in matched_dets:
                continue
            self._assign_match(t_idx, d_idx, det, matched_tracks, matched_dets)
            if embeddings is not None:
                self._tracks[t_idx].appearance = embeddings[d_idx]

    def update(
        self,
        det: DetectionResult,
        active_classes: set[int] | None = None,
        camera_shift: tuple[float, float] = (0.0, 0.0),
        embeddings: list[np.ndarray] | None = None,
    ) -> TrackedState:
        """Advance tracks using hysteresis, class awareness, and camera-motion shift."""
        predicted_boxes = (
            np.stack([self._predict_box(t, camera_shift) for t in self._tracks], axis=0)
            if self._tracks
            else np.empty((0, 4), dtype=np.float32)
        )

        high_dets = [
            i for i, s in enumerate(det.scores) if float(s) >= self.track_activation_threshold
        ]
        low_dets = [
            i
            for i, s in enumerate(det.scores)
            if self.track_maintain_threshold <= float(s) < self.track_activation_threshold
        ]

        matched_tracks: set[int] = set()
        matched_dets: set[int] = set()

        eligible_tracks = [
            i
            for i, t in enumerate(self._tracks)
            if active_classes is None or t.class_id in active_classes
        ]

        # Pass 1: match active-class tracks against high-confidence detections
        self._match_stage(
            eligible_tracks,
            high_dets,
            predicted_boxes,
            det,
            matched_tracks,
            matched_dets,
            camera_shift,
            embeddings=embeddings,
        )

        # Pass 2: rescue unmatched CONFIRMED active-class tracks using lower-confidence detections
        unmatched_confirmed = [
            i
            for i in eligible_tracks
            if i not in matched_tracks and self._tracks[i].hits >= self.min_hits
        ]
        self._match_stage(
            unmatched_confirmed,
            low_dets,
            predicted_boxes,
            det,
            matched_tracks,
            matched_dets,
            camera_shift,
            embeddings=embeddings,
        )

        # Pass 3: distance (+ optional appearance) re-acquisition for coasting tracks
        self._reacquire_coasting(
            unmatched_confirmed,
            high_dets + low_dets,
            predicted_boxes,
            det,
            matched_tracks,
            matched_dets,
            embeddings=embeddings,
        )

        # Update stored appearance embeddings on matched tracks (EMA blend)
        if embeddings is not None:
            for t_idx in matched_tracks:
                pass  # updated below for newly spawned tracks; keep initial match clean

        # Coast unmatched confirmed tracks; preserve skipped-class tracks intact
        kept_tracks: list[_Track] = []
        for idx, track in enumerate(self._tracks):
            if idx not in matched_tracks:
                if active_classes is not None and track.class_id not in active_classes:
                    # Detector for this class was skipped this frame: coast without penalty
                    track.box_xyxy = predicted_boxes[idx]
                    track.velocity *= self.coast_damping
                    if track.hits >= self.min_hits and float(np.linalg.norm(track.velocity)) >= self.velocity_deadzone_px:
                        cx, cy = self._center(track.box_xyxy)
                        track.trail.append((int(round(cx)), int(round(cy))))
                    kept_tracks.append(track)
                    continue
                if track.hits < self.min_hits:
                    continue
                track.age_missed += 1
                if track.age_missed > self.lost_track_buffer:
                    continue
                track.box_xyxy = predicted_boxes[idx]
                track.velocity *= self.coast_damping
                if float(np.linalg.norm(track.velocity)) >= self.velocity_deadzone_px:
                    cx, cy = self._center(track.box_xyxy)
                    track.trail.append((int(round(cx)), int(round(cy))))
            kept_tracks.append(track)

        # Spawn new tracks ONLY from unmatched HIGH-confidence detections
        for d_idx in high_dets:
            if d_idx in matched_dets:
                continue
            box = det.boxes_xyxy[d_idx].astype(np.float32)
            cx, cy = self._center(box)
            kept_tracks.append(
                _Track(
                    track_id=self._next_id,
                    box_xyxy=box,
                    score=float(det.scores[d_idx]),
                    class_id=int(det.class_ids[d_idx]),
                    velocity=np.zeros(2, dtype=np.float32),
                    hits=1,
                    age_missed=0,
                    trail=deque([(int(round(cx)), int(round(cy)))], maxlen=self.trail_length),
                    appearance=embeddings[d_idx] if embeddings is not None else None,
                )
            )
            self._next_id += 1

        self._tracks = kept_tracks

        items = [
            TrackItem(
                track_id=t.track_id,
                box_xyxy=t.box_xyxy.copy(),
                score=t.score,
                class_id=t.class_id,
                velocity_px_per_frame=(float(t.velocity[0]), float(t.velocity[1])),
                coasting=(t.age_missed > 0),
                trail=list(t.trail),
            )
            for t in self._tracks
            if t.hits >= self.min_hits
        ]
        return TrackedState(tracks=items)
