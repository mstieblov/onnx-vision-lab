"""Fast global camera-motion (ego-motion) estimator using sparse optical flow.

Uses ``cv2.estimateAffinePartial2D`` (RANSAC) on a downscaled grayscale frame
to estimate frame-to-frame translation, rotation, and uniform scale/zoom.
Falls back cleanly to median ``(dx, dy)`` translation if too few inliers exist.
"""

from __future__ import annotations

import cv2
import numpy as np


class CameraMotionEstimator:
    """Estimates frame-to-frame global translation ``(dx, dy)`` in full-res pixels.

    Uses an affine partial 2D fit (translation + rotation + scale) with RANSAC so
    foreground moving objects (drone, walking person) are rejected as outliers.
    """

    def __init__(self, work_width: int = 320, max_corners: int = 150) -> None:
        self.work_width = work_width
        self.max_corners = max_corners
        self._prev_gray: np.ndarray | None = None
        self.last_matrix: np.ndarray | None = None  # 2x3 affine matrix in full-res space

    def reset(self) -> None:
        self._prev_gray = None
        self.last_matrix = None

    def estimate(self, frame_bgr: np.ndarray) -> tuple[float, float]:
        """Return robust ``(dx, dy)`` shift from previous frame to current frame."""
        h, w = frame_bgr.shape[:2]
        scale = self.work_width / float(w) if w > self.work_width else 1.0
        if scale < 1.0:
            small = cv2.resize(
                frame_bgr,
                (int(round(w * scale)), int(round(h * scale))),
                interpolation=cv2.INTER_AREA,
            )
        else:
            small = frame_bgr
        gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

        if self._prev_gray is None or self._prev_gray.shape != gray.shape:
            self._prev_gray = gray
            self.last_matrix = None
            return 0.0, 0.0

        p0 = cv2.goodFeaturesToTrack(
            self._prev_gray,
            maxCorners=self.max_corners,
            qualityLevel=0.01,
            minDistance=12,
        )
        shift = (0.0, 0.0)
        self.last_matrix = None

        if p0 is not None and len(p0) >= 6:
            p1, status, _ = cv2.calcOpticalFlowPyrLK(self._prev_gray, gray, p0, None)
            if p1 is not None and status is not None:
                good_mask = status.reshape(-1) == 1
                good0 = p0[good_mask].reshape(-1, 2)
                good1 = p1[good_mask].reshape(-1, 2)
                inv_scale = 1.0 / scale

                if len(good0) >= 6:
                    mat, _ = cv2.estimateAffinePartial2D(
                        good0,
                        good1,
                        method=cv2.RANSAC,
                        ransacReprojThreshold=2.5,
                    )
                    if mat is not None:
                        full_mat = mat.copy()
                        full_mat[0, 2] *= inv_scale
                        full_mat[1, 2] *= inv_scale
                        self.last_matrix = full_mat
                        # Evaluate shift at frame center to include rotation/zoom
                        cx, cy = w * 0.5, h * 0.5
                        nx = full_mat[0, 0] * cx + full_mat[0, 1] * cy + full_mat[0, 2]
                        ny = full_mat[1, 0] * cx + full_mat[1, 1] * cy + full_mat[1, 2]
                        shift = (float(nx - cx), float(ny - cy))
                    else:
                        med = np.median(good1 - good0, axis=0)
                        shift = (float(med[0] * inv_scale), float(med[1] * inv_scale))

        self._prev_gray = gray
        return shift
