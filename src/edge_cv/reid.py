"""Lightweight appearance embedding extractor for occlusion Re-ID.

Produces a compact L2-normalized descriptor combining HSV color histograms
and a downsampled spatial patch vector. Zero extra weights or downloads,
<0.2 ms per crop on CPU.
"""

from __future__ import annotations

import cv2
import numpy as np


def extract_appearance(
    frame_bgr: np.ndarray,
    box_xyxy: np.ndarray,
    patch_size: int = 8,
    hist_bins: int = 8,
) -> np.ndarray:
    """Compute an L2-normalized appearance vector for ``box_xyxy``."""
    h, w = frame_bgr.shape[:2]
    x1 = int(max(0, min(w - 1, round(float(box_xyxy[0])))))
    y1 = int(max(0, min(h - 1, round(float(box_xyxy[1])))))
    x2 = int(max(x1 + 1, min(w, round(float(box_xyxy[2])))))
    y2 = int(max(y1 + 1, min(h, round(float(box_xyxy[3])))))
    crop = frame_bgr[y1:y2, x1:x2]

    hsv = cv2.cvtColor(crop, cv2.COLOR_BGR2HSV)
    h_hist = cv2.calcHist([hsv], [0], None, [hist_bins], [0, 180]).ravel()
    s_hist = cv2.calcHist([hsv], [1], None, [hist_bins], [0, 256]).ravel()
    v_hist = cv2.calcHist([hsv], [2], None, [hist_bins], [0, 256]).ravel()

    small = cv2.resize(crop, (patch_size, patch_size), interpolation=cv2.INTER_AREA)
    gray_patch = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY).astype(np.float32).ravel() / 255.0

    vec = np.concatenate([h_hist, s_hist, v_hist, gray_patch]).astype(np.float32)
    norm = float(np.linalg.norm(vec))
    if norm > 1e-6:
        vec /= norm
    return vec


def cosine_similarity(a: np.ndarray | None, b: np.ndarray | None) -> float:
    """Return cosine similarity in [-1, 1]; returns 0.0 if either is None."""
    if a is None or b is None:
        return 0.0
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom <= 1e-6:
        return 0.0
    return float(np.dot(a, b) / denom)
