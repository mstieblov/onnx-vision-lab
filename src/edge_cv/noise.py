"""Lightweight analog/RF video interference simulator and fast denoising helpers."""

from __future__ import annotations

import cv2
import numpy as np


def apply_rf_noise(
    frame: np.ndarray,
    level: float,
    rng: np.random.Generator,
) -> np.ndarray:
    """Inject simulated RF/analog link interference into a BGR frame.

    ``level`` is in [0.0, 1.0]:
    - Adds Gaussian snow scaled by ``level``.
    - Adds occasional horizontal static scanline bands.
    - Rarely adds a short heavy burst frame (simulating momentary link drop).
    """
    if level <= 0.0:
        return frame

    clamped = min(1.0, float(level))
    out = frame.astype(np.float32)

    # 1. Gaussian snow
    sigma = 10.0 + 55.0 * clamped
    noise = rng.normal(0.0, sigma, size=out.shape).astype(np.float32)
    out += noise

    # 2. Horizontal scanline glitch bands
    h, w = frame.shape[:2]
    n_bands = int(round(1 + 5 * clamped))
    for _ in range(n_bands):
        if rng.random() < (0.35 + 0.5 * clamped):
            band_h = int(rng.integers(2, max(4, int(h * (0.015 + 0.04 * clamped)))))
            y0 = int(rng.integers(0, max(1, h - band_h)))
            band_noise = rng.integers(0, 256, size=(band_h, w, 1), dtype=np.uint8).astype(
                np.float32
            )
            alpha = 0.25 + 0.55 * clamped
            out[y0 : y0 + band_h] = (1.0 - alpha) * out[y0 : y0 + band_h] + alpha * band_noise

    # 3. Occasional momentary signal dropout burst
    if rng.random() < (0.03 * clamped):
        out *= float(rng.uniform(0.35, 0.7))

    return np.clip(out, 0, 255).astype(np.uint8)


def denoise_frame(frame: np.ndarray, mode: str) -> np.ndarray:
    """Apply fast edge-friendly denoising prior to detection."""
    if mode == "median":
        return cv2.medianBlur(frame, 3)
    if mode == "gaussian":
        return cv2.GaussianBlur(frame, (3, 3), 0)
    return frame
