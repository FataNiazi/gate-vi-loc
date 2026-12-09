"""
Label perturbations for the robustness experiments.

All functions return new Frame objects and never modify their input.
"""

from __future__ import annotations
from dataclasses import replace
import numpy as np
from .data import Frame


def add_pixel_noise(frames: list[Frame], sigma_px: float, rng: np.random.Generator) -> list[Frame]:
    """
    Add Gaussian noise to every visible labelled corner.

    Args:
        frames: Frames to perturb.
        sigma_px: Noise standard deviation in pixels (0: unchanged copies).
        rng: Random generator.

    Returns:
        A new list of Frames.
    """
    out = []

    for f in frames:
        corners = f.corners_px.copy()

        if sigma_px > 0 and f.num_detections:
            corners = corners + rng.normal(0.0, sigma_px, size=corners.shape)
            corners[~f.visible] = np.nan

        out.append(replace(f, corners_px=corners))

    return out


def add_outliers(frames: list[Frame], rate: float, image_size: tuple[int, int],
                 rng: np.random.Generator) -> list[Frame]:
    """
    Replace visible corners with uniformly random pixels, each with probability 'rate'.

    Args:
        frames: Frames to perturb.
        rate: Outlier probability per visible corner, in [0, 1].
        image_size: (width, height) in pixels.
        rng: Random generator.

    Returns:
        A new list of Frames.
    """
    w, h = image_size
    out = []

    for f in frames:
        corners = f.corners_px.copy()

        if rate > 0 and f.num_detections:
            hit = f.visible & (rng.random(f.visible.shape) < rate)
            n = int(hit.sum())
            corners[hit] = np.column_stack([rng.uniform(0, w - 1, n), rng.uniform(0, h - 1, n)])

        out.append(replace(f, corners_px=corners))

    return out


def add_dropout(frames: list[Frame], seconds: float, period: float,
                rng: np.random.Generator) -> list[Frame]:
    """
    Remove all detections inside periodic windows.

    Window n covers '[t0 + phase + n * period, t0 + phase + n * period + seconds)'
    with 'phase' drawn uniformly from '[0, period)'.

    Args:
        frames: Frames to perturb, in time order.
        seconds: Window length in seconds (0: unchanged copies).
        period: Time between window starts in seconds (must exceed 'seconds').
        rng: Random generator.

    Returns:
        A new list of Frames.
    """

    if seconds <= 0 or not frames:
        return [replace(f) for f in frames]

    if period <= seconds:
        raise ValueError(f"dropout period ({period} s) must exceed the window length ({seconds} s)")

    t0 = frames[0].t + rng.uniform(0.0, period)
    out = []

    for f in frames:
        in_window = f.t >= t0 and ((f.t - t0) % period) < seconds

        if in_window and f.num_detections:
            out.append(replace(f, corners_px=np.empty((0, 4, 2)), visible=np.empty((0, 4), bool),
                               bbox_px=np.empty((0, 4))))
        else:
            out.append(replace(f))

    return out


def dropout_mask(frames: list[Frame], original: list[Frame]) -> np.ndarray:
    """
    Which frames lost their detections to 'add_dropout'.

    Args:
        frames: Perturbed frames.
        original: The frames before perturbation (same order).

    Returns:
        (F,) bool.
    """

    return np.array([o.num_detections > 0 and f.num_detections == 0
                     for f, o in zip(frames, original)])
