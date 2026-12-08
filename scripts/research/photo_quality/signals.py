"""Run R5: per-photo signals, sharpness and exposure of one picture and the face summary.

Sharpness is the engine's definition (``engine/crates/frame_engine/kernels/prep.cu``, ``lap_sums``): the
integer grey ``(9798 r + 19235 g + 3735 b + 16384) >> 15`` and the 4-neighbour Laplacian with the
border mirrored without repeating the edge pixel, variance from the sums. It is computed here on
the CPU at a long edge of ``LONG_EDGE`` px, not on the engine's full frame.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
from PIL import Image, ImageOps


if TYPE_CHECKING:
    from collections.abc import Mapping, Sequence
    from pathlib import Path

LONG_EDGE = 1024
EXPOSURE_LOW = 5
EXPOSURE_HIGH = 250
EXPOSURE_SHARE = 0.25
MIN_FACE_SIDE = 64


def grey_bt601(rgb: np.ndarray) -> np.ndarray:
    """The engine's integer grey of an HxWx3 uint8 array, as int32."""
    r, g, b = (rgb[..., c].astype(np.int32) for c in range(3))
    return (r * 9798 + g * 19235 + b * 3735 + 16384) >> 15


def laplacian_variance(grey: np.ndarray) -> float:
    """Variance of the 4-neighbour Laplacian, mirrored border, from the exact integer sums."""
    h, w = grey.shape
    if h < 2 or w < 2:
        return 0.0
    p = np.pad(grey.astype(np.int64), 1, mode='reflect')
    lap = p[1:-1, :-2] + p[1:-1, 2:] + p[:-2, 1:-1] + p[2:, 1:-1] - 4 * p[1:-1, 1:-1]
    n = lap.size
    total, squares = int(lap.sum()), int((lap * lap).sum())
    return (n * squares - total * total) / (n * n)


def exposure_shares(grey: np.ndarray) -> tuple[float, float]:
    """Share of grey values at or below ``EXPOSURE_LOW`` and at or above ``EXPOSURE_HIGH``."""
    return float((grey <= EXPOSURE_LOW).mean()), float((grey >= EXPOSURE_HIGH).mean())


def exposure_bad(low: float, high: float) -> bool:
    return low > EXPOSURE_SHARE or high > EXPOSURE_SHARE


def load_rgb(path: Path, long_edge: int = LONG_EDGE) -> tuple[np.ndarray, tuple[int, int]]:
    """RGB array with the long edge at most ``long_edge`` and the oriented original size ``(w, h)``."""
    with Image.open(path) as img:
        w, h = img.size
        original = (h, w) if img.getexif().get(0x0112) in (5, 6, 7, 8) else (w, h)
        img.draft('RGB', (long_edge, long_edge))
        rgb = ImageOps.exif_transpose(img).convert('RGB')
    if max(rgb.size) > long_edge:
        rgb.thumbnail((long_edge, long_edge), Image.Resampling.LANCZOS)
    return np.asarray(rgb), original


def photo_signals(rgb: np.ndarray) -> dict[str, float | bool]:
    grey = grey_bt601(rgb)
    low, high = exposure_shares(grey)
    return {
        'lap_var': laplacian_variance(grey),
        'low_share': low,
        'high_share': high,
        'exposure_bad': exposure_bad(low, high),
    }


def face_summary(
    faces: Sequence[Mapping[str, float | bool]],
    *,
    closed_cut: float | None,
    smile_cut: float | None,
    min_side: int = MIN_FACE_SIDE,
) -> dict[str, float | int]:
    """Counts the face tier reads; only frontal faces of at least ``min_side`` px count.

    ``side_px`` is the short side of the detected box in pixels of the photo as given,
    ``frontal`` the landmark test of ``eyes.frontal``, ``largest_face`` the largest such side
    as a share of the photo's short side (``photo_short``).
    """
    used = [f for f in faces if f['side_px'] >= min_side and f['frontal']]
    closed = sum(1 for f in used if closed_cut is not None and f['closed'] >= closed_cut)
    smiling = sum(1 for f in used if smile_cut is not None and f['smile'] >= smile_cut)
    largest = max((float(f['side_px']) / float(f['photo_short']) for f in used), default=0.0)
    return {
        'n_frontal': len(used),
        'largest_face': largest,
        'n_closed': closed,
        'n_smiling': smiling,
    }
