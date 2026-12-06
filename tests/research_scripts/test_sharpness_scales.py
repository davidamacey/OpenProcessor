"""The sharpness-at-several-edges tool: a coarse edge averages grain away, a small frame is unchanged."""

from __future__ import annotations

import numpy as np
from PIL import Image

from scripts.research.photo_quality import sharpness_scales
from src.domain.quality_signals import fitted_size


def _grain(size: tuple[int, int], sigma: float, seed: int = 0) -> Image.Image:
    rng = np.random.default_rng(seed)
    grey = np.clip(128 + rng.normal(0, sigma, (size[1], size[0])), 0, 255).astype(np.uint8)
    return Image.fromarray(np.stack([grey] * 3, axis=-1), 'RGB')


def test_small_frame_is_the_same_at_every_edge() -> None:
    img = _grain((300, 200), 6.0)
    small, large = sharpness_scales.sharpness_at(img, [1024, 2048])
    assert small == large > 0


def test_grain_scores_lower_at_the_coarse_edge() -> None:
    img = _grain((3000, 2000), 6.0)
    fine, coarse = sharpness_scales.sharpness_at(img, [2048, 1024])
    assert fine > 3 * coarse
    assert fitted_size(3000, 2000, 1024) == (1024, 683)
