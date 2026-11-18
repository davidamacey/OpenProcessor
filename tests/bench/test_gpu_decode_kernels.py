"""The torch kernels of the GPU decode spike against the CPU functions they replace.

Run on CPU torch: geometry, fill, the integer blur math and the grey conversion are
device-independent, so an exact match here is an exact match on the GPU for the same pixels; the
resampling is held to the tensor gate (T) of the parent plan.
"""

from __future__ import annotations

import cv2
import numpy as np
import pytest

from scripts.bench import gpu_decode_kernels as k


torch = pytest.importorskip('torch')


def _photo(h: int, w: int, seed: int = 0) -> np.ndarray:
    """Smooth gradients plus texture: closer to a photo than white noise (resampling of pure
    noise exaggerates every rounding difference)."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float64)
    base = np.stack(
        [128 + 100 * np.sin(xx / 37 + c) * np.cos(yy / 53 - c) for c in range(3)], axis=-1
    )
    return np.clip(base + rng.normal(0, 6, size=base.shape), 0, 255).astype(np.uint8)


def test_gray_is_opencv_rgb2gray_bit_for_bit() -> None:
    rgb = np.random.default_rng(3).integers(0, 256, size=(97, 131, 3), dtype=np.uint8)
    ref = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    np.testing.assert_array_equal(k.gray_u8(torch.from_numpy(rgb)).numpy(), ref)
    every = np.stack(np.meshgrid(np.arange(256), np.arange(256), indexing='ij'), -1)
    for blue in (0, 77, 255):
        cube = np.concatenate([every, np.full((256, 256, 1), blue)], axis=-1).astype(np.uint8)
        np.testing.assert_array_equal(
            k.gray_u8(torch.from_numpy(cube)).numpy(), cv2.cvtColor(cube, cv2.COLOR_RGB2GRAY)
        )


def test_whole_frame_square_shape_and_dtype() -> None:
    rgb = _photo(900, 1600)
    for mode in ('antialias', 'area', 'dct8'):
        out = k.whole_frame_u8(torch.from_numpy(rgb), mode=mode)
        assert out.dtype == torch.uint8
        assert tuple(out.shape) == (336, 336, 3)
    with pytest.raises(ValueError, match='mode'):
        k.whole_frame_u8(torch.from_numpy(rgb), mode='nearest')
