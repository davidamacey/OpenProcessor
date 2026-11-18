"""``scripts/bench/letterbox.py``: the Python letterbox the bench scripts compare against."""

from __future__ import annotations

import numpy as np
import pytest
from PIL import Image

from scripts.bench.letterbox import letterbox_to_square
from src.domain.image_geometry import undo_letterbox


class TestLetterboxRoundTrip:
    def test_shape_and_dtype(self) -> None:
        img = Image.new('RGB', (200, 100), (50, 100, 150))
        chw, scale, pad = letterbox_to_square(img, target=64)
        assert chw.shape == (1, 3, 64, 64)
        assert chw.dtype == np.uint8
        assert scale == pytest.approx(64 / 200)
        assert pad[0] == pytest.approx(0.0)
        assert pad[1] > 0.0

    def test_undo_letterbox_round_trip_sub_pixel(self) -> None:
        img = Image.new('RGB', (300, 150), (0, 0, 0))
        target = 128
        _, scale, pad = letterbox_to_square(img, target=target)

        # A box in original-image pixel space -> letterbox space -> undo
        # should recover the original within sub-pixel tolerance.
        orig_box = (30.0, 15.0, 200.0, 100.0)
        x1, y1, x2, y2 = orig_box
        letter_box = (
            x1 * scale + pad[0],
            y1 * scale + pad[1],
            x2 * scale + pad[0],
            y2 * scale + pad[1],
        )
        recovered = undo_letterbox(letter_box, scale, pad)
        for a, b in zip(orig_box, recovered, strict=True):
            assert a == pytest.approx(b, abs=1e-6)

    def test_zero_size_raises(self) -> None:
        img = Image.new('RGB', (0, 0))
        with pytest.raises(ValueError, match='degenerate'):
            letterbox_to_square(img, target=64)


def _expected_letterbox_pixels(img, target: int, fill=(114, 114, 114)) -> np.ndarray:
    """The canvas the letterbox pastes (PIL bilinear resize on a filled square), as NCHW uint8."""
    from PIL import Image as PILImage

    w, h = img.size
    scale = min(target / h, target / w)
    new_w, new_h = max(1, round(w * scale)), max(1, round(h * scale))
    canvas = PILImage.new('RGB', (target, target), fill)
    canvas.paste(
        img.resize((new_w, new_h), PILImage.BILINEAR),  # type: ignore[attr-defined]
        (int((target - new_w) / 2.0), int((target - new_h) / 2.0)),
    )
    return np.transpose(np.asarray(canvas), (2, 0, 1))[None, ...]


class TestLetterboxPixels:
    def test_random_images_of_several_shapes(self) -> None:
        from PIL import Image

        rng = np.random.default_rng(21)
        for w, h in ((64, 48), (300, 120), (17, 400), (640, 640)):
            img = Image.fromarray(rng.integers(0, 256, (h, w, 3), dtype=np.uint8))
            chw, _scale, _pad = letterbox_to_square(img, 160)
            assert chw.dtype == np.uint8
            np.testing.assert_array_equal(chw, _expected_letterbox_pixels(img, 160))

    def test_every_pixel_value(self) -> None:
        from PIL import Image

        values = np.arange(256, dtype=np.uint8)
        img = Image.fromarray(
            np.stack([values, values[::-1], np.roll(values, 5)], -1).reshape(16, 16, 3)
        )
        chw, _scale, _pad = letterbox_to_square(img, 16)
        np.testing.assert_array_equal(chw, _expected_letterbox_pixels(img, 16))

    def test_the_tensor_is_contiguous(self) -> None:
        from PIL import Image

        chw, _scale, _pad = letterbox_to_square(Image.new('RGB', (50, 30)), 64)
        assert chw.flags['C_CONTIGUOUS']
