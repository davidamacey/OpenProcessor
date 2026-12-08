"""Ingest decodes a photo once: the whole-frame square, the letterbox, the crops and the blur
sums all read the one decoded frame (#217, owner decisions D1-D3)."""

from __future__ import annotations

import io

import numpy as np
import pytest
from PIL import Image, ImageOps

from src.clients.pe_encoder import PE_SIZE


async def _no_publish(*_a: object, **_k: object) -> None:
    return None


def _jpeg(width: int, height: int, orientation: int | None = None) -> bytes:
    rng = np.random.default_rng(width * 7 + height)
    pixels = rng.integers(0, 256, (height, width, 3), dtype=np.uint8)
    img = Image.fromarray(pixels)
    buf = io.BytesIO()
    if orientation is None:
        img.save(buf, 'JPEG', quality=90)
    else:
        exif = Image.Exif()
        exif[0x0112] = orientation
        img.save(buf, 'JPEG', quality=90, exif=exif.tobytes())
    return buf.getvalue()


def _reference_square(img: Image.Image, target: int = PE_SIZE) -> np.ndarray:
    """Shorter edge to ``target`` (Pillow BILINEAR, antialiased) on the whole frame, centre crop."""
    w, h = img.size
    scale = target / min(w, h)
    nw, nh = max(target, round(w * scale)), max(target, round(h * scale))
    full = np.asarray(img.resize((nw, nh), Image.BILINEAR))  # type: ignore[attr-defined]
    top, left = (nh - target) // 2, (nw - target) // 2
    return full[top : top + target, left : left + target]


@pytest.mark.parametrize('size', [(1600, 1200), (900, 1400), (640, 480), (200, 150), (336, 336)])
def test_whole_frame_square_is_the_full_frame_resized_then_centre_cropped(size) -> None:
    from scripts.bench.pe_preprocess import whole_frame_rgb_from_image

    img = Image.open(io.BytesIO(_jpeg(*size))).convert('RGB')
    out = whole_frame_rgb_from_image(img)
    assert out.shape == (PE_SIZE, PE_SIZE, 3)
    assert out.dtype == np.uint8
    np.testing.assert_array_equal(out, _reference_square(img))


def test_whole_frame_from_a_file_applies_exif_and_matches_the_decoded_frame(tmp_path) -> None:
    from scripts.bench.pe_preprocess import whole_frame_chw, whole_frame_rgb_from_image

    data = _jpeg(800, 500, orientation=6)
    path = tmp_path / 'rotated.jpg'
    path.write_bytes(data)
    upright = ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert('RGB')
    assert upright.size == (500, 800)
    chw = whole_frame_chw(str(path))
    assert chw is not None
    np.testing.assert_array_equal(chw.transpose(1, 2, 0), whole_frame_rgb_from_image(upright))


def _pillow_reference(data: bytes) -> np.ndarray:
    return np.asarray(ImageOps.exif_transpose(Image.open(io.BytesIO(data))).convert('RGB'))
