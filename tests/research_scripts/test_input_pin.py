"""input_pin: the preprocessing equals the product's rule, and the two output files round-trip."""

from __future__ import annotations

import hashlib
import json
import struct
from pathlib import Path

import numpy as np
import pytest

from scripts.research.detector_speed import input_pin
from src.domain.image_geometry import Letterbox, letterbox_rect


ROOT = Path(__file__).resolve().parents[2]
PHOTOS = ROOT / 'export' / 'weights' / 'public_photos'
CHECK_PHOTOS = [PHOTOS / '000000206487.jpg', PHOTOS / '000000286553.jpg']
GEOMETRY_GOLDEN = ROOT / 'engine' / 'crates' / 'frame_engine' / 'tests' / 'golden' / 'geometry.json'


def _weights(n_in: int, n_out: int) -> np.ndarray:
    """``geometry.rs`` ``filter_weights(.., antialias=true)`` as a dense ``[n_out, n_in]`` float32 matrix."""
    scale = n_in / n_out
    stretch = max(scale, 1.0)
    out = np.zeros((n_out, n_in), dtype=np.float64)
    for i in range(n_out):
        centre = (i + 0.5) * scale
        first = max(int(np.floor(centre - stretch + 0.5)), 0)
        stop = min(int(np.floor(centre + stretch + 0.5)), n_in)
        xs = np.arange(first, stop, dtype=np.float64)
        row = np.maximum(1.0 - np.abs((xs - centre + 0.5) / stretch), 0.0)
        out[i, first:stop] = row / row.sum()
    return out.astype(np.float32)


def _engine_letterbox(
    rgb: np.ndarray, width: int, height: int, fill: int, lb: Letterbox
) -> np.ndarray:
    """The kernel's arithmetic: float32 horizontal pass, float32 vertical pass, round half even."""
    wx = _weights(rgb.shape[1], lb.new_w)
    wy = _weights(rgb.shape[0], lb.new_h)
    mid = np.einsum('xw,hwc->hxc', wx, rgb.astype(np.float32), dtype=np.float32)
    scaled = np.einsum('yh,hxc->yxc', wy, mid, dtype=np.float32)
    canvas = np.full((height, width, 3), fill, dtype=np.uint8)
    canvas[lb.top : lb.top + lb.new_h, lb.left : lb.left + lb.new_w] = np.clip(
        np.rint(scaled), 0, 255
    ).astype(np.uint8)
    return canvas


def test_the_square_geometry_is_the_rust_golden_row_for_row() -> None:
    golden = json.loads(GEOMETRY_GOLDEN.read_text())['letterbox']
    assert len(golden) > 1000
    for w, h, target, new_w, new_h, left, top, scale, pad_w, pad_h in golden[::37]:
        lb = letterbox_rect(w, h, target, target)
        assert (lb.new_w, lb.new_h, lb.left, lb.top) == (new_w, new_h, left, top)
        assert (lb.scale, lb.pad_w, lb.pad_h) == (scale, pad_w, pad_h)


def test_the_rect_geometry_centres_each_axis_on_its_own_side() -> None:
    # frame_engine detect_tests: 1920x1080 in 640x384 is 640x360 with 12 rows above and below
    wide = letterbox_rect(1920, 1080, 640, 384)
    assert (wide.new_w, wide.new_h, wide.left, wide.top) == (640, 360, 0, 12)
    tall = letterbox_rect(1080, 1920, 384, 640)
    assert (tall.new_w, tall.new_h, tall.left, tall.top) == (360, 640, 12, 0)
    # an odd margin puts the extra pixel right/below (floor division of the margin)
    odd = letterbox_rect(1000, 501, 640, 384)
    assert (odd.left, odd.top) == ((640 - odd.new_w) // 2, (384 - odd.new_h) // 2)


@pytest.mark.parametrize('photo', CHECK_PHOTOS, ids=lambda p: p.name)
@pytest.mark.parametrize('size', [(640, 640), (640, 384)], ids=['square', 'rect'])
def test_the_pixels_equal_the_engine_arithmetic_within_one_level(
    photo: Path, size: tuple[int, int]
) -> None:
    from PIL import Image

    width, height = size
    with Image.open(photo) as img:
        rgb = np.asarray(img.convert('RGB'))
        tensor = input_pin.preprocess(img, width, height)
    assert tensor.shape == (3, height, width)
    assert tensor.dtype == np.float32
    lb = letterbox_rect(rgb.shape[1], rgb.shape[0], width, height)
    want = _engine_letterbox(rgb, width, height, 114, lb).transpose(2, 0, 1)
    levels = np.rint(tensor * 255.0)
    # the tensor is bytes over 255, exactly
    assert np.array_equal(tensor, levels.astype(np.float32) / np.float32(255.0))
    assert int(np.abs(levels - want).max()) <= 1
    # the margin is the fill value
    if lb.top:
        assert (levels[:, : lb.top] == 114).all()
    if lb.left:
        assert (levels[:, :, : lb.left] == 114).all()


def test_the_pin_files_round_trip(tmp_path: Path) -> None:
    pin = input_pin.build(CHECK_PHOTOS, 64, 64, input_name='images', rows=5)
    assert pin.tensor.shape == (5, 3, 64, 64)
    # rows repeat the sorted photos in order
    assert np.array_equal(pin.tensor[0], pin.tensor[2])
    assert not np.array_equal(pin.tensor[0], pin.tensor[1])
    npz, raw = input_pin.write(pin, tmp_path / 'pin')

    with np.load(npz) as z:
        assert list(z.files) == ['images']
        assert np.array_equal(z['images'], pin.tensor)

    header, tensor = input_pin.read_raw(raw)
    assert np.array_equal(tensor, pin.tensor)
    assert header['shape'] == [5, 3, 64, 64]
    assert header['dtype'] == 'float32'
    assert header['preprocessing']['fill'] == 114
    assert [s['sha256'] for s in header['sources']] == [
        hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(CHECK_PHOTOS)
    ]
    blob = raw.read_bytes()
    assert blob[:8] == b'OPPIN1\0\0'
    (n,) = struct.unpack('<Q', blob[8:16])
    assert len(blob) == 16 + n + tensor.size * 4


def test_a_damaged_raw_file_is_refused(tmp_path: Path) -> None:
    pin = input_pin.build(CHECK_PHOTOS[:1], 32, 32, input_name='images')
    _, raw = input_pin.write(pin, tmp_path / 'pin')
    raw.write_bytes(raw.read_bytes()[:-4])
    with pytest.raises(ValueError, match='bytes'):
        input_pin.read_raw(raw)


def test_the_default_rows_fill_the_largest_batch() -> None:
    pin = input_pin.build(CHECK_PHOTOS, 16, 16, input_name='images')
    assert pin.tensor.shape == (64, 3, 16, 16)


def test_a_folder_takes_the_first_count_in_sorted_order(tmp_path: Path) -> None:
    for name in ('b.jpg', 'a.jpg', 'c.jpg'):
        (tmp_path / name).write_bytes(CHECK_PHOTOS[0].read_bytes())
    (tmp_path / 'note.txt').write_text('x')
    got = input_pin.list_photos([tmp_path], count=2)
    assert [p.name for p in got] == ['a.jpg', 'b.jpg']
    with pytest.raises(SystemExit):
        input_pin.list_photos([tmp_path], count=9)
