"""The pixels of a burned copy (plan 15 section 4.10): a blur changes what is inside its rectangle and nothing
outside, a cover is one opaque colour, the thumbnails are cut from the burned frame, and no file carries metadata."""

from __future__ import annotations

import io
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from src.domain.derived_keys import RENDITIONS
from src.domain.redaction import Covered
from src.services.privacy import redaction_render as render


SAMPLE = Path(__file__).resolve().parents[1] / 'fixtures' / 'sample_image.jpg'
"""The public sample picture the GPU tests also use (640 x 480)."""
BLUR = Covered('face', 'blur', (0.25, 0.25, 0.5, 0.5))
COVER = Covered('plate', 'cover', (0.6, 0.6, 0.9, 0.8))
MCU = 17


def _pixels(data: bytes) -> np.ndarray:
    with Image.open(io.BytesIO(data)) as image:
        return np.asarray(image.convert('RGB')).astype(int)


def _region(array: np.ndarray, box: tuple[float, float, float, float]) -> np.ndarray:
    height, width = array.shape[:2]
    return array[
        int(box[1] * height) : int(box[3] * height), int(box[0] * width) : int(box[2] * width)
    ]


def _outside(array: np.ndarray, boxes: list[Covered]) -> np.ndarray:
    keep = np.ones(array.shape[:2], dtype=bool)
    height, width = array.shape[:2]
    for b in boxes:
        x1, y1, x2, y2 = b.box
        # a JPEG block is 16 x 16 pixels: the blocks that touch the rectangle are re-encoded with it
        keep[
            max(0, int(y1 * height) - MCU) : int(y2 * height) + MCU,
            max(0, int(x1 * width) - MCU) : int(x2 * width) + MCU,
        ] = False
    return keep


@pytest.fixture(scope='module')
def frame() -> bytes:
    return SAMPLE.read_bytes()


@pytest.fixture(scope='module')
def burned(frame: bytes) -> dict[str, bytes]:
    return render.burn_frame(frame, [BLUR, COVER])


def test_the_copy_holds_the_whole_frame_and_each_rendition(burned: dict[str, bytes]) -> None:
    assert set(burned) == {'full.jpg', *(f'{r.name}.jpg' for r in RENDITIONS)}


def test_a_blur_changes_the_pixels_inside_its_rectangle_and_leaves_the_rest(
    frame: bytes, burned: dict[str, bytes]
) -> None:
    plain = _pixels(render.burn_frame(frame, [])['full.jpg'])
    after = _pixels(burned['full.jpg'])
    inside_plain, inside_after = _region(plain, BLUR.box), _region(after, BLUR.box)
    assert np.abs(inside_plain - inside_after).mean() > 2.0
    assert inside_after.std() < inside_plain.std()  # smoother, not just different
    keep = _outside(after, [BLUR, COVER])
    assert np.array_equal(plain[keep], after[keep])


def test_a_cover_is_one_opaque_colour(burned: dict[str, bytes]) -> None:
    inner = _region(_pixels(burned['full.jpg']), (0.62, 0.62, 0.88, 0.78))
    assert inner.max() <= 12  # black through the JPEG's own rounding, whatever lay below


def test_the_renditions_are_cut_from_the_burned_frame_never_the_original(
    frame: bytes, burned: dict[str, bytes]
) -> None:
    plain = render.burn_frame(frame, [])
    for rendition in RENDITIONS:
        name = f'{rendition.name}.jpg'
        inner = (0.65, 0.65, 0.85, 0.75)
        assert _region(_pixels(burned[name]), inner).max() <= 40, name
        assert _region(_pixels(plain[name]), inner).max() > 40, (
            name
        )  # the unburned one shows something there


def test_a_rendition_is_never_larger_than_its_long_side(burned: dict[str, bytes]) -> None:
    for rendition in RENDITIONS:
        with Image.open(io.BytesIO(burned[f'{rendition.name}.jpg'])) as image:
            assert max(image.size) <= rendition.long_side


def test_no_file_carries_exif_or_gps(frame: bytes) -> None:
    with Image.open(io.BytesIO(frame)) as source:
        exif = Image.Exif()
        exif[0x010F] = 'A Camera Maker'
        exif[0x8825] = {1: 'N', 2: (52.0, 31.0, 12.0)}
        out = io.BytesIO()
        source.save(out, 'JPEG', exif=exif.tobytes())
    assert b'A Camera Maker' in out.getvalue()
    for name, data in render.burn_frame(out.getvalue(), [BLUR]).items():
        with Image.open(io.BytesIO(data)) as image:
            assert len(image.getexif()) == 0, name
        assert b'A Camera Maker' not in data, name
        assert b'Exif' not in data[:64], name


def test_the_colour_profile_is_kept() -> None:
    source = io.BytesIO()
    Image.new('RGB', (64, 64), (200, 10, 10)).save(source, 'JPEG', icc_profile=b'\x00' * 128)
    for data in render.burn_frame(source.getvalue(), []).values():
        with Image.open(io.BytesIO(data)) as image:
            assert image.info.get('icc_profile') == b'\x00' * 128


def test_a_picture_with_an_orientation_tag_is_drawn_on_upright() -> None:
    wide = Image.new('RGB', (200, 100), (240, 240, 240))
    exif = Image.Exif()
    exif[0x0112] = 6  # rotate 90 clockwise to display: the upright frame is 100 x 200
    data = io.BytesIO()
    wide.save(data, 'JPEG', exif=exif.tobytes())
    files = render.burn_frame(data.getvalue(), [Covered('face', 'cover', (0.0, 0.0, 1.0, 0.5))])
    after = _pixels(files['full.jpg'])
    assert after.shape[:2] == (200, 100)
    assert after[:90].max() <= 12
    assert after[110:].min() >= 200


def test_bytes_that_are_not_a_picture_are_refused() -> None:
    with pytest.raises(render.FrameUnreadableError):
        render.burn_frame(b'not a picture', [BLUR])
