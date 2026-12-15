"""The size of a JPEG read from its header, with no decode (the Python trees open no picture)."""

from __future__ import annotations

import io
import struct

import pytest
from PIL import Image

from src.domain.jpeg_markers import frame_size, jpeg_size


def _jpeg(size: tuple[int, int], **save: object) -> bytes:
    out = io.BytesIO()
    Image.new('RGB', size).save(out, format='JPEG', **save)
    return out.getvalue()


@pytest.mark.parametrize('size', [(1000, 800), (3, 5), (1920, 1080), (65535 // 64, 7)])
def test_the_size_is_the_width_and_the_height_of_the_frame(size: tuple[int, int]) -> None:
    assert frame_size(_jpeg(size)) == size


def test_a_progressive_jpeg_has_its_size_too() -> None:
    assert frame_size(_jpeg((640, 480), progressive=True)) == (640, 480)


def test_a_jpeg_with_exif_before_its_frame_header_is_read_past_it() -> None:
    assert frame_size(_jpeg((200, 100), exif=b'Exif\x00\x00II*\x00\x08\x00\x00\x00\x00\x00')) == (
        200,
        100,
    )


@pytest.mark.parametrize(
    'data', [b'', b'\xff\xd8', b'not a jpeg at all', b'\xff\xd8\xff\xda\x00\x02']
)
def test_bytes_with_no_frame_header_are_refused(data: bytes) -> None:
    with pytest.raises(ValueError, match='frame header'):
        frame_size(data)


def _header_only(width: int, height: int, orientation: int | None = None) -> bytes:
    """SOI, an optional EXIF orientation, SOF0 claiming ``width x height``, EOI: no scan, about 40 bytes."""
    exif = b''
    if orientation is not None:
        tiff = b'II*\x00\x08\x00\x00\x00' + struct.pack('<HHHII', 1, 0x0112, 3, 1, orientation)
        tiff += b'\x00\x00\x00\x00\x00\x00\x00\x00'
        body = b'Exif\x00\x00' + tiff
        exif = b'\xff\xe1' + struct.pack('>H', len(body) + 2) + body
    sof = b'\xff\xc0' + struct.pack('>HBHHB', 11, 8, height, width, 1) + b'\x01\x11\x00'
    return b'\xff\xd8' + exif + sof + b'\xff\xd9'


def test_the_upright_size_is_the_frame_header_when_nothing_turns_the_picture() -> None:
    assert jpeg_size(_header_only(1920, 1440)) == (1920, 1440)
    assert jpeg_size(_header_only(1920, 1440, orientation=1)) == (1920, 1440)
    assert jpeg_size(_header_only(1920, 1440, orientation=3)) == (1920, 1440)


@pytest.mark.parametrize('orientation', [5, 6, 7, 8])
def test_a_quarter_turn_orientation_swaps_the_sides_the_engine_decodes_to(
    orientation: int,
) -> None:
    assert jpeg_size(_header_only(1920, 1440, orientation=orientation)) == (1440, 1920)


def test_the_upright_size_of_bytes_with_no_frame_header_is_refused() -> None:
    with pytest.raises(ValueError, match='frame header'):
        jpeg_size(b'\xff\xd8\xff\xd9')
