"""The size of a JPEG read from its header, with no decode (the Python trees open no picture)."""

from __future__ import annotations

import io

import pytest
from PIL import Image

from src.domain.jpeg_markers import frame_size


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
