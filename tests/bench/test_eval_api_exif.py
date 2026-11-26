"""``write_exif_time`` writes the capture time even into a file whose IFD0 ExifTool cannot read."""

from __future__ import annotations

import shutil
import struct
from typing import TYPE_CHECKING

import pytest
from PIL import Image

from scripts.bench._eval_api import write_exif_time


if TYPE_CHECKING:
    from pathlib import Path


pytestmark = pytest.mark.skipif(
    shutil.which('exiftool') is None, reason='exiftool is not installed'
)

TAKEN = '2019:07:04 12:30:00'
TAG_STRIP_OFFSETS = 0x0111
TAG_STRIP_BYTE_COUNTS = 0x0117
TYPE_LONG = 4


def _corrupt_ifd0_exif() -> bytes:
    """A TIFF block whose IFD0 strip data lies far past the end (ExifTool: "Error reading OtherImageStart data in IFD0")."""
    entries = [(TAG_STRIP_OFFSETS, 0x00F00000), (TAG_STRIP_BYTE_COUNTS, 0x00100000)]
    ifd = struct.pack('<H', len(entries))
    for tag, value in entries:
        ifd += struct.pack('<HHII', tag, TYPE_LONG, 1, value)
    ifd += struct.pack('<I', 0)
    return b'Exif\x00\x00' + b'II*\x00' + struct.pack('<I', 8) + ifd


def _read_time(path: Path) -> str:
    from exiftool import ExifToolHelper

    with ExifToolHelper() as et:
        tags = et.get_tags(str(path), ['EXIF:DateTimeOriginal'])
    return str(tags[0]['EXIF:DateTimeOriginal'])


def test_a_file_with_a_corrupt_ifd0_gets_the_time(tmp_path: Path) -> None:
    photo = tmp_path / 'bad_ifd0.jpg'
    Image.new('RGB', (16, 16), 'gray').save(photo, exif=_corrupt_ifd0_exif())

    write_exif_time(photo, TAKEN)

    assert _read_time(photo) == TAKEN


def test_a_file_that_cannot_be_rebuilt_fails_naming_it(tmp_path: Path) -> None:
    photo = tmp_path / 'not_a_photo.jpg'
    photo.write_bytes(b'this is not an image')

    with pytest.raises(RuntimeError, match=r'not_a_photo\.jpg'):
        write_exif_time(photo, TAKEN)
