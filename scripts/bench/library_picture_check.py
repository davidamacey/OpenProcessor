"""A second decoder's verdict on a picture the product refused as undecodable (metadata parity, row 1).

The product ends a TIFF the frame engine cannot read, and a camera RAW it cannot read either as the JPEG inside
it or as the sensor data (LibRaw, in full), with the kind ``undecodable_picture``. Counting such a file as "not
served by design" on the product's word alone would hide a decoder bug behind a refusal, so the harness decodes
the same file itself and accepts the refusal only when its decoders cannot read it either:

- Pillow (libjpeg and libtiff, https://pillow.readthedocs.io/en/stable/reference/Image.html#PIL.Image.open) for
  the picture: the largest of ExifTool's ``PreviewImage``, ``JpgFromRaw`` and ``OtherImage`` for a RAW (read with
  ``exiftool -b``, https://exiftool.org/exiftool_pod.html), the file itself for anything else;
- for a RAW also rawpy, the Python binding of LibRaw (``rawpy.imread`` opens and unpacks, ``postprocess`` develops;
  every LibRaw failure is a ``rawpy.LibRawError``, https://letmaik.github.io/rawpy/api/exceptions.html), on the
  RAW file. It is a second build of the decoder family the engine uses, so it proves the file readable, not the
  engine's output right.

A file either decoder reads stays a failure of the bar.
"""

from __future__ import annotations

import io
import re
from typing import TYPE_CHECKING, Any

from PIL import Image, UnidentifiedImageError

from src.domain.raw_formats import RAW_SUFFIXES


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path

PICTURE_TAGS = frozenset({'PreviewImage', 'JpgFromRaw', 'OtherImage'})
_RAW_FILE_TYPES = frozenset(suffix.removeprefix('.') for suffix in RAW_SUFFIXES)
_BINARY = re.compile(r'^\(Binary data (\d+) bytes')


def largest_picture_tag(row: dict[str, Any]) -> str | None:
    """The ``Group:Tag`` of the largest picture a reference row lists, or ``None`` when it lists none."""
    best: tuple[int, str] | None = None
    for key, value in row.items():
        found = _BINARY.match(str(value))
        if key.rsplit(':', 1)[-1] in PICTURE_TAGS and found and int(found[1]) > 0:
            size = int(found[1])
            if best is None or size > best[0]:
                best = (size, key)
    return best[1] if best else None


def decodes(source: bytes | Path) -> bool:
    """Whether Pillow opens and decodes every pixel of ``source`` (encoded bytes or a file).

    Pillow's own limits apply, so a decompression bomb is no picture here either; a truncated image
    raises (``LOAD_TRUNCATED_IMAGES`` is off), as the engine's strict host route does."""
    try:
        opened = Image.open(io.BytesIO(source) if isinstance(source, bytes) else source)
        opened.load()
    except (OSError, SyntaxError, ValueError, UnidentifiedImageError, Image.DecompressionBombError):
        return False
    return True


def is_raw_row(row: dict[str, Any]) -> bool:
    """Whether ExifTool reads the file as a camera RAW (by its content: a ``.TIF`` of a Phase One back is an ``IIQ``)."""
    return str(row.get('File:FileType', '')).lower() in _RAW_FILE_TYPES


def raw_decodes(path: Path) -> bool:
    """Whether rawpy (LibRaw) opens, unpacks and develops the camera RAW at ``path`` (test-side second decoder).

    Raises:
        ModuleNotFoundError: rawpy is not installed (``requirements-test.txt`` pins it).
    """
    import rawpy

    try:
        with rawpy.imread(str(path)) as raw:
            raw.postprocess(half_size=True, use_camera_wb=True)
    except (rawpy.LibRawError, rawpy.NotSupportedError):
        return False
    return True


def verified_undecodable(
    refused: Iterable[Path],
    reference: dict[str, dict[str, Any]],
    read_tag: Callable[[Path, str], bytes],
    raw_decoder: Callable[[Path], bool] = raw_decodes,
) -> frozenset[str]:
    """The files of ``refused`` (host paths) that no second decoder can read: Pillow for the picture, and for a
    camera RAW also ``raw_decoder`` for the RAW itself.

    ``read_tag(path, "Group:Tag")`` gives the bytes of one tag as ``exiftool -b`` prints them.
    ``reference`` maps a path, as a string, to its ExifTool row; a row that lists a RAW picture names the
    tag to read, any other file is decoded as a whole. A file with no row is not verified: the
    product's claim has nothing to be checked against."""
    verified = set()
    for path in refused:
        row = reference.get(str(path))
        if row is None:
            continue
        tag = largest_picture_tag(row)
        raw = is_raw_row(row)
        if raw and tag is None:
            picture_readable = False  # no JPEG inside to read: the RAW itself is the only picture
        else:
            picture_readable = decodes(read_tag(path, tag) if tag else path)
        if not picture_readable and not (raw and raw_decoder(path)):
            verified.add(str(path))
    return frozenset(verified)
