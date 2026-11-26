"""A second decoder's verdict on a picture the product refused as undecodable (metadata parity, row 1).

The product ends a camera RAW whose embedded JPEG, or a TIFF, the frame engine cannot read with the kind
``undecodable_picture``. Counting such a file as "not served by design" on the product's word alone
would hide a decoder bug behind a refusal, so the harness decodes the same picture itself with Pillow
(libjpeg and libtiff, https://pillow.readthedocs.io/en/stable/reference/Image.html#PIL.Image.open) and
accepts the refusal only when Pillow cannot read it either. A picture Pillow reads stays a failure of
the bar.

The picture is the one the product decodes: the largest of ExifTool's ``PreviewImage``, ``JpgFromRaw``
and ``OtherImage`` for a RAW (read with ``exiftool -b``, https://exiftool.org/exiftool_pod.html), the
file itself for anything else.
"""

from __future__ import annotations

import io
import re
from typing import TYPE_CHECKING, Any

from PIL import Image, UnidentifiedImageError


if TYPE_CHECKING:
    from collections.abc import Callable, Iterable
    from pathlib import Path

PICTURE_TAGS = frozenset({'PreviewImage', 'JpgFromRaw', 'OtherImage'})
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


def verified_undecodable(
    refused: Iterable[Path],
    reference: dict[str, dict[str, Any]],
    read_tag: Callable[[Path, str], bytes],
) -> frozenset[str]:
    """The files of ``refused`` (host paths) whose picture Pillow cannot decode either.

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
        picture = read_tag(path, tag) if tag else path
        if not decodes(picture):
            verified.add(str(path))
    return frozenset(verified)
