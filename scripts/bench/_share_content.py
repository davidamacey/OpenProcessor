"""Does a zip entry hold a planted photo? Compared by content, not by name (lane c15-kit3).

A share zip of a details choice other than ``keep`` holds copies with their tags rewritten by the front's
ExifTool (``zip_job._write_zip`` with ``share=True``: allow-list copies), so the bytes of a copy differ from the
stored original while the entropy-coded picture data stays the same. An entry therefore matches a planted photo
when its bytes are the planted bytes (``keep``) or when its decoded pixels are (every choice). A file Pillow cannot
decode (a video) is compared by bytes only.
"""

from __future__ import annotations

import hashlib
import io
from typing import TYPE_CHECKING

from PIL import Image, UnidentifiedImageError


if TYPE_CHECKING:
    from collections.abc import Mapping

PixelKey = tuple[
    str, tuple[int, int]
]  # colour mode and size: the cheap test before the pixels are read


def sha256(blob: bytes) -> str:
    return hashlib.sha256(blob).hexdigest()


def pixel_key(blob: bytes) -> PixelKey | None:
    """Mode and size of the picture in ``blob`` (read from the header), ``None`` when it is no picture."""
    try:
        with Image.open(io.BytesIO(blob)) as image:
            return image.mode, image.size
    except (UnidentifiedImageError, OSError):
        return None


def pixel_digest(blob: bytes) -> str | None:
    """SHA-256 of the decoded pixels, ``None`` when ``blob`` is no picture."""
    try:
        with Image.open(io.BytesIO(blob)) as image:
            return sha256(image.tobytes())
    except (UnidentifiedImageError, OSError):
        return None


def leaked_entries(entries: Mapping[str, bytes], planted: Mapping[str, bytes]) -> list[str]:
    """``entry -> planted file`` for every zip entry whose bytes or decoded pixels are those of a planted photo.

    ``planted`` is ``{file name: bytes}`` of the photos no share may serve. Pixels are read only for an entry whose
    mode and size are those of some planted photo, so a zip of a few hundred pictures is cheap to judge.
    """
    by_bytes = {sha256(blob): name for name, blob in planted.items()}
    by_pixels: dict[PixelKey, dict[str, str]] = {}
    for name, blob in planted.items():
        key, digest = pixel_key(blob), pixel_digest(blob)
        if key is not None and digest is not None:
            by_pixels.setdefault(key, {})[digest] = name
    found = []
    for entry, blob in entries.items():
        same = by_bytes.get(sha256(blob))
        if same is None:
            key = pixel_key(blob)
            if key in by_pixels:
                same = by_pixels[key].get(pixel_digest(blob) or '')
        if same is not None:
            found.append(f'{entry} is the content of {same}')
    return found
