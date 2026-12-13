"""Draw the blur and the cover into a picture and write the copy's files (plan 15 section 4.10).

Input is the whole frame the image engine made (never the original, so a RAW or a HEIC photo is handled by the engine),
and the boxes to cover; output is the bytes of ``full.jpg`` and of each thumbnail of the share, all cut from the
burned frame and written **without metadata** (no EXIF, no GPS, no thumbnail of the unburned picture); only the colour
profile is kept so the colours stay right.

* ``blur``: the rectangle is cropped, blurred with Pillow's ``ImageFilter.GaussianBlur`` (its ``radius`` is the
  standard deviation, https://pillow.readthedocs.io/en/stable/reference/ImageFilter.html) and pasted back;
* ``cover``: the rectangle is filled opaque with ``ImageDraw.rectangle``
  (https://pillow.readthedocs.io/en/stable/reference/ImageDraw.html);
* the thumbnails are ``Image.thumbnail`` of the burned frame and every file is written with ``Image.save`` and no
  ``exif`` argument (https://pillow.readthedocs.io/en/stable/reference/Image.html).

This runs in a worker job (``privacy_redact``), never in a request handler. It decodes the engine's own derived JPEG
(``tests/library/test_no_python_pixels.py`` guards ``src/services/library`` and ``src/domain``, which this is not part
of: the picture comes from the engine already cut and the job only draws on it).
"""

from __future__ import annotations

import io
from typing import TYPE_CHECKING, Final

from PIL import Image, ImageDraw, ImageFilter, ImageOps

from src.domain.derived_keys import RENDITIONS
from src.domain.outbound_keys import FULL
from src.domain.redaction import pixel_rects


if TYPE_CHECKING:
    from collections.abc import Sequence

    from src.domain.redaction import Covered

COVER_FILL: Final = (0, 0, 0)
FULL_QUALITY: Final = 90
PRINT_QUALITY: Final = 95
JPEG: Final = 'JPEG'


class FrameUnreadableError(ValueError):
    """The frame is not a picture Pillow can decode."""


def _burn(frame: Image.Image, boxes: Sequence[Covered]) -> None:
    """Draw every box into ``frame``, in place."""
    draw = ImageDraw.Draw(frame)
    for rect in pixel_rects(boxes, frame.width, frame.height):
        region = (rect.x1, rect.y1, rect.x2, rect.y2)
        if rect.style == 'cover':
            draw.rectangle((rect.x1, rect.y1, rect.x2 - 1, rect.y2 - 1), fill=COVER_FILL)
        else:
            frame.paste(
                frame.crop(region).filter(ImageFilter.GaussianBlur(rect.blur_radius)), region
            )


def _encode(frame: Image.Image, quality: int, icc_profile: bytes | None) -> bytes:
    out = io.BytesIO()
    options: dict[str, object] = {'quality': quality}
    if icc_profile:
        options['icc_profile'] = icc_profile
    frame.save(out, JPEG, **options)
    return out.getvalue()


def _open_upright(frame_bytes: bytes) -> tuple[Image.Image, bytes | None]:
    try:
        with Image.open(io.BytesIO(frame_bytes)) as opened:
            icc_profile = opened.info.get('icc_profile')
            return ImageOps.exif_transpose(opened).convert('RGB'), icc_profile
    except (OSError, ValueError, Image.DecompressionBombError) as exc:
        raise FrameUnreadableError(str(exc)) from exc


def burn_crop(crop_bytes: bytes, boxes: Sequence[Covered]) -> bytes:
    """A crop file (a slot of a print) with the boxes drawn on, as one JPEG with no EXIF and its colour profile kept.
    The boxes are in the crop's own coordinates (:func:`src.domain.redaction.in_crop`).

    Raises:
        FrameUnreadableError: the bytes are not a picture.
    """
    frame, icc_profile = _open_upright(crop_bytes)
    _burn(frame, boxes)
    return _encode(frame, PRINT_QUALITY, icc_profile)


def burn_frame(frame_bytes: bytes, boxes: Sequence[Covered]) -> dict[str, bytes]:
    """The files of one picture copy by name (``full.jpg`` and one per rendition), cut from the burned frame.

    The frame is turned upright by its orientation tag first (the boxes are in the upright frame), made RGB, drawn on,
    and written with no EXIF.

    Raises:
        FrameUnreadableError: the bytes are not a picture.
    """
    frame, icc_profile = _open_upright(frame_bytes)
    _burn(frame, boxes)
    files = {f'{FULL}.jpg': _encode(frame, FULL_QUALITY, icc_profile)}
    for rendition in sorted(RENDITIONS, key=lambda r: -r.long_side):
        frame.thumbnail((rendition.long_side, rendition.long_side), Image.Resampling.LANCZOS)
        files[f'{rendition.name}.jpg'] = _encode(frame, rendition.quality, icc_profile)
    return files
