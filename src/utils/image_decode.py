"""What Pillow raises on a file it cannot read; the lane that deletes the crop cache removes it."""

from __future__ import annotations

from PIL import Image


#: What Pillow raises on a file it cannot read: ``OSError`` (``UnidentifiedImageError``,
#: truncated, I/O), ``ValueError``/``TypeError`` (bad mode, malformed EXIF), ``SyntaxError`` (a
#: broken PNG chunk) and ``DecompressionBombError`` (a frame past ``MAX_IMAGE_PIXELS``).
IMAGE_DECODE_ERRORS: tuple[type[Exception], ...] = (
    OSError,
    ValueError,
    TypeError,
    SyntaxError,
    Image.DecompressionBombError,
)
