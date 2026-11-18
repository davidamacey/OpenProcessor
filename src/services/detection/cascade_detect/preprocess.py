"""Image preprocessing shared by the cascade detectors."""

from __future__ import annotations

import io

from PIL import Image, ImageOps, UnidentifiedImageError


# =============================================================================
# Preprocessing helpers
# =============================================================================


def _decode_jpeg(jpeg_bytes: bytes) -> Image.Image:
    """Decode JPEG bytes to an EXIF-transposed RGB PIL image.

    Raises:
        ValueError: If the bytes cannot be parsed as an image (a malformed header, a frame too
            large to decode).
    """
    if not jpeg_bytes:
        msg = 'empty crop bytes'
        raise ValueError(msg)
    try:
        img: Image.Image = Image.open(io.BytesIO(jpeg_bytes))
        img = ImageOps.exif_transpose(img)
        if img.mode != 'RGB':
            img = img.convert('RGB')
    except (UnidentifiedImageError, Image.DecompressionBombError, SyntaxError, TypeError) as exc:
        msg = f'crop is not a readable image: {exc}'
        raise ValueError(msg) from exc
    return img
