"""The padded context cut of a box, used by the thumbnail of a very small box.

The preview route no longer renders: the engine writes the preview as a crop variant (see
:mod:`src.services.curation.derived_files`). What stays is :func:`render_preview`, which
:class:`~src.services.curation.image_serving.ThumbnailCache` calls for a box under 32 pixels (lane D4b
removes both). Resampling is ``Image.Resampling.LANCZOS``: Pillow's handbook (Concepts, Filters)
rates it high quality for both upscaling and downscaling.
"""

from __future__ import annotations

import io
from typing import TYPE_CHECKING

from PIL import Image, ImageOps

from src.domain.preview_geometry import padded_pixel_box, target_scale


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path


def render_preview(
    image_path: Path,
    bbox_norm: Sequence[float],
    *,
    pad: float,
    min_side: int,
    max_side: int,
) -> bytes:
    """Open, exif-rotate, cut the padded context, scale it with LANCZOS, JPEG-encode."""
    with Image.open(image_path) as src:
        img = ImageOps.exif_transpose(src)
        if img.mode != 'RGB':
            img = img.convert('RGB')
        context, _box = padded_pixel_box(bbox_norm, *img.size, pad)
        cut = img.crop(context)
    cw, ch = cut.size
    scale = target_scale(max(cw, ch), min_side, max_side)
    size = (max(1, round(cw * scale)), max(1, round(ch * scale)))
    if size != cut.size:
        cut = cut.resize(size, Image.Resampling.LANCZOS)
    buf = io.BytesIO()
    cut.save(buf, format='JPEG', quality=88)
    return buf.getvalue()


__all__ = ['render_preview']
