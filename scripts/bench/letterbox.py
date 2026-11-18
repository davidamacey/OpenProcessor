"""The Python letterbox of a PIL image, kept for the bench scripts and their tests.

The product letterboxes inside the frame engine (the geometry is
:func:`src.domain.image_geometry.letterbox_geometry`); these two functions are the Python reference
the bench scripts compare against.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np

from src.domain.image_geometry import letterbox_geometry
from src.utils.stage_timing import stage_timer


if TYPE_CHECKING:
    from PIL import Image


def letterbox_to_square(
    img: Image.Image,
    target: int,
    fill: tuple[int, int, int] = (114, 114, 114),
) -> tuple[np.ndarray, float, tuple[float, float]]:
    """Letterbox (aspect-preserving pad) a PIL image to ``target`` x ``target``.

    Returns:
        Tuple ``(chw, scale, (pad_w, pad_h))``:

        * ``chw``: ``(1, 3, target, target)`` uint8 array of RGB pixels
          (the engine scales them to ``[0, 1]`` itself).
        * ``scale``: Uniform scale factor applied to width and height.
        * ``(pad_w, pad_h)``: Pixel padding on the left/top edges (the
          canvas is centered, so right/bottom padding is implied).

    Raises:
        ValueError: If ``img`` has a zero-size dimension.
    """
    from PIL import Image as PILImage

    lb = letterbox_geometry(*img.size, target)

    with stage_timer('letterbox'):
        resized = img.resize((lb.new_w, lb.new_h), PILImage.Resampling.BILINEAR)

        canvas = PILImage.new('RGB', (target, target), fill)
        canvas.paste(resized, (lb.left, lb.top))

        chw = np.ascontiguousarray(np.asarray(canvas).transpose(2, 0, 1))[None]
        return chw, lb.scale, (lb.pad_w, lb.pad_h)
