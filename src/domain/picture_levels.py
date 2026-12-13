"""The picture pyramid of a photo: the cuts a deep-zoom viewer can ask for (plan 17 section 4). Pure.

The first level is the preview (at most :data:`PREVIEW_SIDE` px long). The next ones are the whole-frame cuts the
editor already asks the image file route for (:data:`EDITOR_LEVELS`, ``max_dim``), those above the preview only, up to
the first one at or above the photo's long side. Using the editor's values keeps the derived files to the ones that
exist: the route stores one file per distinct ``max_dim``. A level never serves more pixels than the photo has, so its
size is the photo's long side when that is smaller than the level.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Final


PREVIEW_SIDE: Final = 1600
EDITOR_LEVELS: Final = (1280, 2560, 4096, 8192)
"""The ``max_dim`` values of the editor's whole-frame levels (``EDITOR_LEVELS`` in ``zoomPan.ts``)."""


@dataclass(frozen=True)
class PictureLevel:
    """One level: ``max_dim`` is the image file route's value, ``None`` for the preview; the size is the picture's."""

    max_dim: int | None
    width: int
    height: int


def _sized(width: int, height: int, side: int, max_dim: int | None) -> PictureLevel:
    scale = min(side, max(width, height)) / max(width, height)
    return PictureLevel(max_dim, max(1, round(width * scale)), max(1, round(height * scale)))


def picture_levels(width: int, height: int) -> list[PictureLevel]:
    """The levels of a photo of ``width`` x ``height``, smallest first.

    Raises:
        ValueError: a size that is not positive.
    """
    if width <= 0 or height <= 0:
        raise ValueError(f'a photo size must be positive, got {width} x {height}')
    long_side = max(width, height)
    levels = [_sized(width, height, PREVIEW_SIDE, None)]
    reached = PREVIEW_SIDE
    for side in EDITOR_LEVELS:
        if side <= PREVIEW_SIDE:
            continue
        if long_side <= reached:
            break
        levels.append(_sized(width, height, side, side))
        reached = side
    return levels
