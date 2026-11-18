"""The geometry of a crop preview: where a box sits in the photo and inside its padded cut.

The engine cuts a preview (a crop variant with ``pad``, ``min_side`` and ``max_side``, see
:mod:`src.domain.derived_keys`); the review pane draws the item's outline over it, so Python
answers where the box is inside that cut with the same arithmetic.
"""

from __future__ import annotations

from typing import TYPE_CHECKING


if TYPE_CHECKING:
    from collections.abc import Sequence


def _normalized(bbox_norm: Sequence[float]) -> tuple[float, float, float, float]:
    if len(bbox_norm) != 4:
        raise ValueError(f'bbox_norm must have 4 elements, got {len(bbox_norm)}')
    x1, y1, x2, y2 = (round(float(v), 6) for v in bbox_norm)
    return x1, y1, x2, y2


def _pixel_edge(low: float, high: float, size: int) -> tuple[int, int]:
    start, end = max(0, int(low * size)), min(size, int(high * size))
    if end <= start < size and high > low:
        end = start + 1  # a sub-pixel box still covers the pixel it sits in
    return start, end


def pixel_box(bbox_norm: Sequence[float], width: int, height: int) -> tuple[int, int, int, int]:
    """The box in pixels, clamped to the image and at least one pixel on each side when it has
    any normalized area. ``ValueError`` for a box with no area or one outside the image."""
    x1, y1, x2, y2 = _normalized(bbox_norm)
    (bx1, bx2), (by1, by2) = _pixel_edge(x1, x2, width), _pixel_edge(y1, y2, height)
    if bx2 <= bx1 or by2 <= by1:
        raise ValueError(f'invalid bbox after pixel mapping: ({bx1},{by1},{bx2},{by2})')
    return bx1, by1, bx2, by2


def long_side(bbox_norm: Sequence[float], width: int, height: int) -> int:
    """The longest side of the box in pixels: the size of its plain, uncapped crop."""
    bx1, by1, bx2, by2 = pixel_box(bbox_norm, width, height)
    return max(bx2 - bx1, by2 - by1)


def padded_pixel_box(
    bbox_norm: Sequence[float], width: int, height: int, pad: float
) -> tuple[tuple[int, int, int, int], tuple[int, int, int, int]]:
    """``(context, box)`` in pixels: the box and the box grown by ``pad`` of its size on every
    side, clamped to the image. ``ValueError`` for a box with no area."""
    bx1, by1, bx2, by2 = pixel_box(bbox_norm, width, height)
    mx, my = round((bx2 - bx1) * pad), round((by2 - by1) * pad)
    context = (max(0, bx1 - mx), max(0, by1 - my), min(width, bx2 + mx), min(height, by2 + my))
    return context, (bx1, by1, bx2, by2)


def target_scale(longest: int, min_side: int, max_side: int) -> float:
    """The factor that brings the context's longest side into ``[min_side, max_side]``: up to
    ``min_side`` when smaller, down to ``max_side`` when larger, else 1."""
    if longest < min_side:
        return min_side / longest
    if longest > max_side:
        return max_side / longest
    return 1.0


def box_in_preview(
    bbox_norm: Sequence[float], width: int, height: int, pad: float
) -> tuple[float, float, float, float]:
    """The box inside its padded preview, each edge as a share of the preview's width or height.

    The preview is the padded context scaled as a whole, so the shares do not depend on
    ``min_side`` or ``max_side``. ``ValueError`` for a box with no area.
    """
    (cx1, cy1, cx2, cy2), (bx1, by1, bx2, by2) = padded_pixel_box(bbox_norm, width, height, pad)
    cw, ch = cx2 - cx1, cy2 - cy1
    return (
        (bx1 - cx1) / cw,
        (by1 - cy1) / ch,
        (bx2 - cx1) / cw,
        (by2 - cy1) / ch,
    )
