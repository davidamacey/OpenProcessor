"""The photo's sharpness and exposure, reduced from the engine's integer sums.

The engine's ``signals`` branch answers five sums of one picture (``quality_sums``, see
:data:`src.domain.frame_engine_outputs.QUALITY_SUMS`); its ``faces`` branch answers three sums per
face box (``face_blur_sums``: pixels, Laplacian sum, Laplacian sum of squares). The definitions are
run R5's (``docs/research/photo_quality_eval.md``, ``scripts/research/photo_quality/signals.py``):
sharpness is the variance of the 4-neighbour Laplacian, ``(n * squares - sum^2) / n^2``, and a
picture under 2 pixels on a side has none (0.0), because the device's mirrored border makes a
one-pixel axis read itself. One reduction serves the photo and its faces.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from src.domain.colours import ColourHit, pick_colours


if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    import numpy as np

#: The long edge of the picture the sums are taken from; a smaller frame is used as it is.
LONG_EDGE = 1024
#: The blur limit a library starts with: a photo whose sharpness is below it is a suggested reject and is
#: ``low`` for the quality filter. Fitted on the 1024 px scale to flag the share of real photos the 2048 px
#: limit of 30 flagged (about 1 in 70); evidence in ``docs/research/sharpness_thresholds.md``. A change of
#: :data:`LONG_EDGE` changes the scale of every stored sharpness, so it re-fits this and the two constants
#: that follow it (``memory_scoring.SHARP_SPAN``, ``print_layout.NEUTRAL_SHARPNESS``).
DEFAULT_BLUR_MAX = 60.0
#: A grey value at or below this is dark, at or above :data:`EXPOSURE_HIGH` bright.
EXPOSURE_LOW = 5
EXPOSURE_HIGH = 250
_MIN_SIDE = 2
#: The rows of ``colour_counts``: the whole picture, then its centre box.
_COLOUR_ROWS = 2


@dataclass(frozen=True)
class QualityValues:
    """What ``photo_signals`` stores: ``sharpness`` is the Laplacian variance, ``exposure`` the larger
    of the dark and bright shares, so ``exposure > 0.25`` is run R5's "exposure bad"."""

    sharpness: float
    exposure: float
    colours: tuple[ColourHit, ...] | None = None
    """Up to three colours (an index into :data:`src.domain.colours.PALETTE` and its strength), the
    strongest first; empty when no colour is prominent, ``None`` when the engine did not count colours."""


def exposure_shares(pixels: int, dark: int, bright: int) -> tuple[float, float] | None:
    """The dark and bright shares of a box from its ``box_exposure`` row (pixels, dark, bright); ``None``
    when the row counts no pixel (a box the engine cut nothing for), so no share is invented."""
    if pixels <= 0:
        return None
    return dark / pixels, bright / pixels


def sharpness_from_sums(pixels: int, total: int, squares: int, width: int, height: int) -> float:
    """The Laplacian variance of a ``width`` x ``height`` picture from its exact integer sums; 0.0
    when a side is under 2 pixels or there are no pixels."""
    if pixels <= 0 or width < _MIN_SIDE or height < _MIN_SIDE:
        return 0.0
    return (pixels * squares - total * total) / (pixels * pixels)


def fitted_size(width: int, height: int, side: int) -> tuple[int, int]:
    """The size ``PIL.Image.thumbnail((side, side))`` gives a ``width`` x ``height`` picture: the
    long side fits ``side``, the aspect is kept, nothing is enlarged (the engine's ``fit_size``)."""
    if width <= side and height <= side:
        return width, height
    aspect = width / height

    def pick(number: float, key: Callable[[float], float]) -> int:
        """The floor or the ceiling of ``number``, whichever ``key`` ranks lower (the floor on a
        tie, as Python's ``min`` keeps the first), at least 1."""
        lo, hi = math.floor(number), math.ceil(number)
        return max(1, hi if key(hi) < key(lo) else lo)

    if aspect >= 1.0:
        return side, pick(side / aspect, lambda n: 0.0 if n == 0 else abs(aspect - side / n))
    return pick(side * aspect, lambda n: abs(aspect - n / side)), side


def photo_quality(
    sums: Sequence[int],
    width: int,
    height: int,
    colour_counts: Sequence[Sequence[int]] | None = None,
) -> QualityValues:
    """The values of one photo's ``quality_sums`` row (pixels, Laplacian sum, sum of squares, dark
    count, bright count) for a frame of ``width`` x ``height`` pixels, and its ``colour_counts``
    (the whole picture's row and its centre box's) when the engine answered them.

    Raises:
        ValueError: the row does not hold five sums or counts no pixel, or the colour counts are not
            two rows of twelve counts of at least one pixel (the engine answered no picture; a failed
            branch is never stored as a value).
    """
    if len(sums) != 5:  # the five sums of the wire
        raise ValueError(f'quality_sums holds {len(sums)} values, not 5')
    pixels, total, squares, dark, bright = (int(v) for v in sums)
    if pixels <= 0:
        raise ValueError('quality_sums counts no pixels')
    fitted_w, fitted_h = fitted_size(width, height, LONG_EDGE)
    return QualityValues(
        sharpness_from_sums(pixels, total, squares, fitted_w, fitted_h),
        max(dark / pixels, bright / pixels),
        None if colour_counts is None else _colours(colour_counts),
    )


def _colours(colour_counts: Sequence[Sequence[int]]) -> tuple[ColourHit, ...]:
    if len(colour_counts) != _COLOUR_ROWS:
        raise ValueError(f'colour_counts holds {len(colour_counts)} rows, not {_COLOUR_ROWS}')
    whole, centre = colour_counts
    return tuple(pick_colours(whole, centre))


def _clamped_side(low: float, high: float, limit: int) -> int:
    """The pixels between two box edges rounded half to even and clamped to ``0..limit``, as the
    engine's ``blur_rect`` does."""
    return max(0, min(round(high), limit)) - max(0, min(round(low), limit))


def face_sharpness(sums: np.ndarray, boxes: np.ndarray, width: int, height: int) -> list[float]:
    """The sharpness of each face from its ``face_blur_sums`` row; ``boxes`` are the faces' pixel
    boxes ``x1 y1 x2 y2`` in the frame of ``width`` x ``height``. A box under 2 pixels on a side
    once clamped to the frame, or one the engine summed nothing for, is 0.0."""
    out: list[float] = []
    for (pixels, total, squares), (x1, y1, x2, y2) in zip(
        sums.reshape(-1, 3).tolist(), boxes.reshape(-1, 4).tolist(), strict=True
    ):
        out.append(
            sharpness_from_sums(
                pixels,
                total,
                squares,
                _clamped_side(x1, x2, width),
                _clamped_side(y1, y2, height),
            )
        )
    return out
