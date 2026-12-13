"""The focus grid of a photo: how sharp each cell of a coarse grid is, one byte a cell (plan 17 section 6).

The engine's ``signals`` branch cuts the 1,024 pixel picture it measures into cells and answers each cell's pixel
count and the two Laplacian sums of its own rectangle (``sharpness_grid``, :data:`src.domain.frame_engine_outputs.SHARPNESS_GRID`).
This module is the geometry of that grid and the one rule that makes a stored byte of a cell: the Laplacian variance of
the cell (:func:`src.domain.quality_signals.sharpness_from_sums`), on a log scale. A cell's variance is a per-cell
value, not on the scale of the whole picture's ``photo_signals.sharpness``, so the two are compared only through a
registered check, never by a bare number.

The geometry is the Rust ``grid_shape`` and ``grid_rects`` of ``engine/crates/frame_engine/src/branches/signals.rs``;
``tests/domain/test_focus_grid.py`` pins the same cases as its tests.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from src.domain.quality_signals import LONG_EDGE, fitted_size, sharpness_from_sums


if TYPE_CHECKING:
    import numpy as np

GRID_COLS: Final = 32
"""Cells on the long side of the picture (fewer when the side has fewer pixels)."""
GRID_VMAX: Final = 4096
"""The cell variance that stores as 255; a sharper cell stores as 255 too. A starting value, set so a sharp cell of a
1,024 pixel picture is well below it and a smooth one is near 0 [P]."""
_CELL_SUMS: Final = 3


class FocusGridError(ValueError):
    """The engine's grid is not the grid of the photo it answered for: it is refused, never stored."""


@dataclass(frozen=True)
class FocusGrid:
    """What ``photo_focus_grids`` stores: ``cols`` x ``rows`` cells, row by row from the top left, one byte each."""

    cols: int
    rows: int
    cells: bytes


def grid_shape(width: int, height: int) -> tuple[int, int]:
    """``(rows, cols)`` of the grid of a ``width`` x ``height`` picture: :data:`GRID_COLS` cells on the long side (at
    most one per pixel) and ``round(GRID_COLS * short / long)`` on the short side, half up, at least 1 and at most
    one per pixel; ``(0, 0)`` for an empty picture."""
    long, short = max(width, height), min(width, height)
    if short <= 0:
        return 0, 0
    along = min(GRID_COLS, long)
    across = min(max((2 * GRID_COLS * short + long) // (2 * long), 1), short)
    return (across, along) if width >= height else (along, across)


def cell_edges(cells: int, side: int) -> list[int]:
    """The ``cells + 1`` edges of an axis of ``side`` pixels cut into ``cells`` cells: edge ``k`` is ``k * side //
    cells``, so the cells tile the axis with no gap or overlap."""
    return [k * side // cells for k in range(cells + 1)]


def quantise(variance: float) -> int:
    """The stored byte of a cell variance: ``round(255 * clamp(log1p(v) / log1p(GRID_VMAX), 0, 1))``, rounding half up."""
    scaled = math.log1p(max(variance, 0.0)) / math.log1p(GRID_VMAX)
    return math.floor(255 * min(scaled, 1.0) + 0.5)


def focus_grid(sums: np.ndarray, width: int, height: int) -> FocusGrid:
    """The grid to store for a ``width`` x ``height`` photo from the engine's ``sharpness_grid`` ``sums`` (INT64
    ``[rows, cols, 3]``: pixels, Laplacian sum, Laplacian sum of squares of each cell).

    Raises:
        FocusGridError: the tensor is not the grid of the picture the engine measures for this photo, or a cell
            does not hold the pixels of its own rectangle.
    """
    pic_w, pic_h = fitted_size(width, height, LONG_EDGE)
    rows, cols = grid_shape(pic_w, pic_h)
    if rows == 0 or tuple(sums.shape) != (rows, cols, _CELL_SUMS):
        msg = f'a {width} x {height} photo has a {rows} x {cols} grid, not {tuple(sums.shape)}'
        raise FocusGridError(msg)
    xs, ys = cell_edges(cols, pic_w), cell_edges(rows, pic_h)
    cells = bytearray()
    for r in range(rows):
        for c in range(cols):
            cell_w, cell_h = xs[c + 1] - xs[c], ys[r + 1] - ys[r]
            pixels, total, squares = (int(v) for v in sums[r, c])
            if pixels != cell_w * cell_h:
                msg = f'cell {r},{c} holds {pixels} pixels, its rectangle {cell_w * cell_h}'
                raise FocusGridError(msg)
            cells.append(quantise(sharpness_from_sums(pixels, total, squares, cell_w, cell_h)))
    return FocusGrid(cols, rows, bytes(cells))
