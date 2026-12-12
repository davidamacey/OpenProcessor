"""The cells of the engine's ``sharpness_grid`` (``signals::grid_rects`` in
``engine/crates/frame_engine/src/branches/signals.rs``), written out for the tests that check its
answer: 32 cells on the long side (at most one per pixel), the short side in proportion (half up,
at least 1, at most one per pixel), integer edges ``k * side // n``, row by row."""

from __future__ import annotations


GRID_LONG = 32


def grid_shape(w: int, h: int) -> tuple[int, int]:
    """``(rows, cols)`` of the grid of a ``w x h`` picture."""
    long, short = max(w, h), min(w, h)
    along = min(GRID_LONG, long)
    across = max(1, min(short, (2 * GRID_LONG * short + long) // (2 * long)))
    return (across, along) if w >= h else (along, across)


def grid_rects(w: int, h: int) -> list[tuple[int, int, int, int]]:
    """The cells as ``x1, y1, x2, y2`` (end exclusive), row by row from the top left."""
    rows, cols = grid_shape(w, h)
    return [
        (c * w // cols, r * h // rows, (c + 1) * w // cols, (r + 1) * h // rows)
        for r in range(rows)
        for c in range(cols)
    ]
