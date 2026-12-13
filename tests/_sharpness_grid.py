"""The cells of the engine's ``sharpness_grid`` (``signals::grid_rects`` in
``engine/crates/frame_engine/src/branches/signals.rs``) as rectangles, for the tests that check its answer. The shape
and the integer edges are the product's own (:mod:`src.domain.focus_grid`)."""

from __future__ import annotations

from src.domain.focus_grid import cell_edges, grid_shape


__all__ = ['grid_rects', 'grid_shape']


def grid_rects(w: int, h: int) -> list[tuple[int, int, int, int]]:
    """The cells as ``x1, y1, x2, y2`` (end exclusive), row by row from the top left."""
    rows, cols = grid_shape(w, h)
    xs, ys = cell_edges(cols, w), cell_edges(rows, h)
    return [(xs[c], ys[r], xs[c + 1], ys[r + 1]) for r in range(rows) for c in range(cols)]
