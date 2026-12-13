"""The geometry and the quantisation of the focus grid (plan 17 section 6): the same cases the Rust
``grid_shape`` and ``grid_rects`` tests of ``engine/crates/frame_engine/src/branches/signals_tests.rs`` pin, and the byte
a cell variance stores as."""

from __future__ import annotations

import math

import numpy as np
import pytest

from src.domain.focus_grid import (
    GRID_VMAX,
    FocusGridError,
    cell_edges,
    focus_grid,
    grid_shape,
    quantise,
)


def test_the_grid_has_32_cells_on_the_long_side_and_the_short_side_in_proportion() -> None:
    assert grid_shape(1024, 768) == (24, 32)
    assert grid_shape(768, 1024) == (32, 24)
    assert grid_shape(1024, 1024) == (32, 32)
    # 32 * 683 / 1024 = 21.34 and 32 * 688 / 1024 = 21.5 (half up)
    assert grid_shape(1024, 683) == (21, 32)
    assert grid_shape(1024, 688) == (22, 32)
    # a panorama keeps one row; a picture under 32 px has one cell per pixel at most
    assert grid_shape(1024, 3) == (1, 32)
    assert grid_shape(10, 3) == (3, 10)
    assert grid_shape(1, 1) == (1, 1)
    assert grid_shape(0, 5) == (0, 0)


def test_the_cells_tile_an_axis_with_integer_edges() -> None:
    # the first cells of a 1000 x 750 picture are [0, 31), [31, 62) across and [0, 31), [31, 62) down
    assert cell_edges(32, 1000)[:3] == [0, 31, 62]
    assert cell_edges(32, 1000)[-1] == 1000
    assert cell_edges(24, 750)[:3] == [0, 31, 62]
    assert cell_edges(24, 750)[-2:] == [718, 750]
    assert cell_edges(24, 768)[-2:] == [736, 768]
    widths = np.diff(cell_edges(32, 1000))
    assert widths.min() >= 1
    assert widths.sum() == 1000


def test_a_cell_variance_stores_on_a_log_scale_clamped_to_a_byte() -> None:
    assert quantise(0.0) == 0
    assert quantise(-3.0) == 0
    assert quantise(GRID_VMAX) == 255
    assert quantise(10 * GRID_VMAX) == 255
    half = math.expm1(math.log1p(GRID_VMAX) / 2)
    assert quantise(half) == 128  # 127.5 rounds half up
    assert quantise(60.0) == round(255 * math.log1p(60.0) / math.log1p(GRID_VMAX))


def _sums(width: int, height: int, *, total: int, squares: int) -> np.ndarray:
    pic_w, pic_h = (1024, 768) if (width, height) == (4000, 3000) else (width, height)
    rows, cols = grid_shape(pic_w, pic_h)
    xs, ys = cell_edges(cols, pic_w), cell_edges(rows, pic_h)
    cells = [
        [(xs[c + 1] - xs[c]) * (ys[r + 1] - ys[r]), total, squares]
        for r in range(rows)
        for c in range(cols)
    ]
    return np.array(cells, np.int64).reshape(rows, cols, 3)


def test_a_cell_is_the_byte_of_its_own_laplacian_variance() -> None:
    sums = _sums(100, 60, total=0, squares=0)
    sums[0, 0] = [sums[0, 0, 0], 0, sums[0, 0, 0] * 400]  # variance 400 in the top left cell
    got = focus_grid(sums, 100, 60)
    assert (got.cols, got.rows) == (32, 19)
    assert len(got.cells) == 32 * 19
    assert got.cells[0] == quantise(400.0)
    assert set(got.cells[1:]) == {0}


def test_a_large_photo_is_gridded_on_the_picture_the_engine_measures() -> None:
    got = focus_grid(_sums(4000, 3000, total=0, squares=0), 4000, 3000)
    assert (got.cols, got.rows) == (32, 24)


def test_a_grid_of_another_shape_is_refused() -> None:
    with pytest.raises(FocusGridError):
        focus_grid(np.zeros((10, 10, 3), np.int64), 100, 60)


def test_a_cell_with_the_wrong_pixel_count_is_refused() -> None:
    sums = _sums(100, 60, total=0, squares=0)
    sums[3, 4, 0] += 1
    with pytest.raises(FocusGridError):
        focus_grid(sums, 100, 60)
