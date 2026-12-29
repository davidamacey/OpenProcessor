#!/usr/bin/env python3
"""Small grids of mask values and the run lengths pycocotools gives for them at a display size.

Writes ``tests/fixtures/vision/mask_runs.json`` for ``engine/crates/mask_outline``. The mask of a case
is computed here with numpy: the grid scaled up bilinearly (``align_corners=False``) in float64,
foreground above 0. Its runs are what ``pycocotools.mask.encode`` writes for that mask, and the file's
uncompressed counts are proven by ``pycocotools.mask.frPyObjects`` to encode to the same bytes, so the
form is the one any COCO reader takes. Its box is ``pycocotools.mask.toBbox`` as ``[x0, y0, x1, y1)``.

``--check`` exits 1 when the committed file differs (a pre-commit hook).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from _vision_files import render_json, run
from pycocotools import mask as coco_mask


if TYPE_CHECKING:
    from numpy.typing import NDArray


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / 'tests' / 'fixtures' / 'vision' / 'mask_runs.json'
SCRIPT = 'scripts/codegen/mask_run_goldens.py'


def _axis(pixels: int, cells: int) -> tuple[NDArray[Any], NDArray[Any], NDArray[Any]]:
    place = np.clip((np.arange(pixels) + 0.5) * cells / pixels - 0.5, 0, cells - 1)
    first = np.floor(place).astype(int)
    return first, np.minimum(first + 1, cells - 1), place - first


def scaled_mask(grid: NDArray[Any], width: int, height: int) -> NDArray[Any]:
    """``grid`` (rows by columns) scaled to ``height`` by ``width``, foreground above 0."""
    values = grid.astype(np.float64)
    left, right, fx = _axis(width, values.shape[1])
    top, bottom, fy = _axis(height, values.shape[0])
    rows = values[:, left] * (1 - fx) + values[:, right] * fx
    fy = fy[:, None]
    mask: NDArray[Any] = (rows[top] * (1 - fy) + rows[bottom] * fy > 0).astype(np.uint8)
    return mask


def runs_of(mask: NDArray[Any]) -> list[int]:
    """The uncompressed COCO counts of ``mask``: down each column, background first."""
    pixels = mask.flatten(order='F')
    edges = np.flatnonzero(np.diff(pixels)) + 1
    counts = [int(n) for n in np.diff(np.concatenate(([0], edges, [pixels.size])))]
    return [0, *counts] if pixels[0] else counts


def _case(name: str, table: list[str], width: int, height: int) -> dict[str, Any]:
    """``table`` draws the grid: ``#`` is inside, ``.`` outside, ``0`` on the edge (exactly 0)."""
    grid = np.array([[{'#': 2.5, '.': -3.0, '0': 0.0}[c] for c in row] for row in table])
    mask = scaled_mask(grid, width, height)
    counts = runs_of(mask)
    encoded = coco_mask.encode(np.asfortranarray(mask))
    rebuilt = coco_mask.frPyObjects({'size': [height, width], 'counts': counts}, height, width)
    if rebuilt['counts'] != encoded['counts']:
        msg = f'{name}: pycocotools writes other runs for this mask'
        raise ValueError(msg)
    x, y, w, h = (int(v) for v in coco_mask.toBbox(encoded))
    return {
        'name': name,
        'grid_width': grid.shape[1],
        'grid_height': grid.shape[0],
        'values': [float(v) for v in grid.flatten()],
        'width': width,
        'height': height,
        'counts': counts,
        'bounds': [x, y, x + w, y + h] if mask.any() else None,
    }


def cases() -> list[dict[str, Any]]:
    middle = ['......', '..##..', '..##..', '......']
    hole = ['#####', '#...#', '#.#.#', '#...#', '#####']
    return [
        _case('empty', ['....', '....', '....'], 17, 11),
        _case('full', ['####', '####', '####'], 17, 11),
        _case('middle_larger', middle, 50, 31),
        _case('middle_smaller', middle, 4, 3),
        _case('left_edge', ['#...', '#...', '....'], 23, 19),
        _case('right_edge', ['....', '...#', '...#'], 23, 19),
        _case('top_edge', ['.##.', '....', '....'], 23, 19),
        _case('bottom_edge', ['....', '....', '.##.'], 23, 19),
        _case('first_pixel_only', ['#.', '..'], 8, 8),
        _case('last_pixel_only', ['..', '.#'], 8, 8),
        _case('hole', hole, 40, 33),
        _case('zero_values_are_outside', ['.0#', '0#0', '#0.'], 9, 9),
        _case('one_column_wide', middle, 1, 29),
        _case('one_row_high', middle, 29, 1),
        _case('one_cell', ['#'], 6, 5),
    ]


def render() -> str:
    text: str = render_json({'generated_by': SCRIPT, 'cases': cases()})
    return text


def main(argv: list[str] | None = None) -> int:
    code: int = run(argv, doc=__doc__, script=Path(__file__), out=OUT, render=render, sandbox=False)
    return code


if __name__ == '__main__':
    sys.exit(main())
