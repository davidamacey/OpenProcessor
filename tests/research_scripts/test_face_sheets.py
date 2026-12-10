"""Contact-sheet helpers (scripts/research/video/face_sheets.py)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest

from scripts.research.video import face_sheets as fs


if TYPE_CHECKING:
    from pathlib import Path

W, H = 1000, 500
TRUTH = (0.20, 0.20, 0.30, 0.40)


def test_sample_is_deterministic_bounded_and_spread_over_clips() -> None:
    items = [fs.Tile(clip=f'c{i % 10}', t_s=float(i), box=TRUTH, caption=['x']) for i in range(500)]
    first = fs.sample_tiles(items, 48, seed=14)
    assert first == fs.sample_tiles(items, 48, seed=14)
    assert len(first) == 48
    assert len({t.clip for t in first}) == 10
    assert fs.sample_tiles(items[:5], 48, seed=14) == items[:5]


def test_a_sheet_is_a_png_of_at_most_forty_eight_tiles(tmp_path: Path) -> None:
    from PIL import Image

    frame = tmp_path / 'f.jpg'
    Image.new('RGB', (W, H), (90, 90, 90)).save(frame)
    tiles = [
        fs.Tile(clip='c', t_s=float(i), box=TRUTH, caption=['c 1.0 s', '100 px'], frame=frame)
        for i in range(5)
    ]
    out = tmp_path / 'sheet.png'
    fs.write_sheet(tiles, out, columns=3)
    with Image.open(out) as img:
        assert img.width == 3 * fs.TILE_W
        assert img.height == 2 * (fs.TILE_H + fs.CAPTION_H)
    with pytest.raises(ValueError, match='48'):
        fs.write_sheet(tiles * 10, out, columns=8)
