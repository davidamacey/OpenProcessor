"""Contact sheets of face crops for the plan 05 F0 review (Pillow only; the frames are read from files given).

A tile is a square crop around a face box with a margin, the box drawn on it, and a caption below. A sheet is a PNG
grid of at most ``MAX_TILES`` tiles. The output holds private clips, so it belongs under ``artifacts_local`` only.
"""

from __future__ import annotations

import random
from collections import defaultdict
from dataclasses import dataclass
from typing import TYPE_CHECKING, Final

from PIL import Image, ImageDraw, ImageFont


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

Box = tuple[float, float, float, float]

TILE_W: Final = 200
TILE_H: Final = 200
CAPTION_H: Final = 48
MAX_TILES: Final = 48
MARGIN: Final = 1.0  # the crop side is the longer box side times (1 + MARGIN)
MIN_CROP_PX: Final = 96
SUBJECT: Final = (255, 220, 0)
BACKGROUND: Final = (24, 24, 24)
TEXT: Final = (230, 230, 230)


@dataclass(frozen=True)
class Mark:
    """A box drawn on a tile besides the subject (another arm's box, the judged box)."""

    box: Box
    colour: tuple[int, int, int]


@dataclass(frozen=True)
class Tile:
    """One face: where it is, its caption lines, the frame file and the other boxes to draw."""

    clip: str
    t_s: float
    box: Box
    caption: list[str]
    frame: Path | None = None
    marks: tuple[Mark, ...] = ()


def sample_tiles(items: Sequence[Tile], limit: int, *, seed: int) -> list[Tile]:
    """At most ``limit`` tiles, spread over the clips (round robin over a seeded shuffle), in clip and time order."""
    if len(items) <= limit:
        return list(items)
    rng = random.Random(seed)
    by_clip: dict[str, list[Tile]] = defaultdict(list)
    for item in items:
        by_clip[item.clip].append(item)
    for group in by_clip.values():
        group.sort(key=lambda t: (t.t_s, t.box))
        rng.shuffle(group)
    picked: list[Tile] = []
    clips = sorted(by_clip)
    while len(picked) < limit:
        for clip in clips:
            if by_clip[clip] and len(picked) < limit:
                picked.append(by_clip[clip].pop())
    return sorted(picked, key=lambda t: (t.clip, t.t_s, t.box))


def crop_square(frame: Image.Image, box: Box, margin: float = MARGIN) -> tuple[Image.Image, Box]:
    """A square crop around the normalised ``box`` and the crop's own rectangle in frame pixels.

    The crop side is the longer box side times ``1 + margin`` (at least ``MIN_CROP_PX``), moved to stay inside the
    frame; a frame smaller than the side is padded with the background colour.
    """
    w, h = frame.size
    x1, y1, x2, y2 = box[0] * w, box[1] * h, box[2] * w, box[3] * h
    side = max(max(x2 - x1, y2 - y1) * (1 + margin), float(MIN_CROP_PX))
    left = min(max((x1 + x2) / 2 - side / 2, 0.0), max(w - side, 0.0))
    top = min(max((y1 + y2) / 2 - side / 2, 0.0), max(h - side, 0.0))
    rect = (left, top, left + side, top + side)
    box_px = (round(rect[0]), round(rect[1]), round(rect[2]), round(rect[3]))
    return frame.crop(box_px), rect


def _draw_box(
    draw: ImageDraw.ImageDraw, box: Box, frame_size: tuple[int, int], rect: Box, scale: float,
    colour: tuple[int, int, int],
) -> None:  # fmt: skip
    w, h = frame_size
    pts = [
        (box[0] * w - rect[0]) * scale, (box[1] * h - rect[1]) * scale,
        (box[2] * w - rect[0]) * scale, (box[3] * h - rect[1]) * scale,
    ]  # fmt: skip
    draw.rectangle(pts, outline=colour, width=2)


def render_tile(tile: Tile, font: ImageFont.ImageFont | ImageFont.FreeTypeFont) -> Image.Image:
    """The tile image: crop with boxes on top, caption lines below."""
    out = Image.new('RGB', (TILE_W, TILE_H + CAPTION_H), BACKGROUND)
    draw = ImageDraw.Draw(out)
    if tile.frame is None:
        draw.text((8, TILE_H // 2), 'no frame', fill=TEXT, font=font)
    else:
        with Image.open(tile.frame) as src:
            frame = src.convert('RGB')
        crop, rect = crop_square(frame, tile.box)
        side = rect[2] - rect[0]
        scale = TILE_W / side
        out.paste(crop.resize((TILE_W, TILE_H), Image.Resampling.BICUBIC), (0, 0))
        for mark in tile.marks:
            _draw_box(draw, mark.box, frame.size, rect, scale, mark.colour)
        _draw_box(draw, tile.box, frame.size, rect, scale, SUBJECT)
    for i, line in enumerate(tile.caption[:4]):
        draw.text((4, TILE_H + 2 + i * 11), line, fill=TEXT, font=font)
    return out


def write_sheet(tiles: Sequence[Tile], out: Path, *, columns: int = 8) -> None:
    """A PNG grid of ``tiles`` (at most ``MAX_TILES``), ``columns`` wide."""
    if len(tiles) > MAX_TILES:
        raise ValueError(f'{len(tiles)} tiles for one sheet; the limit is {MAX_TILES}')
    rows = max(1, -(-len(tiles) // columns))
    row_h = TILE_H + CAPTION_H
    sheet = Image.new('RGB', (columns * TILE_W, rows * row_h), BACKGROUND)
    font = ImageFont.load_default(size=10)
    for i, tile in enumerate(tiles):
        sheet.paste(render_tile(tile, font), ((i % columns) * TILE_W, (i // columns) * row_h))
    out.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out)


def write_crop(frame_file: Path, box: Box, out: Path, *, margin: float = MARGIN) -> None:
    """The crop alone (no boxes, no caption) as a JPEG, for a judge to read."""
    with Image.open(frame_file) as src:
        crop, _ = crop_square(src.convert('RGB'), box, margin)
    out.parent.mkdir(parents=True, exist_ok=True)
    crop.resize((TILE_W * 2, TILE_H * 2), Image.Resampling.BICUBIC).save(out, quality=92)
