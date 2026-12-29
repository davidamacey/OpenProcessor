"""Cut a large page into full-width strips before ``Text``, and join the strips' lines (extra
``pages``). The engine shrinks a picture to 1920 pixels on its long side and does not tile."""

from __future__ import annotations

import io
from dataclasses import dataclass
from typing import TYPE_CHECKING

from PIL import Image, ImageOps

from openprocessor_vision._pb import vision_pb2 as pb


if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass(frozen=True)
class Strip:
    content: bytes
    top: int
    height: int
    page_height: int


def cut(image: Image.Image) -> list[Strip]:
    """The strips to send, top to bottom, as JPEG: the whole page when its long side is at most 1920,
    else strips as high as the page is wide (at least 640) that overlap by 192. The orientation tag is
    applied first, as the engine applies it."""
    page = ImageOps.exif_transpose(image)
    if page.has_transparency_data:
        white = Image.new('RGBA', page.size, 'white')
        page = Image.alpha_composite(white, page.convert('RGBA'))
    page = page.convert('RGB')
    width, height = page.size
    size = height if max(width, height) <= 1920 else max(width, 640)
    strips: list[Strip] = []
    bottom = 0
    while bottom < height:
        top = max(bottom - 192, 0)
        bottom = min(top + size, height)
        buffer = io.BytesIO()
        page.crop((0, top, width, bottom)).save(buffer, 'JPEG', quality=95, subsampling=0)
        strips.append(Strip(buffer.getvalue(), top, bottom - top, height))
    return strips


def _corners(line: pb.TextLine) -> tuple[pb.Point, ...]:
    q = line.quad
    return (q.top_left, q.top_right, q.bottom_right, q.bottom_left)


def _box(line: pb.TextLine) -> tuple[float, float, float, float]:
    xs, ys = [c.x for c in _corners(line)], [c.y for c in _corners(line)]
    return min(xs), min(ys), max(xs), max(ys)


def _iou(a: pb.TextLine, b: pb.TextLine) -> float:
    (ax1, ay1, ax2, ay2), (bx1, by1, bx2, by2) = _box(a), _box(b)
    inter = max(0.0, min(ax2, bx2) - max(ax1, bx1)) * max(0.0, min(ay2, by2) - max(ay1, by1))
    union = (ax2 - ax1) * (ay2 - ay1) + (bx2 - bx1) * (by2 - by1) - inter
    return inter / union if union > 0 else 0.0


def _whole_lines(strip: Strip, result: pb.TextResult) -> list[pb.TextLine]:
    """The strip's lines that touch no cut edge (within 3 pixels), in page coordinates."""
    lines = []
    for read in result.lines:
        _, y1, _, y2 = _box(read)
        cut_above = strip.top > 0 and y1 * strip.height <= 3
        cut_below = strip.top + strip.height < strip.page_height and (1 - y2) * strip.height <= 3
        if cut_above or cut_below:
            continue
        line = pb.TextLine()
        line.CopyFrom(read)
        for c in _corners(line):
            c.y = (strip.top + c.y * strip.height) / strip.page_height
        lines.append(line)
    return lines


def join(strips: Sequence[Strip], results: Sequence[pb.TextPage]) -> list[pb.TextLine]:
    """The lines in page coordinates from ``TextResponse.pages`` of the strips, in order. A line read in
    two strips comes once, with the higher score. ``ValueError`` when a strip was not read."""
    joined: list[list[pb.TextLine]] = [[]]
    for strip, page in zip(strips, results, strict=True):
        if page.status.state != pb.ITEM_STATE_OK:
            raise ValueError(f'the strip at {strip.top} was not read: {page.status.reason}')
        above, kept = joined[-1], []
        for line in _whole_lines(strip, page.result):
            twin = max(above, key=lambda other: _iou(line, other), default=None)
            if twin is None or _iou(line, twin) < 0.5:
                kept.append(line)
            elif line.score > twin.score:
                above.remove(twin)
                kept.append(line)
        joined.append(kept)
    return [line for lines in joined for line in lines]
