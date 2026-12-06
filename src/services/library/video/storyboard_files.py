"""The storyboard of a video: the WebVTT track that places each scrubbing tile on its sheet, and the sheets.

A storyboard is one JPEG sheet per 100 tiles (10 by 10) of a video's frames, one tile every
``interval_s`` seconds, and a WebVTT metadata track whose cue ``n`` covers the seconds of tile ``n`` and
names the tile's rectangle with a media fragment, ``<sheet url>#xywh=x,y,w,h`` (Video.js 10, "Show timeline
thumbnail previews": the track's cue text is the thumbnail's URL; Media Fragments URI 1.0, section 4.2.1:
``xywh``; W3C WebVTT: cue timings ``HH:MM:SS.mmm``). The sheet URL in a cue is relative to the track's own
URL (``storyboard.vtt`` answers beside ``storyboard/<n>.jpg``), so the track needs no knowledge of the host.

The tile grid of a video is :func:`layout`, a pure function of its duration and display size; the row
``library_videos.storyboard`` records it with the sheet keys the job wrote, so the track a client reads is
built from what is on disk, never from what the job meant to write.
"""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, Final

from src.db.repos import library_video_reads as reads
from src.db.session import project_tx
from src.domain.video_analysis import (
    STORYBOARD_EVERY_S,
    STORYBOARD_MAX_TILES,
    STORYBOARD_SHEET_COLUMNS,
    STORYBOARD_SHEET_ROWS,
    STORYBOARD_SHEET_TILES,
    STORYBOARD_TILE_WIDTH_PX,
    STORYBOARD_VERSION,
)
from src.domain.video_codec import VideoFacts, display_size
from src.services.library.video.prepared_files import file_answer


if TYPE_CHECKING:
    import uuid
    from collections.abc import Sequence

    from sqlalchemy.ext.asyncio import AsyncSession, async_sessionmaker

    from src.services.library.video.prepared_files import PreparedFile

#: A sheet is addressed by its number in the URL: ``storyboard/<n>.jpg``.
SHEET_NAME: Final = re.compile(r'(?P<n>[0-9]{1,3})\.jpg')
SHEET_MIME: Final = 'image/jpeg'
VTT_MIME: Final = 'text/vtt; charset=utf-8'


@dataclass(frozen=True)
class Layout:
    """The tile grid of one video: ``tiles`` tiles of ``tile_w`` by ``tile_h`` pixels, one every
    ``interval_s`` seconds, ``sheets`` sheets of ``STORYBOARD_SHEET_COLUMNS`` columns."""

    interval_s: float
    tile_w: int
    tile_h: int
    tiles: int

    @property
    def sheets(self) -> int:
        return math.ceil(self.tiles / STORYBOARD_SHEET_TILES)


def layout(facts: VideoFacts) -> Layout | None:
    """The grid of ``facts``' video, or ``None`` when its duration or size is unknown.

    One tile every :data:`STORYBOARD_EVERY_S` seconds; a video that would need more than
    :data:`STORYBOARD_MAX_TILES` tiles widens the interval so it needs exactly that many.
    """
    size = display_size(facts)
    if size is None or not facts.duration_s or facts.duration_s <= 0:
        return None
    interval = max(STORYBOARD_EVERY_S, facts.duration_s / STORYBOARD_MAX_TILES)
    tiles = math.ceil(facts.duration_s / interval)
    height = max(2, 2 * round(STORYBOARD_TILE_WIDTH_PX * size[1] / size[0] / 2))
    return Layout(interval, STORYBOARD_TILE_WIDTH_PX, height, tiles)


def _stamp(seconds: float) -> str:
    whole = round(seconds * 1000)
    hours, rest = divmod(whole, 3_600_000)
    minutes, rest = divmod(rest, 60_000)
    return f'{hours:02d}:{minutes:02d}:{rest // 1000:02d}.{rest % 1000:03d}'


def _slot(grid: Layout, n: int) -> tuple[int, tuple[int, int, int, int]]:
    """The sheet of tile ``n`` and its rectangle ``(left, top, right, bottom)`` on it."""
    sheet, slot = divmod(n, STORYBOARD_SHEET_TILES)
    row, column = divmod(slot, STORYBOARD_SHEET_COLUMNS)
    x, y = column * grid.tile_w, row * grid.tile_h
    return sheet, (x, y, x + grid.tile_w, y + grid.tile_h)


def tile_at(grid: Layout, t_s: float) -> tuple[int, tuple[int, int, int, int]]:
    """The sheet and rectangle of the tile that covers second ``t_s`` (the last tile for a second past the end)."""
    return _slot(grid, min(max(int(t_s // grid.interval_s), 0), grid.tiles - 1))


def cues(grid: Layout, duration_s: float) -> str:
    """The WebVTT text of ``grid``: cue ``n`` covers ``[n * interval, (n + 1) * interval)`` (the last one
    ends at ``duration_s``), so the cues cover the duration with no gap and no overlap, and its payload
    is the relative URL of the sheet with the tile's ``#xywh=``."""
    lines = ['WEBVTT', '']
    for n in range(grid.tiles):
        start = n * grid.interval_s
        end = duration_s if n == grid.tiles - 1 else (n + 1) * grid.interval_s
        sheet, (x, y, _right, _bottom) = _slot(grid, n)
        lines += [
            f'{_stamp(start)} --> {_stamp(end)}',
            f'storyboard/{sheet}.jpg#xywh={x},{y},{grid.tile_w},{grid.tile_h}',
            '',
        ]
    return '\n'.join(lines)


def recorded(stored: Any) -> tuple[Layout, list[str]] | None:
    """The grid and the sheet keys a ``library_videos.storyboard`` value holds, or ``None`` when it holds
    none or is not in the form the job writes (a track is never built from a half-written value)."""
    if not isinstance(stored, dict):
        return None
    try:
        grid = Layout(
            float(stored['interval_s']),
            int(stored['tile_w']),
            int(stored['tile_h']),
            int(stored['tiles']),
        )
        keys = [str(k) for k in stored['sheets']]
    except (KeyError, TypeError, ValueError):
        return None
    return (grid, keys) if len(keys) == grid.sheets and grid.tiles > 0 else None


def is_current(stored: Any) -> bool:
    """Whether a ``library_videos.storyboard`` value was made under the current :data:`STORYBOARD_VERSION`
    (the SQL twin is ``video_prepare_reads.NO_STORYBOARD_SQL``)."""
    return isinstance(stored, dict) and stored.get('version') == STORYBOARD_VERSION


def sheet_key(keys: Sequence[str], name: str) -> str | None:
    """The store key of the sheet ``name`` (``<n>.jpg``) names, or ``None`` for a name that is not one
    of this storyboard's sheets."""
    match = SHEET_NAME.fullmatch(name)
    if match is None:
        return None
    n = int(match['n'])
    return keys[n] if n < len(keys) else None


@dataclass(frozen=True)
class Storyboard:
    """What a request reads of one video: its duration and, when the job wrote one, the recorded storyboard."""

    duration_s: float
    grid: Layout | None = None
    keys: tuple[str, ...] = ()


async def read(
    session_factory: async_sessionmaker[AsyncSession], project: uuid.UUID, image_id: uuid.UUID
) -> Storyboard | None:
    """The storyboard of a video, or ``None`` for a video this library does not hold (a locked or trashed
    one is not held: the one resolver ``video_by_image_id`` refuses it). A video with no storyboard yet
    answers a :class:`Storyboard` with no grid."""
    async with session_factory() as session, project_tx(session, project):
        video = await reads.video_by_image_id(session, project, image_id)
    if video is None:
        return None
    found = recorded(video['storyboard'])
    duration = float(video['duration_s'] or 0.0)
    return (
        Storyboard(duration) if found is None else Storyboard(duration, found[0], tuple(found[1]))
    )


def track(found: Storyboard) -> str | None:
    """The WebVTT text of a storyboard, or ``None`` when none was made."""
    return None if found.grid is None else cues(found.grid, found.duration_s)


async def sheet(found: Storyboard, name: str) -> PreparedFile | None:
    """Where sheet ``name`` is, or ``None`` when this storyboard has no such sheet."""
    key = None if found.grid is None else sheet_key(found.keys, name)
    return None if key is None else await file_answer(key)


@dataclass(frozen=True)
class Tile:
    """Where the still of one second is: its sheet's number, its rectangle on the sheet and the sheet's
    size (the job packs ``STORYBOARD_SHEET_COLUMNS`` by ``STORYBOARD_SHEET_ROWS`` tiles, padded when the last
    sheet holds fewer), so a client shows the still by placing the sheet behind a window the size of a tile."""

    sheet: int
    x: int
    y: int
    w: int
    h: int
    sheet_w: int
    sheet_h: int


def tile_of(grid: Layout, t_s: float) -> Tile:
    """The :class:`Tile` that covers second ``t_s``."""
    number, (left, top, right, bottom) = tile_at(grid, t_s)
    return Tile(
        number,
        left,
        top,
        right - left,
        bottom - top,
        STORYBOARD_SHEET_COLUMNS * grid.tile_w,
        STORYBOARD_SHEET_ROWS * grid.tile_h,
    )
