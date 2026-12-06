"""The storyboard (``services/library/video/storyboard_files.py``): the tile grid, the WebVTT track with its
``#xywh=`` cues, the ffmpeg argv of the sheets, and the recorded value a track is built from."""

from __future__ import annotations

import re
import uuid
from contextlib import asynccontextmanager
from dataclasses import replace
from itertools import pairwise
from typing import TYPE_CHECKING, Any, cast

import pytest
from _video_fakes import video_row

from src.domain.video_analysis import STORYBOARD_MAX_TILES
from src.domain.video_codec import VideoFacts
from src.services.library.video import storyboard_files as sb
from src.services.library.video.prepared_files import PreparedFile


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

FACTS = VideoFacts(
    container='mp4', codec='avc1', codec_string='avc1.640028', audio_codec='mp4a.40.2',
    bit_depth=8, transfer='sdr', width=1920, height=1080, rotation_deg=0, frame_rate=30.0,
    size_bytes=10**8, duration_s=245.0,
)  # fmt: skip
_CUE = re.compile(
    r'(\d\d):(\d\d):(\d\d)\.(\d\d\d) --> (\d\d):(\d\d):(\d\d)\.(\d\d\d)\n'
    r'storyboard/(\d+)\.jpg#xywh=(\d+),(\d+),(\d+),(\d+)\n'
)


def _spans(text: str) -> list[tuple[float, ...]]:
    out = []
    for m in _CUE.finditer(text):
        g = [int(x) for x in m.groups()]
        out.append((
            g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000,
            g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000,
            *g[8:],
        ))  # fmt: skip
    return out


def test_a_short_video_gets_a_tile_every_two_seconds() -> None:
    grid = sb.layout(FACTS)
    assert grid == sb.Layout(2.0, 160, 90, 123)
    assert grid.sheets == 2


def test_a_long_video_widens_the_interval_to_the_tile_bound() -> None:
    grid = sb.layout(replace(FACTS, duration_s=3 * 3600.0))
    assert grid is not None
    assert grid.tiles == STORYBOARD_MAX_TILES
    assert grid.interval_s == 3 * 3600.0 / STORYBOARD_MAX_TILES


def test_a_portrait_clip_has_a_tall_tile_and_an_unknown_size_has_no_grid() -> None:
    portrait = sb.layout(replace(FACTS, rotation_deg=90))
    assert portrait is not None
    assert (portrait.tile_w, portrait.tile_h) == (160, 284)
    assert sb.layout(replace(FACTS, width=None)) is None
    assert sb.layout(replace(FACTS, duration_s=None)) is None


@pytest.mark.parametrize('duration', [0.4, 2.0, 7.3, 245.0, 399.9, 400.0, 3 * 3600.0])
def test_the_cues_cover_the_duration_with_no_gap_and_no_overlap(duration: float) -> None:
    grid = sb.layout(replace(FACTS, duration_s=duration))
    assert grid is not None
    spans = _spans(sb.cues(grid, duration))
    assert len(spans) == grid.tiles
    assert spans[0][0] == 0.0
    assert spans[-1][1] == pytest.approx(duration, abs=0.001)
    for before, after in pairwise(spans):
        assert after[0] == pytest.approx(before[1], abs=0.001)


def test_each_cue_names_its_tile_on_its_sheet() -> None:
    grid = sb.layout(FACTS)
    assert grid is not None
    spans = _spans(sb.cues(grid, 245.0))
    assert spans[0][2:] == (0, 0, 0, 160, 90)
    assert spans[11][2:] == (0, 160, 90, 160, 90)  # tile 11: row 1, column 1 of sheet 0
    assert spans[99][2:] == (0, 1440, 810, 160, 90)  # the last tile of sheet 0
    assert spans[100][2:] == (1, 0, 0, 160, 90)  # the first of sheet 1
    assert sb.cues(grid, 245.0).startswith('WEBVTT\n\n00:00:00.000 --> 00:00:02.000\n')


def test_a_recorded_value_is_read_only_when_whole() -> None:
    whole = {'interval_s': 2.0, 'tile_w': 160, 'tile_h': 90, 'tiles': 123, 'sheets': ['k0', 'k1']}
    found = sb.recorded(whole)
    assert found == (sb.Layout(2.0, 160, 90, 123), ['k0', 'k1'])
    assert sb.recorded(None) is None
    assert sb.recorded({**whole, 'sheets': ['k0']}) is None  # a sheet is missing
    assert sb.recorded({**whole, 'tiles': 0, 'sheets': []}) is None
    assert sb.recorded({k: v for k, v in whole.items() if k != 'tile_h'}) is None
    assert sb.recorded({**whole, 'tiles': 'many'}) is None


def test_only_this_storyboard_s_sheets_have_a_key() -> None:
    keys = ['k0', 'k1']
    assert sb.sheet_key(keys, '1.jpg') == 'k1'
    assert sb.sheet_key(keys, '2.jpg') is None
    for bad in ('../1.jpg', '1.png', '-1.jpg', '1', '', '0001.jpg', 'a.jpg'):
        assert sb.sheet_key(keys, bad) is None


# --- the read behind the two routes ------------------------------------------------------------------------


class _Factory:
    def __call__(self) -> _Factory:
        return self

    async def __aenter__(self) -> None:
        return None

    async def __aexit__(self, *_exc: object) -> None:
        return None


@pytest.fixture
def held(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """The resolver answers ``world['video']`` (``None`` is a video this library does not hold)."""
    world: dict[str, Any] = {'video': video_row(storyboard=None)}

    @asynccontextmanager
    async def tx(*_a: object) -> AsyncIterator[None]:
        yield

    async def by_image_id(*_a: object) -> dict[str, Any] | None:
        return world['video']

    monkeypatch.setattr(sb, 'project_tx', tx)
    monkeypatch.setattr(sb.reads, 'video_by_image_id', by_image_id)
    return world


async def _read() -> sb.Storyboard | None:
    return await sb.read(_Factory(), uuid.uuid4(), uuid.uuid4())  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_a_video_the_resolver_refuses_has_no_storyboard_to_read(held: dict[str, Any]) -> None:
    held['video'] = None  # not in this library, trashed or in the locked folder
    assert await _read() is None


@pytest.mark.asyncio
async def test_a_video_without_a_storyboard_has_no_track_and_no_sheet(held: dict[str, Any]) -> None:
    found = await _read()
    assert found is not None
    assert sb.track(found) is None
    assert await sb.sheet(found, '0.jpg') is None


@pytest.mark.asyncio
async def test_the_track_is_built_from_what_was_recorded_and_its_sheets_resolve(
    held: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    held['video'] = video_row(
        duration_s=7.0,
        storyboard={
            'interval_s': 2.0,
            'tile_w': 160,
            'tile_h': 90,
            'tiles': 4,
            'sheets': ['store/s0'],
        },
    )
    asked: list[str] = []

    where = PreparedFile(None, 'store/s0')

    async def file_answer(key: str) -> PreparedFile:
        asked.append(key)
        return where

    monkeypatch.setattr(sb, 'file_answer', file_answer)
    found = await _read()
    assert found is not None
    text = sb.track(found)
    assert text is not None
    assert [(s[0], s[1]) for s in _spans(text)] == [(0, 2), (2, 4), (4, 6), (6, 7)]
    assert await sb.sheet(found, '0.jpg') is where
    assert asked == ['store/s0']
    assert await sb.sheet(found, '1.jpg') is None
    assert await sb.sheet(found, '../0.jpg') is None


# --- the frame of a moment: the tile that covers a second, cut from its sheet ----------------------------


def test_a_second_names_the_tile_that_covers_it() -> None:
    grid = sb.layout(FACTS)
    assert grid is not None
    assert sb.tile_at(grid, 0.0) == (0, (0, 0, 160, 90))
    assert sb.tile_at(grid, 3.9) == (0, (160, 0, 320, 90))  # tile 1 covers [2, 4)
    assert sb.tile_at(grid, 22.0) == (0, (160, 90, 320, 180))  # tile 11: row 1, column 1
    assert sb.tile_at(grid, 200.0) == (1, (0, 0, 160, 90))  # tile 100 is the first of sheet 1


def test_a_second_past_the_end_names_the_last_tile() -> None:
    grid = sb.layout(FACTS)
    assert grid is not None
    last = sb.tile_at(grid, 10_000.0)
    assert last == sb.tile_at(grid, 244.9)
    assert last[0] == 1


def test_the_cut_is_a_jpeg_of_the_tile_only() -> None:
    from io import BytesIO

    from PIL import Image

    sheet = Image.new('RGB', (320, 180), 'black')
    sheet.paste((250, 10, 10), (160, 0, 320, 90))
    raw = BytesIO()
    sheet.save(raw, 'JPEG')
    cut = sb.cut_tile(BytesIO(raw.getvalue()), (160, 0, 320, 90))
    out = Image.open(BytesIO(cut))
    assert out.format == 'JPEG'
    assert out.size == (160, 90)
    red, green, _blue = cast('tuple[int, int, int]', out.convert('RGB').getpixel((80, 45)))
    assert red > 200
    assert green < 60


@pytest.mark.asyncio
async def test_the_frame_of_a_second_is_cut_from_its_sheet(monkeypatch: pytest.MonkeyPatch) -> None:
    found = sb.Storyboard(245.0, sb.Layout(2.0, 160, 90, 123), ('store/s0', 'store/s1'))
    seen: list[tuple[str, tuple[int, int, int, int]]] = []

    async def file_answer(key: str) -> PreparedFile:
        return PreparedFile(None, key)

    async def cut_from_store(key: str, box: tuple[int, int, int, int]) -> bytes:
        seen.append((key, box))
        return b'jpeg'

    monkeypatch.setattr(sb, 'file_answer', file_answer)
    monkeypatch.setattr(sb, 'cut_from_store', cut_from_store)
    assert await sb.frame(found, 200.5) == b'jpeg'
    assert seen == [('store/s1', (0, 0, 160, 90))]


@pytest.mark.asyncio
async def test_no_frame_without_a_storyboard_or_a_sheet(monkeypatch: pytest.MonkeyPatch) -> None:
    assert await sb.frame(sb.Storyboard(245.0), 10.0) is None

    async def file_answer(key: str) -> PreparedFile:
        return PreparedFile(None, None)  # the sheet is no longer in the store

    monkeypatch.setattr(sb, 'file_answer', file_answer)
    found = sb.Storyboard(7.0, sb.Layout(2.0, 160, 90, 4), ('store/s0',))
    assert await sb.frame(found, 1.0) is None
