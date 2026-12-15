"""``read_video_redaction``: the spans a player draws, paged by ``from_s``, pending until the boxes are all there."""

from __future__ import annotations

import uuid
from typing import Any

import pytest

from src.db.repos.redact_box_reads import TrackRow, VideoRow
from src.domain.redaction_track import BestStill, FaceBox
from src.services.privacy import video_redaction as service
from tests._fake_args import fake_session


PROJECT = uuid.uuid4()
KEY = 9
STYLES = {'face': 'blur', 'plate': 'cover'}
SETTLED = {'face_detector': 'done', 'video_object_reads': 'done'}


class World:
    def __init__(self, monkeypatch: pytest.MonkeyPatch) -> None:
        self.video: VideoRow | None = VideoRow(None, 2.0, (1920, 1080))
        self.states: dict[str, str] = dict(SETTLED)
        self.times: list[float] = []
        self.faces: list[FaceBox] = []
        self.tracks: list[TrackRow] = []
        self.stills: dict[int, BestStill] = {}
        self.calls: list[str] = []
        reads = service.reads
        monkeypatch.setattr(reads, 'video_rows', self._rows)
        monkeypatch.setattr(reads, 'ledger_states', self._states)
        monkeypatch.setattr(reads, 'frame_times', self._times)
        monkeypatch.setattr(reads, 'frame_faces', self._faces)
        monkeypatch.setattr(reads, 'video_tracks', self._tracks)
        monkeypatch.setattr(reads, 'best_stills', self._stills)

    async def _rows(self, *_a: Any) -> dict[int, VideoRow]:
        return {} if self.video is None else {KEY: self.video}

    async def _states(self, *_a: Any) -> dict[int, dict[str, str]]:
        return {KEY: self.states}

    async def _times(self, _s: Any, _p: Any, _k: int, *, from_s: float, cap: int) -> list[float]:
        self.calls.append(f'frames cap={cap}')
        return [t for t in self.times if t >= from_s][:cap]

    async def _faces(
        self, _s: Any, _p: Any, _k: int, *, from_s: float, to_s: float, cap: int
    ) -> list[FaceBox]:
        return [f for f in self.faces if from_s <= f.t_s <= to_s][:cap]

    async def _tracks(
        self, _s: Any, _p: Any, _k: int, _c: Any, *, from_s: float, to_s: float
    ) -> list[TrackRow]:
        return self.tracks

    async def _stills(self, *_a: Any) -> dict[int, BestStill]:
        return self.stills


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    return World(monkeypatch)


async def _read(world: World, styles: Any = STYLES, **kw: Any) -> Any:
    return await service.read_video_redaction(fake_session(), PROJECT, KEY, styles, **kw)


@pytest.mark.asyncio
async def test_a_key_that_is_no_video_is_none(world: World) -> None:
    world.video = None
    assert await _read(world) is None


@pytest.mark.asyncio
async def test_show_serves_no_span_and_is_not_pending(world: World) -> None:
    got = await _read(world, {})
    assert (got.spans, got.pending, got.next_from_s, got.interval_s) == ([], False, None, 2.0)
    assert world.calls == []


@pytest.mark.asyncio
async def test_pending_serves_no_span_and_stops_playback(world: World) -> None:
    world.states = {'face_detector': 'done'}
    world.times = [0.0, 2.0]
    world.faces = [FaceBox(0.0, (0.4, 0.4, 0.6, 0.6), 1, 1)]
    got = await _read(world)
    assert (got.spans, got.pending) == ([], True)
    assert world.calls == []


@pytest.mark.asyncio
async def test_face_spans_cover_a_linear_move_between_two_samples(world: World) -> None:
    world.times = [0.0, 2.0, 4.0]
    world.faces = [
        FaceBox(0.0, (0.10, 0.40, 0.20, 0.50), 1, 5),
        FaceBox(2.0, (0.50, 0.40, 0.60, 0.50), 2, 5),
    ]
    got = await _read(world, {'face': 'blur'})
    first = got.spans[0]
    assert (first.kind, first.style, first.t0_s, first.t1_s) == ('face', 'blur', 0.0, 2.0)
    for t in (0.0, 1.0, 2.0):
        x = 0.10 + 0.40 * t / 2.0
        assert first.box[0] <= x
        assert first.box[2] >= x + 0.10
    assert [s.t0_s for s in got.spans] == [0.0, 2.0]


@pytest.mark.asyncio
async def test_a_small_vehicle_is_covered_whole_and_a_searched_one_with_no_plate_is_not(
    world: World,
) -> None:
    world.times = [0.0, 2.0]
    world.tracks = [
        TrackRow(KEY, 1, (0.0, 0.2, 0.2, 0.25, 0.25), 11),
        TrackRow(KEY, 2, (0.0, 0.1, 0.1, 0.9, 0.9), 12),
    ]
    world.stills = {
        11: BestStill((0.2, 0.2, 0.25, 0.25), ()),
        12: BestStill((0.1, 0.1, 0.9, 0.9), ()),
    }
    got = await _read(world, {'plate': 'cover'})
    assert len(got.spans) == 1
    x1, _y1, x2, _y2 = got.spans[0].box
    assert x1 < 0.2
    assert 0.25 < x2 < 0.3


@pytest.mark.asyncio
async def test_a_plate_found_on_the_best_still_follows_the_vehicle(world: World) -> None:
    world.times = [0.0, 2.0]
    world.tracks = [TrackRow(KEY, 1, (0.0, 0.2, 0.2, 0.6, 0.6, 2.0, 0.4, 0.2, 0.8, 0.6), 11)]
    world.stills = {11: BestStill((0.2, 0.2, 0.6, 0.6), ((0.3, 0.5, 0.4, 0.55),))}
    got = await _read(world, {'plate': 'blur'})
    first, second = got.spans
    # at 0 s the plate is at x 0.3 to 0.4; at 2 s it has moved 0.2 right: the first span holds both
    assert first.box[0] < 0.3
    assert first.box[2] > 0.6
    assert second.box[0] < 0.5
    assert second.box[2] > 0.6


@pytest.mark.asyncio
async def test_tracks_without_their_sample_boxes_are_pending(world: World) -> None:
    world.times = [0.0]
    world.tracks = [TrackRow(KEY, 1, None, None)]
    got = await _read(world, {'plate': 'blur'})
    assert (got.spans, got.pending) == ([], True)


@pytest.mark.asyncio
async def test_paging_by_from_s_names_the_next_page_and_looks_one_frame_ahead(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(service.reads, 'FRAMES_PER_PAGE', 3)
    world.times = [0.0, 2.0, 4.0, 6.0, 8.0]
    world.faces = [FaceBox(t, (0.4, 0.4, 0.6, 0.6), int(t), 1) for t in world.times]
    first = await _read(world, {'face': 'blur'})
    assert [s.t0_s for s in first.spans] == [0.0, 2.0, 4.0]
    assert first.next_from_s == 6.0
    # the last span of a page reaches the next page's first frame, where the face is matched
    assert first.spans[-1].t1_s == 6.0
    second = await _read(world, {'face': 'blur'}, from_s=first.next_from_s)
    assert [s.t0_s for s in second.spans] == [6.0, 8.0]
    assert second.next_from_s is None


@pytest.mark.asyncio
async def test_a_page_with_more_faces_than_the_cap_is_cut_at_a_whole_frame(
    world: World, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(service.reads, 'FACE_ROWS_CAP', 3)
    world.times = [0.0, 2.0, 4.0]
    world.faces = [
        FaceBox(t, (0.1 * n, 0.4, 0.1 * n + 0.05, 0.5), int(t) * 10 + n, None)
        for t in world.times
        for n in (1, 2)
    ]
    got = await _read(world, {'face': 'blur'})
    assert got.next_from_s == 2.0
    assert [s.t0_s for s in got.spans] == [0.0, 0.0]
