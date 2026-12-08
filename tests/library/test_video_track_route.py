"""``GET {L}/videos/{image_id}/track`` and ``GET {L}/tracks/{track_id}/videos``: which track the map uses, the
state and the served sentence of each way there is none, the shape of what is served, and the videos along
a track. The reads are fakes (``_video_fakes``); the SQL is read by ``tests/db/test_library_video_plans.py``.
"""

from __future__ import annotations

import datetime as dt
import uuid
from contextlib import asynccontextmanager
from typing import TYPE_CHECKING, Any

import pytest
from _video_fakes import IMAGE_ID, START, World, install, point_rows, track_row, video_row
from fastapi import HTTPException

from src.config.project_context import bind_project
from src.db.repos import library_video_reads as reads
from src.domain.wire_ids import to_wire
from src.routers.curation import library_videos
from src.schemas.curation.library_video import TrackVideos, TrackVideosQuery, VideoTrack
from src.services.curation.list_cursor import CursorError
from src.services.library.exclusion_filters import ViewFilter
from src.services.library.scope import require_library
from src.services.library.video import track as service
from src.services.library.video.track import NOTES, read_track_videos, read_video_track


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

PROJECT = uuid.uuid4()
pytestmark = pytest.mark.asyncio


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    return install(monkeypatch, World())


async def _track(world: World) -> VideoTrack:
    found = await read_video_track(None, PROJECT, IMAGE_ID)  # type: ignore[arg-type]
    assert found is not None
    VideoTrack.model_validate(found.model_dump())
    return found


def _own_track(world: World, times: list[float], **row: Any) -> None:
    world.embedded = [track_row(10, n_points=len(times), **row)]
    world.points = point_rows(10, times)


async def test_the_videos_own_track_is_served_on_its_sample_times(world: World) -> None:
    # the start is wrong by an hour: the sample times carry no clock
    world.video = video_row(start_utc=START + dt.timedelta(hours=1))
    _own_track(world, [float(t) for t in range(101)])
    got = await _track(world)
    assert (got.state, got.alignment, got.source_kind, got.note) == (
        'ok',
        'sample_time',
        'video',
        '',
    )
    assert got.track_id == str(uuid.UUID(int=10))
    assert [p.t_s for p in got.segments[0].points][:3] == [0.0, 1.0, 2.0]
    assert (got.covered_from_s, got.covered_to_s) == (0.0, 100.0)
    assert got.interpolate
    assert not got.thinned
    assert got.bbox is not None
    assert got.bbox[0] == got.bbox[2] == -9.1
    assert 'covering' not in world.calls


async def test_the_served_words_of_a_video_track_and_a_gpx_track(world: World) -> None:
    _own_track(world, [0.0, 1.0, 2.0])
    own = await _track(world)
    assert (own.source_label, own.source_caption) == (
        'GPS from the video',
        "From the video's own GPS",
    )
    world.embedded = []
    world.covering = [
        track_row(
            20,
            kind='gpx_file',
            start=START - dt.timedelta(minutes=5),
            seconds=3600,
            file_name='lisbon_walk.gpx',
        )
    ]
    world.points = point_rows(
        20, [300.0 + t for t in range(101)], start=START - dt.timedelta(minutes=5), sample=False
    )
    gpx = await _track(world)
    assert (gpx.state, gpx.alignment, gpx.source_kind) == ('ok', 'utc', 'gpx')
    assert (gpx.source_label, gpx.source_caption) == (
        'GPS from lisbon_walk.gpx',
        'From lisbon_walk.gpx',
    )
    assert gpx.empty_title == ''
    assert gpx.no_map_title == 'No map for this library'
    assert gpx.no_map_note == 'The video still plays.'
    assert [p.t_s for p in gpx.segments[0].points][:2] == [0.0, 1.0]


async def test_a_gpx_track_over_part_of_the_video_serves_that_part(world: World) -> None:
    world.embedded = []
    world.covering = [
        track_row(20, kind='gpx_file', start=START + dt.timedelta(seconds=30), seconds=30)
    ]
    world.points = point_rows(
        20, [float(t) for t in range(31)], start=START + dt.timedelta(seconds=30), sample=False
    )
    got = await _track(world)
    assert got.state == 'ok'
    assert (got.covered_from_s, got.covered_to_s) == (30.0, 60.0)


async def test_the_covering_read_runs_only_without_an_embedded_track(world: World) -> None:
    _own_track(world, [0.0, 1.0])
    await _track(world)
    assert world.calls == ['video', 'scope', 'embedded', 'points']
    world.calls.clear()
    world.embedded = []
    await _track(world)
    assert world.calls[:4] == ['video', 'scope', 'embedded', 'covering']
    assert world.calls.count('embedded') == 1


@pytest.mark.parametrize(
    ('state', 'setup'),
    [
        ('no_track', {}),
        ('not_stored', {'policy': 'drop'}),
        ('no_time', {'video': video_row(start_utc=None, end_utc=None)}),
    ],
)
async def test_each_way_there_is_no_track_has_its_state_and_sentence(
    world: World, state: str, setup: dict[str, Any]
) -> None:
    for name, value in setup.items():
        setattr(world, name, value)
    got = await _track(world)
    assert got.state == state
    assert got.note == NOTES[state]
    assert got.empty_title == 'No route to show'
    assert got.segments == []
    assert (got.source_label, got.source_caption, got.bbox) == (None, None, None)
    assert not got.interpolate
    assert 'points' not in world.calls


async def test_a_drop_policy_reads_no_track_at_all(world: World) -> None:
    world.policy = 'drop'
    await _track(world)
    assert world.calls == ['video', 'scope']


async def test_an_embedded_track_with_no_sample_times_and_no_start_is_no_time(world: World) -> None:
    world.video = video_row(start_utc=None, end_utc=None)
    world.embedded = [track_row(10)]
    world.points = point_rows(10, [0.0, 1.0, 2.0], sample=False)
    got = await _track(world)
    assert (got.state, got.alignment) == ('no_time', 'none')
    assert got.track_id == str(uuid.UUID(int=10))


async def test_an_embedded_track_with_no_sample_times_uses_the_start(world: World) -> None:
    world.embedded = [track_row(10)]
    world.points = point_rows(10, [5.0, 6.0, 7.0], sample=False)
    got = await _track(world)
    assert (got.state, got.alignment) == ('ok', 'utc')
    assert got.covered_from_s == 5.0


async def test_a_track_with_no_point_inside_the_video_is_outside(world: World) -> None:
    world.embedded = []
    world.covering = [
        track_row(20, kind='gpx_file', start=START - dt.timedelta(hours=1), seconds=3700)
    ]
    world.points = point_rows(
        20, [-3000.0, -2999.0, -2998.0, 4000.0, 4001.0, 4002.0], start=START, sample=False
    )
    got = await _track(world)
    assert (got.state, got.note) == ('outside', NOTES['outside'])
    assert got.segments == []
    assert got.track_id == str(uuid.UUID(int=20))


async def test_a_coarse_track_keeps_one_segment_and_does_not_interpolate(world: World) -> None:
    _own_track(world, [float(t) for t in range(0, 100, 30)], policy='store_coarse')
    got = await _track(world)
    assert (got.state, got.interpolate) == ('ok', False)
    assert len(got.segments) == 1


async def test_a_hole_in_the_track_splits_it_and_rows_never_join(world: World) -> None:
    world.embedded = [
        track_row(10, seconds=40),
        track_row(11, start=START + dt.timedelta(seconds=41), seconds=20),
    ]
    world.points = [
        *point_rows(10, [float(t) for t in [*range(10), *range(30, 40)]]),
        *point_rows(11, [41.0, 42.0, 43.0]),
    ]
    got = await _track(world)
    assert [len(s.points) for s in got.segments] == [10, 10, 3]


async def test_the_points_are_read_for_every_row_in_one_statement_within_the_bound(
    world: World,
) -> None:
    world.embedded = [track_row(10, n_points=10_000), track_row(11, n_points=10_000)]
    world.points = point_rows(10, [0.0, 1.0])
    await _track(world)
    args = world.point_args
    assert args['track_keys'] == [10, 11]
    assert args['last_seqs'] == [9_999, 9_999]
    assert args['stride'] == 3
    assert world.calls.count('points') == 1
    got = await _track(world)
    assert got.thinned


async def test_a_gpx_read_is_bounded_by_the_video_and_its_duration(world: World) -> None:
    world.embedded = []
    world.covering = [track_row(20, kind='gpx_file', n_points=500_000)]
    world.points = point_rows(20, [0.0, 1.0], sample=False)
    await _track(world)
    assert world.point_args['stride'] == 1
    assert world.point_args['time_from'] == START - dt.timedelta(seconds=60)
    assert world.point_args['time_to'] == START + dt.timedelta(seconds=160)


async def test_a_video_this_library_does_not_hold_is_none(world: World) -> None:
    world.video = None
    assert await read_video_track(None, PROJECT, IMAGE_ID) is None  # type: ignore[arg-type]
    assert world.calls == ['video']


# --- the route ------------------------------------------------------------------------------------


@pytest.fixture
def routed(monkeypatch: pytest.MonkeyPatch, library_record: Any) -> Any:
    @asynccontextmanager
    async def tx(*_a: Any) -> AsyncIterator[None]:
        yield

    monkeypatch.setattr(library_videos, 'project_tx', tx)
    monkeypatch.setattr(library_videos, 'current_project_id', lambda: PROJECT)
    with bind_project(library_record):
        yield library_record


async def test_the_four_routes_need_a_library_and_a_bad_id_is_404(routed: Any) -> None:
    from fastapi.routing import APIRoute

    from src.routers.curation._common import router

    wanted = {
        '/library/videos/{image_id}',
        '/library/videos/{image_id}/file',
        '/library/videos/{image_id}/track',
        '/library/tracks/{track_id}/videos',
    }
    found = {r.path: r for r in router.routes if isinstance(r, APIRoute) and r.path in wanted}
    assert set(found) == wanted
    for path, route in found.items():
        assert {d.call for d in route.dependant.dependencies} >= {require_library}, path
    for call in (
        library_videos.get_video_track_route('nope', None),  # type: ignore[arg-type]
        library_videos.get_track_videos_route('nope', None, TrackVideosQuery()),  # type: ignore[arg-type]
    ):
        with pytest.raises(HTTPException) as caught:
            await call
        assert caught.value.status_code == 404


async def test_the_track_route_serves_the_service_answer_and_404s_a_missing_video(
    routed: Any, world: World
) -> None:
    world.video = None
    with pytest.raises(HTTPException) as caught:
        await library_videos.get_video_track_route(to_wire(IMAGE_ID), None)  # type: ignore[arg-type]
    assert caught.value.status_code == 404
    world.video = video_row()
    answer = await library_videos.get_video_track_route(to_wire(IMAGE_ID), None)  # type: ignore[arg-type]
    assert answer.state == 'no_track'


# --- the videos along a track ---------------------------------------------------------------------


def _along(
    monkeypatch: pytest.MonkeyPatch, rows: list[dict[str, Any]], *, total: Any = None
) -> dict[str, Any]:
    from src.domain.list_totals import Total

    seen: dict[str, Any] = {'counts': 0}

    async def track_by_id(*_a: Any) -> dict[str, Any]:
        return track_row(30, kind='gpx_file', seconds=7200)

    async def videos_along(*_a: Any, **kwargs: Any) -> list[dict[str, Any]]:
        seen['limit'] = kwargs['limit']
        seen['after'] = kwargs['after']
        return rows[: kwargs['limit']]

    async def videos_along_total(*_a: Any, **_k: Any) -> Total:
        seen['counts'] += 1
        return total or Total(len(rows))

    async def no_rule(*_a: Any) -> ViewFilter:
        return ViewFilter()

    monkeypatch.setattr(service, 'track_by_id', track_by_id)
    monkeypatch.setattr(service, 'view_filter', no_rule)
    monkeypatch.setattr(reads, 'videos_along', videos_along)
    monkeypatch.setattr(reads, 'videos_along_total', videos_along_total)
    return seen


def _video_at(i: int) -> dict[str, Any]:
    return {
        'image_id': uuid.UUID(int=100 + i),
        'path': f'source/ab/{i:02d}/ab12cd34ef56.mp4',
        'source_identifier': f'Phone\\clip{i}.mp4',
        'start_utc': START + dt.timedelta(seconds=600 * i),
        'duration_s': 30.0,
        'k0': START + dt.timedelta(seconds=600 * i),
        'k1': 100 + i,
    }


async def test_the_videos_along_a_track_have_their_offset_and_the_total(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _along(monkeypatch, [_video_at(1), _video_at(2)])
    got = await read_track_videos(None, PROJECT, uuid.UUID(int=30), TrackVideosQuery(limit=5))  # type: ignore[arg-type]
    assert got is not None
    TrackVideos.model_validate(got.model_dump())
    assert [(v.file_name, v.offset_s) for v in got.videos] == [
        ('clip1.mp4', 600.0),
        ('clip2.mp4', 1200.0),
    ]
    assert got.videos[0].start_utc == '2023-10-10T12:10:00Z'
    assert (got.total, got.total_capped, got.total_unknown, got.next_cursor) == (
        2,
        False,
        False,
        None,
    )
    assert seen['limit'] == 6
    assert seen['counts'] == 1


async def test_a_capped_count_and_a_timed_out_count_are_served_as_such(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.domain.list_totals import Total

    _along(monkeypatch, [_video_at(1)], total=Total.of_count(10_001, 10_000))
    capped = await read_track_videos(None, PROJECT, uuid.UUID(int=30), TrackVideosQuery())  # type: ignore[arg-type]
    assert capped is not None
    assert (capped.total, capped.total_capped) == (10_000, True)
    _along(monkeypatch, [_video_at(1)], total=Total.not_counted())
    unknown = await read_track_videos(None, PROJECT, uuid.UUID(int=30), TrackVideosQuery())  # type: ignore[arg-type]
    assert unknown is not None
    assert unknown.total_unknown


async def test_the_next_page_carries_the_total_and_does_not_count_again(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen = _along(monkeypatch, [_video_at(i) for i in range(1, 6)])
    first = await read_track_videos(None, PROJECT, uuid.UUID(int=30), TrackVideosQuery(limit=2))  # type: ignore[arg-type]
    assert first is not None
    assert first.next_cursor is not None
    assert seen['counts'] == 1
    second = await read_track_videos(
        None,  # type: ignore[arg-type]
        PROJECT,
        uuid.UUID(int=30),
        TrackVideosQuery(limit=2, cursor=first.next_cursor),
    )
    assert second is not None
    assert seen['counts'] == 1
    assert second.total == 5
    assert seen['after'] is not None


async def test_a_foreign_cursor_is_refused_and_an_unknown_track_is_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _along(monkeypatch, [])
    with pytest.raises(CursorError):
        await read_track_videos(None, PROJECT, uuid.UUID(int=30), TrackVideosQuery(cursor='x'))  # type: ignore[arg-type]

    async def nothing(*_a: Any) -> None:
        return None

    monkeypatch.setattr(service, 'track_by_id', nothing)
    assert await read_track_videos(None, PROJECT, uuid.UUID(int=30), TrackVideosQuery()) is None  # type: ignore[arg-type]
