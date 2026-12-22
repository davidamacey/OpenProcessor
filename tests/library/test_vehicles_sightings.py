"""The sightings and the map of one vehicle: photo and video sightings merged and ordered, ids from public ids only, the
place left out when positions are not served, the 20,000 bound, drives and thinning (plan 15 section 4.5, queries Q2 and
Q3). Offline; the statements are proved by ``tests/db/test_vehicle_analyst_plans.py`` (pending the wave run)."""

from __future__ import annotations

import datetime as dt
import uuid
from contextlib import asynccontextmanager
from typing import Any

import pytest

from src.core.exceptions import RequestRejectedError
from src.db.repos import sighting_reads as reads
from src.schemas.curation.library_vehicles import VehicleMapQuery, VehicleSightingsQuery
from src.schemas.curation.privacy_display import RedactBox
from src.services.curation.list_cursor import CursorError
from src.services.library import sightings
from src.services.privacy.redact_boxes import PhotoRedaction


PROJECT = uuid.UUID(int=9)
SESSION: Any = None
IMAGE = uuid.UUID(int=4)
VIDEO = uuid.UUID(int=5)
CROP = uuid.UUID(int=6)
T0 = dt.datetime.fromisoformat('2024-03-02T08:00:00')


def _photo(ref: int, minutes: int, **over: Any) -> dict[str, Any]:
    at = T0 + dt.timedelta(minutes=minutes)
    row: dict[str, Any] = {
        'kind': 'p',
        'ref': ref,
        'photo_key': 10 + ref,
        'image_id': IMAGE,
        'content_sha256': bytes.fromhex('ab' * 32),
        'imohash': b'\x00' * 16,
        'crop_id': CROP,
        'box_id': 'b1',
        'bbox': [0.1, 0.2, 0.3, 0.4],
        'text': 'AB-123',
        'text_tier': 'confident',
        'text_source': 'ocr',
        'text_choice': 'readers_agree',
        'text_disagreement': False,
        'text_reader': 'ocr',
        'texts': None,
        'seen': at,
        'taken_local': at + dt.timedelta(hours=1),
        'lat': 38.7,
        'lon': -9.1,
    }
    row.update(over)
    return row


def _video(ref: int, minutes: int, **over: Any) -> dict[str, Any]:
    at = T0 + dt.timedelta(minutes=minutes)
    row: dict[str, Any] = {
        'kind': 'v',
        'ref': ref,
        'photo_key': 50 + ref,
        'image_id': VIDEO,
        'content_sha256': bytes.fromhex('cd' * 32),
        'imohash': b'\x01' * 16,
        'track_no': 3,
        'bbox': [0.4, 0.5, 0.6, 0.7],
        'text': 'AB-123',
        'text_tier': 'partial',
        'text_choice': None,
        'text_disagreement': True,
        'text_reader': 'ocr',
        'texts': {'ocr': 'AB-123', 'line_reader': 'A8-123'},
        'seen': at,
        'taken_local': at,
        'lat': 38.8,
        'lon': -9.2,
        'start_s': 4.0,
        'end_s': 9.5,
        'best_t_s': 6.0,
        'still_t_s': 6.0,
        'still_kept': True,
    }
    row.update(over)
    return row


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {
        'rows': {'p': [], 'v': []},
        'asked': [],
        'total': 0,
        'policy': 'store',
        'by_key': {},
        'by_frame': {},
        'key_reads': [],
        'frame_reads': [],
    }

    @asynccontextmanager
    async def tx(*_a: Any):
        yield

    async def visible(_s: Any, _p: Any) -> Any:
        from src.db.queries.library_filter import LibraryScope
        from src.services.library import query

        scope = LibraryScope(project_id=PROJECT, location_policy=state['policy'])
        from src.domain.library_filter import LibraryFilterSpec

        return scope, query.build(scope, query.ListSpec(LibraryFilterSpec()))

    async def fetch(_s: Any, kind: str, _w: Any, _p: Any, **kw: Any) -> list[dict[str, Any]]:
        state['asked'].append((kind, kw))
        rows = sorted(state['rows'][kind], key=sightings._sort_key, reverse=kw['newest'])
        after = kw['after']
        if after is not None:
            key = (after[0], after[1], after[2])
            rows = [
                r
                for r in rows
                if (sightings._sort_key(r) < key if kw['newest'] else sightings._sort_key(r) > key)
            ]
        if kw['positioned']:
            rows = [r for r in rows if r['lat'] is not None]
        return rows[: kw['limit']]

    async def count(*_a: Any, **_k: Any) -> int:
        return state['total']

    async def by_key(_s: Any, _p: Any, keys: Any) -> dict[int, PhotoRedaction]:
        state['key_reads'].append(sorted(keys))
        return {k: state['by_key'].get(k, PhotoRedaction()) for k in keys}

    async def by_frame(_s: Any, _p: Any, frames: Any) -> dict[Any, PhotoRedaction]:
        state['frame_reads'].append(sorted(frames))
        return {f: state['by_frame'].get(f, PhotoRedaction()) for f in frames}

    monkeypatch.setattr(sightings, 'covers_by_key', by_key)
    monkeypatch.setattr(sightings, 'covers_by_frame', by_frame)
    monkeypatch.setattr(sightings, 'project_tx', tx)
    monkeypatch.setattr(sightings.vehicles, 'visible', visible)
    monkeypatch.setattr(sightings.sightings_reads, 'sightings', fetch)
    monkeypatch.setattr(sightings.sightings_reads, 'count_sightings', count)
    monkeypatch.setattr(sightings, 'project_api_base', lambda: '/p')
    monkeypatch.setattr(
        sightings,
        'still_url',
        lambda image, t: f'/p/library/videos/{image.hex}/still?t_ms={round(t * 1000)}',
    )
    return state


@pytest.mark.asyncio
async def test_photo_and_video_sightings_are_merged_newest_first_with_ids_from_public_ids(
    world: dict[str, Any],
) -> None:
    world['rows'] = {'p': [_photo(1, 0), _photo(2, 30)], 'v': [_video(1, 15)]}
    got = await sightings.vehicle_sightings(SESSION, PROJECT, 'AB123', VehicleSightingsQuery())
    assert [s.sighting_id for s in got.sightings] == [
        f'p.{CROP.hex}.b1',
        f'v.{VIDEO.hex}.3',
        f'p.{CROP.hex}.b1',
    ]
    assert [s.kind for s in got.sightings] == ['photo', 'video', 'photo']
    video = got.sightings[1]
    assert (video.video_t_s, video.video_end_s, video.open.t) == (4.0, 9.5, 6.0)
    assert video.thumbnail_url == f'/p/library/videos/{VIDEO.hex}/still?t_ms=6000'
    assert video.reading.agreement == 'disagree'
    assert video.reading.texts == {'ocr': 'AB-123', 'line_reader': 'A8-123'}
    assert (video.reading.vehicle_item, video.reading.box_id) == (VIDEO.hex, 't3')
    assert got.sightings[0].open.t is None
    assert got.sightings[0].place is not None
    assert (got.sightings[0].seen_utc, got.sightings[0].seen_at) == (
        '2024-03-02T08:30:00',
        '2024-03-02T09:30:00',
    )
    assert str(PROJECT) not in got.model_dump_json(), 'no integer key or project id is on the wire'
    assert not any(k in got.model_dump_json() for k in ('photo_key', 'still_box_key'))


@pytest.mark.asyncio
async def test_each_sighting_carries_the_cover_of_the_picture_its_thumbnail_shows(
    world: dict[str, Any],
) -> None:
    face = RedactBox(kind='face', style='blur', box=[0.1, 0.1, 0.3, 0.3])
    plate = RedactBox(kind='plate', style='cover', box=[0.4, 0.5, 0.6, 0.6])
    # the photo, a video whose still was kept (its frame), and a video whose still was not (its poster)
    world['rows'] = {
        'p': [_photo(1, 0)],
        'v': [_video(1, 15), _video(2, 30, still_kept=False)],
    }
    world['by_key'] = {11: PhotoRedaction((face,)), 52: PhotoRedaction(pending=True)}
    world['by_frame'] = {(51, 6.0): PhotoRedaction((plate,))}
    got = await sightings.vehicle_sightings(SESSION, PROJECT, 'AB123', VehicleSightingsQuery())
    photo, *videos = sorted(got.sightings, key=lambda s: s.kind)
    kept = next(s for s in videos if 'still' in s.thumbnail_url)
    poster = next(s for s in videos if 'thumbnail' in s.thumbnail_url)
    assert (photo.redact, photo.redact_pending) == ([face], False)
    assert (kept.redact, kept.redact_pending) == ([plate], False)
    assert (poster.redact, poster.redact_pending) == ([], True)
    assert world['key_reads'] == [[11, 52]]
    assert world['frame_reads'] == [[(51, 6.0)]]


@pytest.mark.asyncio
async def test_only_the_page_is_read_for_covers_not_the_extra_row_that_tells_there_is_more(
    world: dict[str, Any],
) -> None:
    world['rows'] = {'p': [_photo(n, n) for n in range(1, 4)], 'v': []}
    got = await sightings.vehicle_sightings(
        SESSION, PROJECT, 'AB123', VehicleSightingsQuery(limit=2)
    )
    assert len(got.sightings) == 2
    assert world['key_reads'] == [[12, 13]]


@pytest.mark.asyncio
async def test_oldest_first_reverses_the_order(world: dict[str, Any]) -> None:
    world['rows'] = {'p': [_photo(1, 0), _photo(2, 30)], 'v': [_video(1, 15)]}
    got = await sightings.vehicle_sightings(
        SESSION, PROJECT, 'AB123', VehicleSightingsQuery(order='oldest')
    )
    assert [s.kind for s in got.sightings] == ['photo', 'video', 'photo']
    assert got.sightings[0].seen_utc == '2024-03-02T08:00:00'


@pytest.mark.asyncio
@pytest.mark.parametrize('order', ['newest', 'oldest'])
async def test_a_keyset_walk_one_by_one_visits_every_sighting_once(
    world: dict[str, Any], order: str
) -> None:
    world['rows'] = {
        'p': [_photo(1, 0), _photo(2, 30), _photo(3, 30)],
        'v': [_video(1, 15), _video(2, 30)],
    }
    whole = await sightings.vehicle_sightings(
        SESSION, PROJECT, 'AB123', VehicleSightingsQuery(order=order, limit=10)
    )
    walked: list[tuple[str, str | None]] = []
    cursor = None
    for _ in range(8):
        page = await sightings.vehicle_sightings(
            SESSION,
            PROJECT,
            'AB123',
            VehicleSightingsQuery(order=order, limit=1, cursor=cursor),
        )
        walked += [(s.kind, s.seen_utc) for s in page.sightings]
        cursor = page.next_cursor
        if cursor is None:
            break
    assert walked == [(s.kind, s.seen_utc) for s in whole.sightings]
    assert len(walked) == 5


@pytest.mark.asyncio
async def test_the_place_is_left_out_when_the_library_serves_no_positions(
    world: dict[str, Any],
) -> None:
    world['rows'] = {'p': [_photo(1, 0)], 'v': [_video(1, 15)]}
    world['policy'] = 'drop'
    got = await sightings.vehicle_sightings(SESSION, PROJECT, 'AB123', VehicleSightingsQuery())
    assert [s.place for s in got.sightings] == [None, None]


@pytest.mark.asyncio
async def test_a_sighting_with_no_clock_has_no_time(world: dict[str, Any]) -> None:
    world['rows'] = {
        'p': [_photo(1, 0, seen=reads.NEVER, taken_local=None, lat=None, lon=None)],
        'v': [],
    }
    got = await sightings.vehicle_sightings(SESSION, PROJECT, 'AB123', VehicleSightingsQuery())
    assert (got.sightings[0].seen_utc, got.sightings[0].seen_at, got.sightings[0].place) == (
        None,
        None,
        None,
    )


@pytest.mark.asyncio
async def test_a_vehicle_with_more_than_the_bound_says_to_narrow_by_time(
    world: dict[str, Any],
) -> None:
    world['total'] = reads.SIGHTINGS_MAX + 1
    with pytest.raises(RequestRejectedError) as caught:
        await sightings.vehicle_sightings(SESSION, PROJECT, 'AB123', VehicleSightingsQuery())
    assert caught.value.detail['error'] == 'vehicle_too_many_sightings'
    assert world['asked'] == []


def test_a_cursor_of_another_order_is_refused() -> None:
    with pytest.raises(CursorError):
        sightings._resume('garbage', 'newest')


@pytest.mark.asyncio
async def test_the_map_is_drives_in_time_order_split_where_the_gap_exceeds_thirty_minutes(
    world: dict[str, Any],
) -> None:
    world['rows'] = {
        'p': [_photo(1, 0), _photo(2, 20), _photo(3, 120, lat=None, lon=None)],
        'v': [_video(1, 40), _video(2, 200)],
    }
    got = await sightings.vehicle_map(SESSION, PROJECT, 'AB123', VehicleMapQuery())
    assert [[p.seen_utc for p in run] for run in got.segments] == [
        ['2024-03-02T08:00:00', '2024-03-02T08:20:00', '2024-03-02T08:40:00'],
        ['2024-03-02T11:20:00'],
    ]
    assert not got.thinned
    assert world['asked'][0][1]['texts'] is False
    assert world['asked'][0][1]['positioned'] is True


@pytest.mark.asyncio
async def test_a_map_point_says_what_to_open_the_photo_or_the_video_at_the_second_it_came_into_view(
    world: dict[str, Any],
) -> None:
    world['rows'] = {'p': [_photo(1, 0)], 'v': [_video(1, 10)]}
    got = await sightings.vehicle_map(SESSION, PROJECT, 'AB123', VehicleMapQuery())
    photo, video = got.segments[0]
    assert photo.open.model_dump() == {'image_id': IMAGE.hex, 't': None}
    assert video.open.model_dump() == {'image_id': VIDEO.hex, 't': 6.0}
    assert (photo.sighting_id, video.sighting_id) == (f'p.{CROP.hex}.b1', f'v.{VIDEO.hex}.3')


@pytest.mark.asyncio
async def test_the_map_is_thinned_to_two_thousand_points_and_keeps_the_ends(
    world: dict[str, Any],
) -> None:
    world['rows'] = {'p': [_photo(n, n) for n in range(1, 3001)], 'v': []}
    got = await sightings.vehicle_map(SESSION, PROJECT, 'AB123', VehicleMapQuery())
    points = [p for run in got.segments for p in run]
    assert len(points) == sightings.MAP_POINTS
    assert got.thinned
    assert points[0].seen_utc == '2024-03-02T08:01:00'
    assert points[-1].seen_utc == (T0 + dt.timedelta(minutes=3000)).isoformat()


@pytest.mark.asyncio
async def test_the_map_is_empty_with_a_sentence_when_positions_are_not_served(
    world: dict[str, Any],
) -> None:
    world['policy'] = 'drop'
    world['rows'] = {'p': [_photo(1, 0)], 'v': []}
    got = await sightings.vehicle_map(SESSION, PROJECT, 'AB123', VehicleMapQuery())
    assert (got.segments, got.note) == ([], sightings.POSITIONS_OFF)
    assert world['asked'] == []


def test_a_typed_plate_is_a_photo_sighting_in_the_page_and_the_count() -> None:
    """A typed plate's ``box_state`` row has no ``box_key``: the row's own key orders it and nothing drops it."""
    page = reads.sightings_sql(
        'p', ['x'], newest=True, after=True, seen_from=False, seen_to=False, texts=False
    )
    count = reads.count_sql('p', ['x'], seen_from=False, seen_to=False)
    assert 'bx.box_row_key AS ref' in page
    assert 'bx.box_row_key < :after_ref' in page
    for sql in (page, count):
        assert 'box_key IS NOT NULL' not in sql


def test_the_statements_are_keyset_in_expanded_form_bound_and_never_offset() -> None:
    for kind in ('p', 'v'):
        sql = reads.sightings_sql(
            kind, ['s.project_id = :p'], newest=True, after=True, seen_from=True, seen_to=True
        )
        assert 'OFFSET' not in sql.upper()
        assert ':after_seen' in sql
        assert ':after_ref' in sql
        assert ':seen_from' in sql
        assert ':seen_to' in sql
        assert 'ORDER BY' in sql
        assert sql.endswith('LIMIT :lim')
        assert '), (' not in sql, 'no row-value comparison'
    photo = reads.sightings_sql(
        'p', ['x'], newest=False, after=False, seen_from=False, seen_to=False, texts=False
    )
    assert 'box_texts' not in photo
    assert "bx.state <> 'rejected'" in photo
    assert 'ASC' in photo
    video = reads.sightings_sql(
        'v', ['x'], newest=True, after=False, seen_from=False, seen_to=False, positioned=True
    )
    assert 't.best_lat IS NOT NULL' in video
    assert "r.source = 'region'" in video
