"""The location-purge step: every stored position is brought within the policy, counts only (CM-4)."""

from __future__ import annotations

import sys
import uuid
from datetime import UTC, datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast
from unittest.mock import AsyncMock, MagicMock

import psycopg
import pytest

from curation.capture_backfill_fakes import BackfillCtx, CaptureRecord, bind_backfill
from src.db.models.photos import PhotoCapture
from src.db.repos.photos import located_captures
from src.db.session import async_session_factory, project_tx
from src.domain.gps_track import TrackFix
from src.domain.location_policy import COARSE_DECIMALS, capture_row_within
from src.services.library.metadata import tracks as track_service
from src.services.source_backfill import job, location_purge
from src.tasks.runtime.context import JobResult
from tests._fake_args import fake_session


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))

if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase
    from sqlalchemy.ext.asyncio import AsyncSession


@pytest.fixture(autouse=True)
def tracks_purged(monkeypatch: pytest.MonkeyPatch) -> list[tuple[Any, str]]:
    """The offline walks have no database: the track purge of the end of a walk is recorded, not run, and the
    graph's centres are left alone."""
    calls: list[tuple[Any, str]] = []

    async def record(_session: Any, project_id: Any, policy: str) -> int:
        calls.append((project_id, policy))
        return 0

    async def no_centres(*_args: Any) -> None:
        return None

    monkeypatch.setattr(location_purge, 'purge_tracks', record)
    monkeypatch.setattr(location_purge.graph_repo, 'limit_centres', no_centres)
    return calls


def _row(photo_key: int, lat: float | None, lon: float | None, **extra: Any) -> dict[str, Any]:
    located = lat is not None
    return {
        'photo_key': photo_key,
        'analyser_id': 5,
        'exif_status': 'ok',
        'has_location': True,
        'lat': lat,
        'lon': lon,
        'altitude_m': 410.0 if located else None,
        'location_accuracy_m': 4.0 if located else None,
        'heading_deg': 90.0 if located else None,
        'location_precision': 'exact' if located else None,
        'gps_speed_mps': 3.5 if located else None,
        'gps_direction_ref': 'T' if located else None,
        'gps_datum': 'WGS-84' if located else None,
        'camera_make': 'Acme',
        **extra,
    }


def _seed(record: CaptureRecord, *rows: dict[str, Any]) -> None:
    for row in rows:
        record.photos[row['photo_key']] = f'k{row["photo_key"]}'
        record.captures[row['photo_key']] = row


_POSITION = (
    'lat', 'lon', 'altitude_m', 'location_accuracy_m', 'heading_deg', 'location_precision',
    'gps_speed_mps', 'gps_direction_ref', 'gps_datum',
)  # fmt: skip


@pytest.mark.asyncio
async def test_a_switch_to_drop_removes_every_position_field_and_a_rerun_writes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = bind_backfill(monkeypatch, 'drop')
    _seed(record, _row(1, 47.123456, 8.987654), _row(2, -33.9, 151.2), _row(3, None, None))
    record.photos[4] = 'k4'  # a photo with no capture row at all

    first = await job.run(BackfillCtx(['location_purge']))

    assert isinstance(first, JobResult)
    assert first.result is not None
    assert first.result['location_purged'] == 2
    for key in (1, 2):
        row = record.captures[key]
        assert {f: row[f] for f in _POSITION} == dict.fromkeys(_POSITION)
        assert row['has_location'] is True
        assert row['camera_make'] == 'Acme'
    assert '47.12' not in str(first.result)

    writes = record.capture_writes
    second = await job.run(BackfillCtx(['location_purge']))
    assert isinstance(second, JobResult)
    assert second.result is not None
    assert second.result['location_purged'] == 0
    assert record.capture_writes == writes


@pytest.mark.asyncio
async def test_a_switch_to_store_coarse_rounds_exact_positions_and_leaves_coarse_ones(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = bind_backfill(monkeypatch, 'store_coarse')
    coarse = _row(
        2, 10.0, 20.0, location_precision='coarse', altitude_m=None, location_accuracy_m=None,
        heading_deg=None, gps_speed_mps=None, gps_direction_ref=None, gps_datum=None,
    )  # fmt: skip
    _seed(record, _row(1, 47.123456, 8.987654), coarse)

    first = await job.run(BackfillCtx(['location_purge']))

    assert isinstance(first, JobResult)
    assert first.result is not None
    assert first.result['location_purged'] == 1
    row = record.captures[1]
    assert (row['lat'], row['lon'], row['location_precision']) == (47.12, 8.99, 'coarse')
    assert (row['altitude_m'], row['location_accuracy_m'], row['heading_deg']) == (None,) * 3
    assert (row['gps_speed_mps'], row['gps_direction_ref'], row['gps_datum']) == (None,) * 3
    assert record.captures[2] == coarse


@pytest.mark.asyncio
async def test_store_leaves_everything_and_reads_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    record = bind_backfill(monkeypatch, 'store')
    _seed(record, _row(1, 47.1, 8.9))
    await job.run(BackfillCtx(['location_purge']))
    assert record.pages == []
    assert (record.captures[1]['lat'], record.captures[1]['lon']) == (47.1, 8.9)


@pytest.mark.asyncio
async def test_the_walk_is_paged_and_the_first_page_waits_for_every_cached_policy(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    record = bind_backfill(monkeypatch, 'drop')
    waits: list[int] = []

    async def settle() -> None:
        waits.append(1)

    monkeypatch.setattr(job, 'settle', settle)
    monkeypatch.setattr(location_purge, 'PURGE_BATCH', 2)
    _seed(record, _row(1, 1.5, 2.5), _row(2, 1.5, 2.5), _row(3, 1.5, 2.5))
    ctx = BackfillCtx(['location_purge'])
    result = await job.run(ctx)
    assert isinstance(result, JobResult)
    assert result.result is not None
    assert result.result['location_purged'] == 3
    assert waits == [1]
    assert record.pages == [2, 2, 2]
    assert [c['purge_after'] for c in ctx.checkpoints] == [2, 3]

    resumed = BackfillCtx(['location_purge'], resume_from=ctx.checkpoints[0])
    await job.run(resumed)
    assert waits == [1]


@pytest.mark.asyncio
async def test_the_purge_reads_the_stored_policy_not_this_workers_cached_one(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """An earlier job in the same worker cached `store`; the switch to `drop` was stored after."""
    record = bind_backfill(monkeypatch, 'store')

    async def read(*, fresh: bool = False) -> tuple[str, int]:
        return ('drop', 2) if fresh else ('store', 1)

    monkeypatch.setattr(job, 'read_location_policy', read)
    _seed(record, _row(1, 1.5, 2.5))
    await job.run(BackfillCtx(['location_purge']))
    assert record.captures[1]['lat'] is None, 'the purge ran under the stale cached policy'


@pytest.mark.asyncio
async def test_an_unknown_step_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    bind_backfill(monkeypatch, 'drop')
    for step in ('frobnicate', 'content'):
        with pytest.raises(job.UnknownStepError):
            await job.run(BackfillCtx([step]))


def test_a_purged_row_is_what_ingest_stores_under_the_policy() -> None:
    from src.domain.capture_metadata import CaptureLocation, CaptureMetadata
    from src.services.source_backfill.capture import capture_row

    meta = CaptureMetadata(
        exif_status='ok',
        has_location=True,
        location=CaptureLocation(
            47.123456, 8.987654, 410.0, 4.0, 90.0, speed_mps=3.5, direction_ref='T', datum='WGS-84'
        ),
    )
    stored = capture_row(meta, 'store', photo_key=1, analyser_id=5)
    for policy in ('drop', 'store_coarse'):
        assert capture_row_within(stored, policy) == capture_row(
            meta, policy, photo_key=1, analyser_id=5
        )


def test_a_write_naming_only_some_columns_is_brought_within_the_policy() -> None:
    row = {'photo_key': 1, 'lat': 38.722252, 'lon': -9.139337, 'exif_status': 'ok'}
    coarse = {**row, 'lat': 38.72, 'lon': -9.14}
    assert capture_row_within(row, 'store') == row
    assert capture_row_within(row, 'store_coarse') == coarse
    assert capture_row_within(row, 'drop') == {**row, 'lat': None, 'lon': None}
    dated = {'photo_key': 1, 'taken_at': None, 'exif_status': 'ok'}
    assert capture_row_within(dated, 'drop') == dated


@pytest.mark.asyncio
async def test_a_located_capture_row_carries_no_generated_column() -> None:
    """The purge writes the rows it read back through the capture upsert, and PostgreSQL refuses a value
    for a generated column (``camera_digest``): the read must leave such a column out."""
    stored = PhotoCapture(photo_key=7, analyser_id=5, exif_status='ok', lat=1.0, lon=2.0)
    stored.camera_digest = 'd' * 32
    found = MagicMock()
    found.scalars.return_value = [stored]
    session = MagicMock()
    session.execute = AsyncMock(return_value=found)

    (row,) = await located_captures(cast('AsyncSession', session), [7])

    generated = {c.key for c in PhotoCapture.__table__.columns if c.computed is not None}
    assert generated == {'camera_digest'}
    assert not generated & set(row)
    assert row['photo_key'] == 7
    assert row['lat'] == 1.0


@pytest.mark.asyncio
async def test_the_end_of_the_photo_walk_purges_the_tracks_under_the_same_policy(
    monkeypatch: pytest.MonkeyPatch, tracks_purged: list[tuple[Any, str]]
) -> None:
    project = uuid.uuid4()

    async def no_photos(*_args: Any, **_kwargs: Any) -> list[int]:
        return []

    monkeypatch.setattr(location_purge, 'photo_page', no_photos)

    counts = await location_purge.purge_page(fake_session(), project, 'store_coarse', 41)

    assert counts.last_photo_key is None
    assert tracks_purged == [(project, 'store_coarse')]


# --- the tracks, against PostgreSQL --------------------------------------------------------------

START = datetime(2023, 10, 10, 12, 0, tzinfo=UTC)


def _fixes(n: int) -> list[TrackFix]:
    return [
        TrackFix(
            t_utc=START + timedelta(seconds=i),
            lat=38.7234567 + i * 1e-5,
            lon=-9.1234567,
            alt_m=20.0,
            speed_mps=1.5,
            heading_deg=90.0,
            t_media_s=float(i),
        )
        for i in range(n)
    ]


async def _store(project: uuid.UUID, name: str, n: int) -> None:
    async with async_session_factory()() as session, project_tx(session, project):
        await track_service.store_segments(
            session,
            project,
            source_kind='gpx_file',
            video_key=None,
            file_name=name,
            device=None,
            segments=[_fixes(n)],
            policy='store',
        )


async def _purge(project: uuid.UUID, policy: str) -> int:
    async with async_session_factory()() as session, project_tx(session, project):
        return await track_service.purge_tracks(session, project, policy)


def _tracks(pg: PgDatabase, project: uuid.UUID) -> list[tuple[Any, ...]]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return conn.execute(
            'SELECT t.file_name, t.n_points, t.policy_applied, '
            'array_agg(p.seq ORDER BY p.seq), count(p.seq), max(p.alt_m), min(p.lat), '
            'min(t.min_lat), max(t.max_lat) '
            'FROM media_tracks t LEFT JOIN media_track_points p USING (track_key) '
            'WHERE t.project_id = %s GROUP BY t.track_key ORDER BY t.file_name',
            (project,),
        ).fetchall()


@pytest.fixture
def two_projects(pg: PgDatabase) -> tuple[uuid.UUID, uuid.UUID]:
    from _research_seed import make_project

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return make_project(conn, f'pg-{uuid.uuid4().hex[:8]}'), make_project(
            conn, f'po-{uuid.uuid4().hex[:8]}'
        )


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_turning_the_policy_to_drop_deletes_the_projects_tracks_and_only_its_own(
    pg: PgDatabase, two_projects: tuple[uuid.UUID, uuid.UUID]
) -> None:
    mine, theirs = two_projects
    await _store(mine, 'a.gpx', 10)
    await _store(theirs, 'b.gpx', 10)

    assert await _purge(mine, 'drop') == 1

    assert _tracks(pg, mine) == []
    assert len(_tracks(pg, theirs)) == 1


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_store_coarse_thins_rounds_and_renumbers_and_a_second_run_changes_nothing(
    pg: PgDatabase, two_projects: tuple[uuid.UUID, uuid.UUID]
) -> None:
    mine, theirs = two_projects
    await _store(mine, 'a.gpx', 120)
    await _store(theirs, 'b.gpx', 120)

    assert await _purge(mine, 'store_coarse') == 1
    name, n_points, applied, seqs, stored, altitude, lowest, box_low, box_high = _tracks(pg, mine)[
        0
    ]

    assert (name, applied) == ('a.gpx', 'store_coarse')
    assert n_points == stored == 5, 'one point per 30 s of 120 s, and the last'
    assert seqs == [0, 1, 2, 3, 4], 'renumbered from 0, so n_points - 1 is the last seq'
    assert altitude is None
    assert lowest == round(38.7234567, COARSE_DECIMALS)
    assert box_low == lowest
    assert box_high >= box_low
    untouched = _tracks(pg, theirs)[0]
    assert (untouched[1], untouched[2], untouched[5]) == (120, 'store', 20.0)

    assert await _purge(mine, 'store_coarse') == 0
    assert await _purge(mine, 'store') == 0
