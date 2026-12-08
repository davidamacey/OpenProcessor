"""The metadata report: a stored job result with served labels, never a scan inside a request."""

from __future__ import annotations

import asyncio
import datetime as dt
from typing import Any

import pytest
from _metadata_world import Shot, world
from sqlalchemy import event

from src.config.retention import METADATA_REPORT_MAX_AGE
from src.db.repos import library_report as repo
from src.db.session import async_session_factory
from src.domain.capture_metadata import PARSER_VERSION
from src.services.library.metadata import report


def _group(serial: str | None, source: str | None, offset: int | None, n: int) -> repo.PhotoGroup:
    taken = dt.datetime(2019, 6, 14, 18, 0, 0, tzinfo=dt.UTC).replace(tzinfo=None)
    return repo.PhotoGroup('Fujifilm', 'X-T3', serial, source, offset, n, taken, taken, 0, 0)


def test_offsets_print_as_utc_offsets_and_a_missing_one_as_none() -> None:
    assert [report.offset_key(m) for m in (60, -330, 0, None)] == [
        '+01:00',
        '-05:30',
        '+00:00',
        'none',
    ]


def test_the_fold_groups_by_camera_and_keeps_only_the_serial_suffix() -> None:
    rows, undated, unreadable = report.fold(
        [
            _group('SN-004821', 'exif_original', 60, 5),
            _group('SN-004821', 'gps_utc', None, 2),
            _group('OTHER-1111', 'exif_original', 60, 1),
        ],
        [repo.VideoGroup('Fujifilm', 'X-T3', 'SN-004821', 3)],
    )
    assert (undated, unreadable) == (0, 0)
    first = rows[0]
    assert (first.serial_suffix, first.photos, first.videos) == ('4821', 7, 3)
    assert first.time_sources == {'exif_original': 5, 'gps_utc': 2}
    assert first.offsets == {'+01:00': 5, 'none': 2}
    assert 'SN-004821' not in report.MetadataReport.model_dump_json(_report_of(rows))


def _report_of(rows: list[Any]) -> Any:
    sources, offsets = report.labels_of(rows)
    return report.MetadataReport(
        cameras=rows,
        undated=0,
        unreadable=0,
        with_location=0,
        tracks=0,
        parser='capture@2',
        time_source_labels=sources,
        offset_labels=offsets,
        computed_at=None,
    )


def test_labels_cover_every_served_key_and_leave_offsets_to_stand_for_themselves() -> None:
    rows, _u, _r = report.fold(
        [_group(None, 'exif_original', 60, 1), _group(None, 'mystery', None, 1)], []
    )
    sources, offsets = report.labels_of(rows)
    assert sources == {'exif_original': 'Camera clock'}
    assert offsets == {'none': 'Not recorded'}


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_the_job_groups_in_one_statement_per_table_however_many_cameras(pg) -> None:
    async def scenario() -> Any:
        w = await world(
            pg,
            'rep',
            [
                Shot(serial='SN-004821'),
                Shot(serial='SN-004821'),
                Shot(serial='SN-000007', model='Z6'),
                Shot(local=None, offset=None, model=None),
            ],
        )
        statements: list[str] = []
        async with async_session_factory()() as session:
            event.listen(
                session.get_bind().engine,
                'before_cursor_execute',
                lambda _c, _cur, stmt, *_a: statements.append(stmt),
            )
        return w, await report.compute(w.project), statements

    w, result, statements = asyncio.run(scenario())
    by_model = {(c.model, c.serial_suffix): c for c in result.cameras}
    assert by_model[('X-T3', '4821')].photos == 2
    assert by_model[('Z6', '0007')].photos == 1
    assert result.undated == 1
    assert result.parser == PARSER_VERSION
    assert result.computed_at is not None
    assert result.time_source_labels['exif_original'] == 'Camera clock'
    assert sum('FROM photo_capture' in s for s in statements) == 1
    assert sum('FROM library_videos' in s for s in statements) == 1
    assert w.project


@pytest.mark.db
@pytest.mark.usefixtures('bound_async_engine')
def test_the_route_serves_the_stored_result_and_starts_the_job_only_when_it_is_old(
    pg, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[str] = []

    async def fake_start(_session: Any, kind: str, _project: Any, **_kw: Any) -> None:
        started.append(kind)

    monkeypatch.setattr(report, 'start_job', fake_start)
    now = dt.datetime.now(dt.UTC)
    fresh = _stored(now)
    old = _stored(now - METADATA_REPORT_MAX_AGE - dt.timedelta(minutes=1))

    async def scenario(stored: dict[str, Any] | None) -> Any:
        w = await world(pg, 'repr', [Shot()])

        async def newest(*_a: Any, **_k: Any) -> dict[str, Any] | None:
            return stored

        monkeypatch.setattr(report.repo, 'newest_result', newest)
        async with async_session_factory()() as session:
            return await report.read_report(session, w.project)

    served = asyncio.run(scenario(fresh))
    assert (served.refreshing, started) == (False, [])
    assert served.time_source_labels == {'exif_original': 'Camera clock'}
    stale = asyncio.run(scenario(old))
    assert (stale.refreshing, started) == (True, ['library_metadata_report'])
    assert stale.computed_at == old['computed_at']
    missing = asyncio.run(scenario(None))
    assert (missing.refreshing, missing.cameras, missing.computed_at) == (True, [], None)
    assert started == ['library_metadata_report'] * 2


def _stored(at: dt.datetime) -> dict[str, Any]:
    rows, _u, _r = report.fold([_group('SN-004821', 'exif_original', 60, 5)], [])
    return {
        **_report_of(rows).model_dump(mode='json'),
        'computed_at': at.isoformat(timespec='seconds'),
    }
