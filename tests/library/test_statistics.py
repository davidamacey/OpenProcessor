"""The library statistics: the figures equal the counts written in the test, a refresh while one runs answers
the running job, and a request never counts (the offline half; the database half is pending the wave run)."""

from __future__ import annotations

import datetime as dt
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest
from db._library_people_seed import PeopleWorld, new_people_world

from src.config.storage import SOURCE_ROOT_NAME
from src.core.exceptions import RequestRejectedError
from src.db.repos import library_statistics as repo
from src.db.repos.photo_state import store_photo_states
from src.domain.storage_keys import make_key
from src.domain.tallies import UNDATED_BUCKET
from src.services.library import statistics
from src.services.rejections import rejection


sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'db'))
from _library_media_trash_seed import trash_photos


PROJECT = uuid.UUID('3b1f0c52-7a4e-4f3b-9d0a-2c6e8a1b5d44')


def test_photos_per_year_sum_the_months_and_leave_the_no_date_bucket_out() -> None:
    months = [
        (dt.date(2019, 1, 1), 3),
        (dt.date(2019, 7, 1), 4),
        (dt.date(2021, 2, 1), 5),
        (UNDATED_BUCKET, 9),
        (dt.date(2020, 5, 1), 0),
    ]
    assert statistics.years_of(months) == {'2019': 7, '2021': 5}


class _Tx:
    def __init__(self, *_: Any) -> None: ...

    async def __aenter__(self) -> None: ...

    async def __aexit__(self, *_: object) -> None: ...


@pytest.mark.asyncio
async def test_before_the_first_run_every_figure_is_zero_and_the_time_is_null(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def none(*_: Any) -> None:
        return None

    monkeypatch.setattr(statistics, 'project_tx', _Tx)
    monkeypatch.setattr(repo, 'read_snapshot', none)
    served = await statistics.get_statistics(None, PROJECT)  # type: ignore[arg-type]
    assert served.computed_at is None
    assert (served.n_photos, served.n_videos, served.days, served.photos_by_year) == (0, 0, [], {})
    assert served.sentence == statistics.NOT_YET


@pytest.mark.asyncio
async def test_a_snapshot_is_served_with_its_time_and_its_figures(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    body = {
        'n_photos': 7, 'n_videos': 2, 'n_live_photos': 1, 'n_raw_pairs': 3,
        'bytes_uploaded': 100, 'bytes_on_folders': 200, 'bytes_videos': 50,
        'photos_by_year': {'2020': 7}, 'days': [{'day': '2026-11-27', 'photos': 4}],
    }  # fmt: skip
    at = dt.datetime(2026, 11, 28, 4, 15, tzinfo=dt.UTC)

    async def read(*_: Any) -> repo.Snapshot:
        return repo.Snapshot(at, body)

    async def months(*_: Any) -> list[tuple[dt.date, int]]:
        return [(dt.date(2020, 3, 1), 7)]

    async def no_videos(*_: Any) -> int:
        return 0

    monkeypatch.setattr(statistics, 'project_tx', _Tx)
    monkeypatch.setattr(repo, 'read_snapshot', read)
    monkeypatch.setattr(repo, 'shown_photos_per_month', months)
    monkeypatch.setattr(repo, 'shown_video_count', no_videos)
    served = await statistics.get_statistics(None, PROJECT)  # type: ignore[arg-type]
    assert served.computed_at == '2026-11-28T04:15:00Z'
    assert served.model_dump(exclude={'computed_at', 'sentence'}) == {
        **body,
        'days': [{'day': '2026-11-27', 'photos': 4}],
    }
    assert served.sentence == 'Computed on 2026-11-28.'


@pytest.mark.asyncio
async def test_a_refresh_while_one_runs_answers_the_running_job(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def busy(*_: Any, **__: Any) -> None:
        raise RequestRejectedError(
            409, {'error': 'job_busy', 'message': 'busy', 'active_job_id': 'running-job-id'}
        )

    monkeypatch.setattr(statistics, 'start_job', busy)
    ref = await statistics.start_refresh(None, PROJECT)  # type: ignore[arg-type]
    assert (ref.id, ref.kind) == ('running-job-id', 'library_statistics')


@pytest.mark.asyncio
async def test_any_other_refusal_of_the_start_stands(monkeypatch: pytest.MonkeyPatch) -> None:
    async def refused(*_: Any, **__: Any) -> None:
        raise rejection(422, 'validation_failed', 'no')

    monkeypatch.setattr(statistics, 'start_job', refused)
    with pytest.raises(RequestRejectedError):
        await statistics.start_refresh(None, PROJECT)  # type: ignore[arg-type]


def test_the_statistics_route_only_reads_the_snapshot() -> None:
    import inspect

    from src.routers.curation import library_running

    source = inspect.getsource(library_running)
    assert 'compute(' not in source
    assert 'src.db.repos' not in source


@pytest.mark.asyncio
async def test_the_days_are_the_librarys_days_not_the_servers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The heatmap groups photos added by the library's own day (the setting ``time_zone``), as the
    memories and the calendar do, so a photo added at 23:30 local is that day's."""
    from src.services.library import settings

    seen: dict[str, Any] = {}

    async def values(_session: Any, _project: Any) -> settings.LibraryValues:
        return settings.values_of({'time_zone': 'America/Los_Angeles'})

    async def months(*_a: Any) -> list[Any]:
        return []

    async def zero(*_a: Any) -> Any:
        return type(
            'Z', (), {'uploaded': 0, 'folders': 0, 'live': 0, 'raw_pairs': 0, 'n': 0, 'bytes': 0}
        )()

    async def zero_count(*_a: Any) -> int:
        return 0

    async def days(_session: Any, _project: Any, now: Any, time_zone: Any) -> list[Any]:
        seen['zone'] = time_zone
        return []

    monkeypatch.setattr(settings, 'read_values', values)
    monkeypatch.setattr(repo, 'shown_photos_per_month', months)
    monkeypatch.setattr(repo, 'photo_bytes', zero)
    monkeypatch.setattr(repo, 'file_roles', zero)
    monkeypatch.setattr(repo, 'video_totals', zero)
    monkeypatch.setattr(repo, 'shown_video_count', zero_count)
    monkeypatch.setattr(repo, 'added_per_day', days)
    await statistics.compute(None, PROJECT)  # type: ignore[arg-type]
    assert seen['zone'] == 'America/Los_Angeles'


def test_a_folder_original_key_is_counted_as_on_the_folders_and_an_upload_is_not() -> None:
    folder = make_key('source', SOURCE_ROOT_NAME, 'trips', 'c.jpg')
    alias = make_key('source', 'nas', 'e.jpg')
    assert folder.startswith(repo.FOLDER_PREFIX)
    assert alias.startswith(repo.FOLDER_PREFIX)
    assert not 'store/projects/1/originals/ab/x'.startswith(repo.FOLDER_PREFIX)


def test_the_day_statement_takes_the_zone_as_a_value() -> None:
    sql = repo.ADDED_DAYS_SQL.text
    assert 'AT TIME ZONE :zone' in sql
    assert "'UTC'" not in sql


# --- the database half: pending the wave run -------------------------------------------------------


@pytest.fixture
def w(pg, bound_async_engine) -> PeopleWorld:
    return new_people_world(pg)


@pytest.mark.db
def test_the_job_counts_equal_the_counts_written_here(w: PeopleWorld) -> None:
    keys = [w.photo(n) for n in range(1, 6)]
    for key, (storage, size) in zip(
        keys,
        [('store/projects/1/originals/a', 100), ('store/projects/1/originals/b', 200),
         ('source/source_root/trips/c.jpg', 400), ('source/source_root/trips/d.jpg', 800), ('source/nas/e.jpg', 1600)],
        strict=True,
    ):  # fmt: skip
        w.sql(
            'UPDATE photos SET storage_key = %s, size_bytes = %s WHERE photo_key = %s',
            storage,
            size,
            key,
        )
    w.sql(
        "UPDATE photos SET created_at = now() - interval '800 days' WHERE photo_key = %s", keys[4]
    )
    for role, key in (('motion', keys[0]), ('motion', keys[1]), ('raw', keys[2])):
        w.sql(
            'INSERT INTO photo_files (photo_key, project_id, role, storage_key, size_bytes) '
            'VALUES (%s, %s, %s, %s, 1)',
            key, w.project, role, f'x/{role}/{key}',
        )  # fmt: skip
    # a video is a photo of the video kind: the trash is its photo's, the timeline tally counts it as a photo
    for n, (size, trashed) in enumerate([(1000, False), (2000, False), (4000, True)]):
        key = w.photo(6 + n)
        w.sql(
            "UPDATE photos SET media_kind = 'video', storage_key = %s, size_bytes = %s "
            'WHERE photo_key = %s',
            f'source/nas/v{n}.mp4', size, key,
        )  # fmt: skip
        w.sql("UPDATE photo_state SET media_kind = 'video' WHERE photo_key = %s", key)
        w.sql(
            'INSERT INTO library_videos (project_id, photo_key, content_key, path, size_bytes) '
            'VALUES (%s, %s, %s, %s, %s)',
            w.project, key, f'v{n}', f'v{n}.mp4', size,
        )  # fmt: skip
        if trashed:
            trash_photos(w.project, [key])
    w.run(lambda s: store_photo_states(s, w.project, keys))

    async def count(session: Any) -> dict[str, Any]:
        return await statistics.compute(session, w.project)

    body = w.run(count)
    assert body['n_photos'] == 5
    assert (body['n_videos'], body['bytes_videos']) == (2, 3000)
    assert (body['n_live_photos'], body['n_raw_pairs']) == (2, 1)
    assert (body['bytes_uploaded'], body['bytes_on_folders']) == (300, 2800)
    assert (
        sum(d['photos'] for d in body['days']) == 4
    )  # the photo added 800 days ago is outside the 365
    assert body['days'][-1]['day'] == dt.datetime.now(dt.UTC).date().isoformat()


@pytest.mark.db
def test_the_job_replaces_the_snapshot_and_a_read_returns_it(w: PeopleWorld) -> None:
    async def twice(session: Any) -> None:
        await repo.write_snapshot(session, w.project, {'n_photos': 1})
        await repo.write_snapshot(session, w.project, {'n_photos': 2})

    w.run(twice)

    async def read(session: Any) -> Any:
        return await repo.read_snapshot(session, w.project)

    snapshot = w.run(read)
    assert snapshot.body == {'n_photos': 2}
    assert (
        w.sql('SELECT count(*) FROM library_statistics WHERE project_id = %s', w.project)[0][0] == 1
    )


@pytest.mark.db
def test_a_photo_added_late_in_the_evening_counts_on_the_librarys_own_day(w: PeopleWorld) -> None:
    key = w.photo(1)
    w.sql("UPDATE photos SET created_at = '2026-11-20 03:30:00+00' WHERE photo_key = %s", key)

    assert [
        d
        for d, _n in w.run(
            lambda s: repo.added_per_day(
                s, w.project, dt.datetime(2026, 11, 21, tzinfo=dt.UTC), None
            )
        )
    ] == [dt.date(2026, 11, 20)]
    assert [
        d
        for d, _n in w.run(
            lambda s: repo.added_per_day(
                s, w.project, dt.datetime(2026, 11, 21, tzinfo=dt.UTC), 'America/Los_Angeles'
            )
        )
    ] == [dt.date(2026, 11, 19)]


@pytest.mark.asyncio
async def test_the_photo_count_and_the_years_are_read_live_from_the_sidebars_tallies(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A stale nightly snapshot (3,608 photos, two years) must not show beside a sidebar that says 5,288:
    the count and the year chart come from the timeline tallies at each request."""
    body = {
        'n_photos': 3608, 'n_videos': 0, 'n_live_photos': 0, 'n_raw_pairs': 0,
        'bytes_uploaded': 0, 'bytes_on_folders': 0, 'bytes_videos': 0,
        'photos_by_year': {'2019': 1803, '2020': 1805}, 'days': [],
    }  # fmt: skip

    async def read(*_: Any) -> repo.Snapshot:
        return repo.Snapshot(dt.datetime(2026, 12, 4, 11, 15, tzinfo=dt.UTC), body)

    async def months(*_: Any) -> list[tuple[dt.date, int]]:
        return [
            (dt.date(2019, 5, 1), 1803),
            (dt.date(2020, 5, 1), 1805),
            (dt.date(2023, 1, 1), 1680),
        ]

    async def no_videos(*_: Any) -> int:
        return 0

    monkeypatch.setattr(statistics, 'project_tx', _Tx)
    monkeypatch.setattr(repo, 'read_snapshot', read)
    monkeypatch.setattr(repo, 'shown_photos_per_month', months)
    monkeypatch.setattr(repo, 'shown_video_count', no_videos)
    served = await statistics.get_statistics(None, PROJECT)  # type: ignore[arg-type]
    assert served.n_photos == 5288
    assert served.photos_by_year == {'2019': 1803, '2020': 1805, '2023': 1680}


def test_the_statistics_and_the_sidebar_read_the_same_tally_and_visibility() -> None:
    from src.db.repos import library_photo_reads as reads

    assert 'sum_timeline_now' in str(reads.SHOWN_SQL)
    assert 'sum_timeline_now' in repo.summary_buckets_sql('vis')
    assert repo.SHOWN == reads.SHOWN
