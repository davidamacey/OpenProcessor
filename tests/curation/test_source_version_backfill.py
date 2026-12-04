"""The source-version step of source_backfill: each folder photo gets the version its ingest-queue row holds."""

from __future__ import annotations

import datetime as dt
import uuid
from dataclasses import replace
from typing import Any

import pytest

from curation.capture_backfill_fakes import BackfillCtx, bind_backfill
from src.db.repos.library_files import StoredAtKey
from src.db.repos.photo_refresh import IngestedFile
from src.services.source_backfill import job, source_version
from src.services.source_backfill.source_version import plan_versions, split_file_key
from src.tasks.runtime.context import JobResult


SEP = '\x1f'
SOURCE = uuid.UUID(int=1)
T0 = dt.datetime(2026, 12, 1, tzinfo=dt.UTC)


def _file(
    path: str, version: str, image: int, minutes: int = 0, source: uuid.UUID = SOURCE
) -> IngestedFile:
    return IngestedFile(
        source, f'{path}{SEP}{version}', f'{image:032x}', T0 + dt.timedelta(minutes=minutes)
    )


def _stored(photo_key: int, image: int, version: str | None = None) -> StoredAtKey:
    return StoredAtKey(photo_key, f'{image:032x}', None, version, 'present', 'photo', 4, 3, 1, T0)


KEYS = {'/lib/a.jpg': 'source/lib/a.jpg', '/lib/b.jpg': 'source/lib/b.jpg'}


@pytest.mark.parametrize(
    ('queue_key', 'expected'),
    [
        (f'/lib/a.jpg{SEP}17:42', ('/lib/a.jpg', '17:42')),
        ('/lib/a.jpg', None),  # an S3 object reference or a key with no version part
        (f'/lib/a.jpg{SEP}', None),
        (f'/lib/a.jpg{SEP}17', None),
        (f'/lib/a.jpg{SEP}x:42', None),
        (f'/lib/a.jpg{SEP}17:42:1', None),
        (f'{SEP}17:42', None),
    ],
)
def test_the_queue_key_is_a_path_and_an_mtime_size_version(queue_key: str, expected: Any) -> None:
    assert split_file_key(queue_key) == expected


def test_a_photo_takes_the_version_of_the_row_that_names_its_path_and_its_image() -> None:
    files = [_file('/lib/a.jpg', '5:10', 1)]

    rows, unmatched = plan_versions(files, KEYS, {'source/lib/a.jpg': [_stored(7, 1)]})

    assert (rows, unmatched) == ([(7, '5:10')], 0)


def test_a_copy_of_the_same_bytes_at_another_path_donates_nothing() -> None:
    files = [
        _file('/lib/b.jpg', '5:10', 1)
    ]  # b.jpg made no photo of its own: it repeated a.jpg's bytes
    stored = {'source/lib/a.jpg': [_stored(7, 1)], 'source/lib/b.jpg': []}

    assert plan_versions(files, KEYS, stored) == ([], 1)


def test_a_row_of_an_older_photo_at_the_path_is_not_the_present_photos_version() -> None:
    old, new = _file('/lib/a.jpg', '5:10', 1), _file('/lib/a.jpg', '9:12', 2)
    stored = {'source/lib/a.jpg': [_stored(7, 1), _stored(8, 2)]}

    rows, unmatched = plan_versions([old, new], KEYS, stored)

    assert (rows, unmatched) == ([(7, '5:10'), (8, '9:12')], 0)


def test_a_photo_that_has_a_version_keeps_it() -> None:
    files = [_file('/lib/a.jpg', '5:10', 1)]

    assert plan_versions(files, KEYS, {'source/lib/a.jpg': [_stored(7, 1, '1:1')]}) == ([], 1)


def test_of_two_rows_of_one_photo_the_latest_updated_wins() -> None:
    files = [
        _file('/lib/a.jpg', '5:10', 1, minutes=2),
        _file('/lib/a.jpg', '3:10', 1, minutes=9),
        _file('/lib/a.jpg', '4:10', 1, minutes=1),
    ]

    rows, unmatched = plan_versions(files, KEYS, {'source/lib/a.jpg': [_stored(7, 1)]})

    assert (rows, unmatched) == ([(7, '3:10')], 0)


def test_a_path_the_library_does_not_serve_and_a_malformed_key_are_unmatched() -> None:
    files = [
        _file('/elsewhere/c.jpg', '5:10', 3),
        IngestedFile(SOURCE, 'https://bucket/key#etag=1', f'{4:032x}', T0),
    ]

    assert plan_versions(files, KEYS, {}) == ([], 2)


class _Queue:
    """The ingest queue's folder rows and the photos' versions, kept in memory; the statements themselves are
    ``tests/db/test_photo_refresh_plans.py``."""

    def __init__(self, count: int) -> None:
        self.files = sorted(
            (_file(f'/lib/{n:04d}.jpg', f'{n}:9', n + 1) for n in range(count)),
            key=lambda f: (f.source_id, f.file_key),
        )
        self.photos = {f'source/lib/{n:04d}.jpg': _stored(n + 1, n + 1) for n in range(count)}
        self.after: list[tuple[uuid.UUID, str]] = []
        self.writes: list[tuple[list[tuple[int, str]], bool]] = []

    async def folder_files_page(
        self, _s: Any, _p: Any, after: tuple[uuid.UUID, str], limit: int
    ) -> list[IngestedFile]:
        self.after.append(after)
        return [f for f in self.files if (f.source_id, f.file_key) > after][:limit]

    async def stored_at_keys(
        self, _s: Any, _p: Any, keys: list[str]
    ) -> dict[str, list[StoredAtKey]]:
        return {k: [self.photos[k]] for k in keys if k in self.photos}

    async def set_source_versions(
        self, _s: Any, _p: Any, rows: list[tuple[int, str]], *, only_unset: bool = False
    ) -> int:
        self.writes.append((list(rows), only_unset))
        by_key = {v.photo_key: k for k, v in self.photos.items()}
        written = 0
        for photo_key, version in rows:
            key = by_key[photo_key]
            if not only_unset or self.photos[key].source_version is None:
                self.photos[key] = replace(self.photos[key], source_version=version)
                written += 1
        return written

    def install(self, monkeypatch: pytest.MonkeyPatch) -> None:
        monkeypatch.setattr(source_version, 'folder_files_page', self.folder_files_page)
        monkeypatch.setattr(source_version, 'stored_at_keys', self.stored_at_keys)
        monkeypatch.setattr(source_version, 'set_source_versions', self.set_source_versions)
        monkeypatch.setattr(
            source_version,
            'storage_keys_of',
            lambda paths: {p: f'source{p}' for p in paths},
        )


@pytest.mark.asyncio
async def test_the_step_walks_the_queue_in_pages_and_a_rerun_writes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bind_backfill(monkeypatch, 'store')
    queue = _Queue(source_version.PAGE + 1)
    queue.install(monkeypatch)
    ctx = BackfillCtx(['source_version'])

    first = await job.run(ctx)

    assert isinstance(first, JobResult)
    assert first.result is not None
    assert first.result['source_version_scanned'] == source_version.PAGE + 1
    assert first.result['source_version_written'] == source_version.PAGE + 1
    assert all(only_unset for _rows, only_unset in queue.writes), (
        'a version an ingest wrote is never overwritten'
    )
    assert all(p.source_version is not None for p in queue.photos.values())
    assert queue.after[0] == source_version.START
    assert ctx.checkpoints[0]['version_file'] == queue.files[source_version.PAGE - 1].file_key
    assert ctx.open == 0, 'no transaction is open between the pages'

    second = await job.run(BackfillCtx(['source_version']))

    assert isinstance(second, JobResult)
    assert second.result is not None
    assert second.result['source_version_written'] == 0
    assert second.result['source_version_unmatched'] == source_version.PAGE + 1


@pytest.mark.asyncio
async def test_a_resumed_delivery_continues_after_the_checkpointed_row(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bind_backfill(monkeypatch, 'store')
    queue = _Queue(3)
    queue.install(monkeypatch)
    saved = {
        'version_source': str(SOURCE),
        'version_file': queue.files[0].file_key,
        'versions': {'scanned': 1, 'written': 1, 'unmatched': 0},
    }

    result = await job.run(BackfillCtx(['source_version'], resume_from=saved))

    assert isinstance(result, JobResult)
    assert result.result is not None
    assert queue.after[0] == (SOURCE, queue.files[0].file_key)
    assert [photo_key for rows, _ in queue.writes for photo_key, _v in rows] == [2, 3]
    assert (result.result['source_version_scanned'], result.result['source_version_written']) == (
        3,
        3,
    ), 'the counts of the first delivery carry over'


@pytest.mark.asyncio
async def test_the_default_run_includes_the_step_and_an_unknown_step_is_refused() -> None:
    assert job.STEPS == ('capture', 'location_purge', 'source_version')
    with pytest.raises(job.UnknownStepError):
        await job.run(BackfillCtx(['version']))
