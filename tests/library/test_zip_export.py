"""The zip export: the words and the policy cap, the writer, the job with a fake front and a folder store,
the expiry, and the status of a zip.

The database half (the statements and their plans) is pending the wave run: see ``tests/db/test_library9_plans.py``
(``test_zx_the_zip_reads_take_their_photos_by_primary_key``). The tags the front removes are read back with
ExifTool in ``engine/crates/op_media/tests/location_real.rs`` (``-G1``, a file that carries every group).
"""

from __future__ import annotations

import contextlib
import datetime as dt
import hashlib
import os
import uuid
import zipfile
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, cast

import pytest

from src.core.exceptions import RequestRejectedError
from src.domain import export_words as words
from src.domain.wire_ids import to_wire
from src.schemas.curation.library_organise import LibrarySelection
from src.schemas.curation.library_tidy import ZipExportRequest
from src.services.library import zip_export, zip_job, zip_tags
from src.services.library.zip_writer import UniqueNames, ZipWriter, entry_name
from tests._fake_args import fake_job_context, fake_session
from tests.library._zip_world import (
    PROJECT_KEY,
    SOURCE_BYTES,
    Ctx,
    Store,
    build_world,
    manifest_of,
    read_zip,
    res,
)


if TYPE_CHECKING:
    from pathlib import Path

    from src.clients.storage.roots import RootedStore


# --- the words and the policy cap ---------------------------------------------------------------


@pytest.mark.parametrize(
    ('policy', 'allowed'),
    [
        ('store', ('keep', 'coarse', 'drop', 'strip')),
        ('store_coarse', ('coarse', 'drop', 'strip')),
        ('drop', ('drop', 'strip')),
    ],
)
def test_a_choice_is_never_more_than_the_policy_keeps(
    policy: str, allowed: tuple[str, ...]
) -> None:
    assert words.allowed_values(policy) == allowed
    served = {c.value: c for c in zip_export.choices_for(policy)}
    assert [v for v, c in served.items() if c.allowed] == list(allowed)
    for value, choice in served.items():
        assert (choice.reason is None) == (value in allowed)


def test_an_unknown_policy_is_refused_not_guessed() -> None:
    with pytest.raises(ValueError, match='unknown location policy'):
        words.allowed_values('store_everything')


def test_sizes_are_decimal() -> None:
    assert words.size_words(950) == '950 B'
    assert words.size_words(504_000_000) == '504 MB'
    assert words.size_words(1_500) == '1.5 KB'
    assert words.size_words(words.ZIP_MAX_BYTES) == '100 GB'


def test_a_selection_over_the_cap_is_refused_with_its_counts() -> None:
    counted = words.too_many_sentence(25_000, 300_000_000_000, capped=False)
    assert '25,000 photos and 300 GB' in counted
    assert '20,000 photos and 100 GB' in counted
    assert 'more than 20,000 photos' in words.too_many_sentence(20_001, 0, capped=True)


def test_the_over_limit_test_counts_photos_and_bytes() -> None:
    def measured(n: int, size: int, capped: bool = False) -> zip_export.Measured:
        return zip_export.Measured(frozenset(), n, size, capped)

    assert measured(20_000, words.ZIP_MAX_BYTES).refusal is None
    assert measured(20_001, 0).refusal is not None
    assert measured(10, words.ZIP_MAX_BYTES + 1).refusal is not None
    assert measured(20_001, 0, capped=True).refusal is not None


# --- the writer ----------------------------------------------------------------------------------


def test_names_never_collide_and_never_leave_the_folder() -> None:
    names = UniqueNames(['manifest.json'])
    assert [names.take(n) for n in ('a.jpg', 'a.jpg', 'A.JPG', 'b.jpg')] == [
        'a.jpg',
        'a (2).jpg',
        'A (3).JPG',
        'b.jpg',
    ]
    assert names.take('manifest.json') == 'manifest (2).json'
    assert entry_name('../../etc/passwd') == 'passwd'
    assert entry_name('C:\\x\\y.jpg') == 'y.jpg'
    assert entry_name('') == 'photo'


def test_every_entry_is_stored_and_its_bytes_are_the_originals(tmp_path: Path) -> None:
    path = tmp_path / 'z.zip'
    writer = ZipWriter(path)
    blob = os.urandom(3_000_000)
    src = tmp_path / 'blob'
    src.write_bytes(blob)
    with src.open('rb') as f:
        assert writer.add_stream('blob.jpg', f, len(blob)) == len(blob)
    writer.add_bytes('manifest.json', b'{}')
    writer.close()
    with zipfile.ZipFile(path) as z:
        assert {i.compress_type for i in z.infolist()} == {zipfile.ZIP_STORED}
        assert hashlib.sha256(z.read('blob.jpg')).digest() == hashlib.sha256(blob).digest()
        assert z.testzip() is None


# --- the job, with a fake front and a folder store ---------------------------------------------


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    return build_world(tmp_path, monkeypatch)


@pytest.mark.asyncio
async def test_a_library_zip_result_holds_no_photo_keys_only_a_shares_does(
    world: SimpleNamespace,
) -> None:
    result = await zip_job.run_zip_job(
        fake_job_context(Ctx({'location': 'keep', 'sidecars': False}))
    )
    assert 'photo_keys' not in res(result)
    assert res(result)['n_photos'] == 3


@pytest.mark.asyncio
async def test_keep_packs_the_originals_byte_for_byte_in_capture_order(
    world: SimpleNamespace,
) -> None:
    before = {k: hashlib.sha256(v).digest() for k, v in SOURCE_BYTES.items()}
    ctx = Ctx({'location': 'keep', 'sidecars': False})
    result = await zip_job.run_zip_job(fake_job_context(ctx))
    z = read_zip(world, result)
    assert [i.filename for i in z.infolist()] == [
        'IMG_1.jpg',
        'IMG_1 (2).jpg',
        'IMG_3.jpg',
        'manifest.json',
    ]
    assert z.read('IMG_1.jpg') == SOURCE_BYTES[2]  # photo 2 was first in the order
    assert z.read('IMG_1 (2).jpg') == SOURCE_BYTES[1]
    assert {i.compress_type for i in z.infolist()} == {zipfile.ZIP_STORED}
    assert res(result)['n_photos'] == 3
    assert not result.with_errors
    assert world.front.copies == []
    for key, digest in before.items():  # the originals are as they were
        stored = world.store.open_read(world.files[key].storage_key).read()
        assert hashlib.sha256(stored).digest() == digest
    assert ctx.progress_calls[-1][:2] == (3, 3)


@pytest.mark.asyncio
@pytest.mark.parametrize('choice', ['coarse', 'drop'])
async def test_a_rewritten_zip_holds_the_copies_and_never_the_original_bytes(
    world: SimpleNamespace, choice: str
) -> None:
    ctx = Ctx({'location': choice, 'sidecars': False})
    result = await zip_job.run_zip_job(fake_job_context(ctx))
    z = read_zip(world, result)
    for info in z.infolist():
        if info.filename != 'manifest.json':
            data = z.read(info.filename)
            assert data.startswith(f'{choice}:'.encode())
            assert all(original not in data for original in SOURCE_BYTES.values())
    assert sorted(world.front.copies) == sorted(f.storage_key for f in world.files.values())
    assert world.store.list_prefix(f'store/projects/{PROJECT_KEY}/derived/exports') == [
        f'store/projects/{PROJECT_KEY}/derived/exports/library_zip/{ctx.job_id}.zip'
    ]


@pytest.mark.asyncio
async def test_a_photo_whose_copy_failed_is_left_out_and_named_never_packed_unchanged(
    world: SimpleNamespace, caplog: pytest.LogCaptureFixture
) -> None:
    world.front.fail = {world.files[1].storage_key}
    ctx = Ctx({'location': 'drop', 'sidecars': False})
    result = await zip_job.run_zip_job(fake_job_context(ctx))
    z = read_zip(world, result)
    assert result.with_errors
    assert res(result)['left_out'] == 1
    assert sorted(i.filename for i in z.infolist()) == ['IMG_1.jpg', 'IMG_3.jpg', 'manifest.json']
    assert all(SOURCE_BYTES[1] not in z.read(n) for n in z.namelist())
    left = manifest_of(z)['left_out']
    assert left == [
        {'image_id': to_wire(world.files[1].image_id), 'reason': 'location_not_rewritten'}
    ]
    assert 'failed: unavailable' in caplog.text  # the front's own reason reaches the log


@pytest.mark.asyncio
async def test_sidecars_sit_beside_their_photos_and_the_manifest_names_them(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.db.repos.library_sidecars import SidecarRow

    async def rows(_session: Any, keys: Any) -> list[SidecarRow]:
        return [
            SidecarRow(k, world.files[k].storage_key, None, None, None, None, None, f'T{k}', None)
            for k in keys
        ]

    async def paths(*_a: Any) -> dict[int, list[str]]:
        return {}

    monkeypatch.setattr(zip_tags.sidecar_repo, 'sidecar_rows', rows)
    monkeypatch.setattr(zip_tags.metadata_repo, 'keyword_paths', paths)
    ctx = Ctx({'location': 'keep', 'sidecars': True})
    result = await zip_job.run_zip_job(fake_job_context(ctx))
    z = read_zip(world, result)
    assert sorted(z.namelist()) == sorted(
        [
            'IMG_1.jpg',
            'IMG_1.jpg.xmp',
            'IMG_1 (2).jpg',
            'IMG_1 (2).jpg.xmp',
            'IMG_3.jpg',
            'IMG_3.jpg.xmp',
            'manifest.json',
        ]
    )
    assert {f['sidecar'] for f in manifest_of(z)['files']} == {
        'IMG_1.jpg.xmp',
        'IMG_1 (2).jpg.xmp',
        'IMG_3.jpg.xmp',
    }
    assert (
        world.store.list_prefix(f'store/projects/{PROJECT_KEY}/derived/exports/library_zip_work')
        == []
    )


@pytest.mark.asyncio
async def test_the_job_refuses_a_choice_the_policy_no_longer_allows(world: SimpleNamespace) -> None:
    world.policy = 'store_coarse'
    with pytest.raises(zip_job.ZipRefusedError):
        await zip_job.run_zip_job(fake_job_context(Ctx({'location': 'keep', 'sidecars': False})))
    assert world.store.list_prefix(f'store/projects/{PROJECT_KEY}') == [
        f'store/projects/{PROJECT_KEY}/originals/ab/{k:064x}' for k in SOURCE_BYTES
    ]


@pytest.mark.asyncio
async def test_a_cancel_stops_between_slices_and_leaves_no_file(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(words, 'ZIP_PROGRESS_EVERY', 1)
    ctx = Ctx({'location': 'keep', 'sidecars': False})
    ctx.cancel_after = 1
    result = await zip_job.run_zip_job(fake_job_context(ctx))
    assert res(result)['cancelled'] is True
    assert not any(
        'library_zip' in k for k in world.store.list_prefix(f'store/projects/{PROJECT_KEY}')
    )


@pytest.mark.asyncio
async def test_a_writer_that_cannot_close_leaves_the_original_failure_and_no_file(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    def broken_close(_self: object) -> None:
        raise zipfile.BadZipFile('central directory unreadable')

    monkeypatch.setattr(zip_job.ZipWriter, 'close', broken_close)
    ctx = Ctx({'location': 'keep', 'sidecars': False})
    with pytest.raises(zipfile.BadZipFile):
        await zip_job.run_zip_job(fake_job_context(ctx))
    assert not any(
        'library_zip' in k for k in world.store.list_prefix(f'store/projects/{PROJECT_KEY}')
    )


# --- the requests ----------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_a_choice_the_policy_does_not_allow_is_refused_before_anything_starts(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def policy(*, fresh: bool = False) -> tuple[str, int]:
        return 'drop', 1

    async def never(*_a: Any, **_k: Any) -> Any:
        raise AssertionError('nothing may start')

    monkeypatch.setattr(zip_export, 'read_location_policy', policy)
    monkeypatch.setattr(zip_export, 'start_job', never)
    body = ZipExportRequest(
        parts=[LibrarySelection(image_ids=[str(uuid.uuid4())])], location='keep'
    )
    with pytest.raises(RequestRejectedError) as refused:
        await zip_export.start_zip(fake_session(object()), uuid.uuid4(), body)
    assert refused.value.status_code == 422
    assert refused.value.detail['error'] == 'zip_location_not_allowed'


# --- the status and the expiry -----------------------------------------------------------------------


NOW = dt.datetime(2026, 11, 28, 12, 0, tzinfo=dt.UTC)


def _row(status: str, *, finished_hours_ago: float | None, key: str | None) -> Any:
    finished = None if finished_hours_ago is None else NOW - dt.timedelta(hours=finished_hours_ago)
    return SimpleNamespace(
        id=uuid.uuid4(),
        kind='library_zip',
        status=status,
        params={'n_photos': 3, 'location': 'drop', 'sidecars': True},
        progress={'done': 1},
        result=None
        if key is None
        else {'key': key, 'size_bytes': 77, 'n_photos': 3, 'left_out': 0},
        created_at=NOW - dt.timedelta(hours=1),
        finished_at=finished,
    )


@pytest.fixture
def status_world(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    world = SimpleNamespace(row=None, present=True, policy='store')

    async def job(*_a: Any) -> Any:
        return world.row

    async def policy(*_a: Any) -> str:
        return world.policy

    @contextlib.asynccontextmanager
    async def tx(*_a: Any) -> Any:
        yield

    monkeypatch.setattr(zip_export, '_job', job)
    monkeypatch.setattr(zip_export, 'project_tx', tx)
    monkeypatch.setattr(zip_export.settings_repo, 'location_policy_in', policy)
    monkeypatch.setattr(zip_export, '_file_present', lambda _key: world.present)
    monkeypatch.setattr(
        zip_export, 'current_project', lambda: SimpleNamespace(record=SimpleNamespace(slug='home'))
    )
    return world


@pytest.mark.asyncio
async def test_a_finished_zip_serves_its_size_expiry_and_link(
    status_world: SimpleNamespace,
) -> None:
    status_world.row = _row('completed', finished_hours_ago=2, key='store/k.zip')
    got = await zip_export.read_export(fake_session(object()), uuid.uuid4(), 'x', now=NOW)
    assert (got.state, got.size_bytes, got.progress_photos) == ('completed', 77, 3)
    assert got.expires_at == '2026-12-01T10:00:00Z'  # finished 10:00 on the 28th, plus 72 hours
    assert got.file_url == f'/curation/projects/home/library/exports/{status_world.row.id}/file'
    assert got.export_id == str(status_world.row.id)
    assert got.sentence == 'The zip is ready (77 B). It is kept for 72 hours.'
    file = await zip_export.export_file(fake_session(object()), uuid.uuid4(), 'x', now=NOW)
    assert file.key == 'store/k.zip'
    assert 'attachment' in file.headers['content-disposition']


@pytest.mark.asyncio
@pytest.mark.parametrize(('age', 'present'), [(73, True), (2, False)])
async def test_a_zip_past_its_72_hours_or_removed_is_expired_and_its_route_answers_410(
    status_world: SimpleNamespace, age: float, present: bool
) -> None:
    status_world.row = _row('completed', finished_hours_ago=age, key='store/k.zip')
    status_world.present = present
    got = await zip_export.read_export(fake_session(object()), uuid.uuid4(), 'x', now=NOW)
    assert (got.state, got.state_label, got.file_url, got.size_bytes) == (
        'expired',
        'Expired',
        None,
        None,
    )
    assert 'Make it again' in got.sentence
    with pytest.raises(RequestRejectedError) as gone:
        await zip_export.export_file(fake_session(object()), uuid.uuid4(), 'x', now=NOW)
    assert gone.value.status_code == 410
    assert gone.value.detail['error'] == 'zip_expired'


@pytest.mark.asyncio
async def test_a_running_zip_serves_its_progress_and_has_no_file_yet(
    status_world: SimpleNamespace,
) -> None:
    status_world.row = _row('running', finished_hours_ago=None, key=None)
    got = await zip_export.read_export(fake_session(object()), uuid.uuid4(), 'x', now=NOW)
    assert (got.state, got.progress_photos, got.file_url, got.expires_at) == (
        'running',
        1,
        None,
        None,
    )
    assert got.sentence == 'Writing 1 of 3 photos.'
    with pytest.raises(RequestRejectedError) as early:
        await zip_export.export_file(fake_session(object()), uuid.uuid4(), 'x', now=NOW)
    assert early.value.status_code == 404


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('choice', 'policy'), [('keep', 'store_coarse'), ('keep', 'drop'), ('coarse', 'drop')]
)
@pytest.mark.parametrize('status', ['completed', 'running'])
async def test_a_zip_with_more_location_than_the_policy_now_allows_answers_410(
    status_world: SimpleNamespace, choice: str, policy: str, status: str
) -> None:
    finished = None if status == 'running' else 2
    status_world.row = _row(
        status, finished_hours_ago=finished, key=None if status == 'running' else 'store/k.zip'
    )
    status_world.row.params['location'] = choice
    status_world.policy = policy
    for call in (zip_export.read_export, zip_export.export_file):
        with pytest.raises(RequestRejectedError) as gone:
            await call(fake_session(object()), uuid.uuid4(), 'x', now=NOW)
        assert gone.value.status_code == 410
        assert gone.value.detail['error'] == 'zip_expired'


@pytest.mark.asyncio
async def test_a_zip_within_the_tightened_policy_is_still_served(
    status_world: SimpleNamespace,
) -> None:
    status_world.row = _row('completed', finished_hours_ago=2, key='store/k.zip')
    status_world.row.params['location'] = 'coarse'
    status_world.policy = 'store_coarse'
    got = await zip_export.export_file(fake_session(object()), uuid.uuid4(), 'x', now=NOW)
    assert got.key == 'store/k.zip'


@pytest.mark.asyncio
async def test_the_files_of_a_librarys_zips_are_removed_through_the_front(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    jobs = [uuid.UUID(int=1)]
    forgotten: list[tuple[int, list[str]]] = []

    class Front:
        async def forget_derived(self, project_key: int, *, paths: list[str]) -> int:
            forgotten.append((project_key, paths))
            return len(paths)

    @contextlib.asynccontextmanager
    async def tx(*_a: Any) -> Any:
        yield

    async def zip_jobs(_s: Any, _p: Any) -> list[uuid.UUID]:
        return jobs

    monkeypatch.setattr(zip_export.repo, 'library_zip_jobs', zip_jobs)
    monkeypatch.setattr(zip_export, 'async_session_factory', lambda: tx)
    monkeypatch.setattr(zip_export, 'project_tx', tx)
    monkeypatch.setattr(zip_export, 'get_photo_path_client', Front)

    assert await zip_export.delete_files(uuid.UUID(int=9), 4) == 2
    assert forgotten == [
        (4, [f'exports/library_zip/{jobs[0]}.zip', f'exports/library_zip/{jobs[0]}.zip.part'])
    ]

    jobs.clear()
    forgotten.clear()
    assert await zip_export.delete_files(uuid.UUID(int=9), 4) == 0
    assert forgotten == []


def test_the_expiry_removes_only_what_is_older_than_72_hours(tmp_path: Path) -> None:
    store = Store(tmp_path)
    old = store.reserve_path(zip_export.zip_key(PROJECT_KEY, 'old'))
    new = store.reserve_path(zip_export.zip_key(PROJECT_KEY, 'new'))
    left = store.reserve_path(f'{zip_export.work_prefix(PROJECT_KEY, "job")}/1.copy')
    other = store.reserve_path(zip_export.zip_key(8, 'old'))
    for path in (old, new, left, other):
        path.write_bytes(b'x')
    now = NOW.timestamp()
    for path, hours in ((old, 73), (new, 71), (left, 100), (other, 100)):
        os.utime(path, (now - hours * 3600, now - hours * 3600))
    assert zip_export.expire_files(PROJECT_KEY, now, store=cast('RootedStore', store)) == 2
    assert not old.exists()
    assert not left.exists()
    assert new.exists()
    assert other.exists()
