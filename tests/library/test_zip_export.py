"""The zip export: the words and the policy cap, the writer, the job with a fake front and a folder store,
the expiry, and the status of a zip.

The database half (the statements and their plans) is pending the wave run: see ``tests/db/test_library9_plans.py``
(``test_zx_the_zip_reads_take_their_photos_by_primary_key``). The tags the front removes are read back with
ExifTool in ``native/op_media/tests/location_real.rs`` (``-G1``, a file that carries every group).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import json
import os
import shutil
import uuid
import zipfile
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from src.clients.photo_path import LocationCopied, SidecarWritten
from src.clients.photo_path_errors import PhotoPathError
from src.core.exceptions import RequestRejectedError
from src.db.repos import library_zip as zip_repo
from src.domain import export_words as words
from src.schemas.curation.library_organise import LibrarySelection
from src.schemas.curation.library_tidy import ZipExportRequest
from src.services.library import zip_export, zip_job
from src.services.library.zip_writer import UniqueNames, ZipWriter, entry_name


if TYPE_CHECKING:
    from pathlib import Path


PROJECT_KEY = 7
SOURCE_BYTES = {1: b'first original bytes', 2: b'second original bytes', 3: b'third original bytes'}


# --- the words and the policy cap ---------------------------------------------------------------


@pytest.mark.parametrize(
    ('policy', 'allowed'),
    [
        ('store', ('keep', 'coarse', 'drop')),
        ('store_coarse', ('coarse', 'drop')),
        ('drop', ('drop',)),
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


class _Store:
    """The few calls of ``RootedStore`` the job makes, on a folder."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def _path(self, key: str) -> Path:
        return self.root / key

    def open_read(self, key: str) -> Any:
        return self._path(key).open('rb')

    def stat(self, key: str) -> SimpleNamespace:
        st = self._path(key).stat()
        return SimpleNamespace(size=st.st_size, mtime=st.st_mtime)

    def reserve_path(self, key: str) -> Path:
        self._path(key).parent.mkdir(parents=True, exist_ok=True)
        return self._path(key)

    def commit(self, part: str, final: str) -> None:
        self._path(part).replace(self._path(final))

    def delete_prefix(self, key: str) -> int:
        target = self._path(key)
        if target.is_dir():
            shutil.rmtree(target)
        elif target.exists():
            target.unlink()
        return 1

    def list_prefix(self, prefix: str) -> list[str]:
        base = self._path(prefix)
        if not base.is_dir():
            return []
        return sorted(
            f'{prefix}/{p.relative_to(base).as_posix()}' for p in base.rglob('*') if p.is_file()
        )

    def exists(self, key: str) -> bool:
        return self._path(key).exists()


class _Front:
    """A front that rewrites a copy as ``<marker>:<original>`` into the store (the real one runs ExifTool)."""

    def __init__(self, store: _Store, fail: set[str] | None = None) -> None:
        self.store, self.fail = store, fail or set()
        self.copies: list[str] = []

    async def location_copy(self, project_key: int, items: Any) -> list[Any]:
        assert project_key == PROJECT_KEY
        out: list[Any] = []
        for i in items:
            if i.key in self.fail:
                out.append(PhotoPathError(i.key, 'failed', 'unavailable'))
                continue
            original = self.store.open_read(i.key).read()
            self.store.reserve_path(i.destination).write_bytes(
                f'{i.location}:'.encode() + original[::-1]
            )
            self.copies.append(i.key)
            out.append(LocationCopied(i.key, i.destination, 1))
        return out

    async def sidecar(self, project_key: int, items: Any) -> list[Any]:
        for i in items:
            self.store.reserve_path(f'store/{i.destination}').write_bytes(
                b'<xmp for ' + i.key.encode() + b'>'
            )
        return [SidecarWritten(i.key, i.destination, 1) for i in items]


class _Ctx:
    def __init__(self, params: dict[str, Any]) -> None:
        self.params, self.job_id = params, uuid.uuid4()
        self.progress_calls: list[tuple[Any, ...]] = []
        self.cancel_after: int | None = None

    def cancelled(self) -> bool:
        return self.cancel_after is not None and len(self.progress_calls) >= self.cancel_after

    @asynccontextmanager
    async def session(self):
        yield object()

    async def progress(self, *args: Any, **_k: Any) -> None:
        self.progress_calls.append(args)


@pytest.fixture
def world(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    store = _Store(tmp_path / 'store')
    files: dict[int, zip_repo.PhotoFile] = {}
    names = {1: 'IMG_1.jpg', 2: 'IMG_1.jpg', 3: 'IMG_3.jpg'}  # 1 and 2 collide
    for key, data in SOURCE_BYTES.items():
        storage_key = f'store/projects/{PROJECT_KEY}/originals/ab/{key:064x}'
        store.reserve_path(storage_key).write_bytes(data)
        files[key] = zip_repo.PhotoFile(key, uuid.uuid4(), storage_key, names[key], len(data))
    front = _Front(store)
    world = SimpleNamespace(store=store, files=files, front=front, policy='store', measured=None)

    async def photo_files(_session: Any, keys: Any) -> dict[int, zip_repo.PhotoFile]:
        return {k: files[k] for k in keys if k in files}

    async def bound_project(_ctx: Any):
        raise AssertionError('not used')

    @asynccontextmanager
    async def bound(_ctx: Any):
        yield uuid.uuid4()

    async def policy(*, fresh: bool = False) -> tuple[str, int]:
        return world.policy, 1

    async def ordered(_ctx: Any, _project: Any) -> list[zip_repo.OrderedPhoto]:
        return [zip_repo.OrderedPhoto(k, files[k].size_bytes) for k in (2, 1, 3)]

    async def record(_session: Any, _project: Any) -> Any:
        return SimpleNamespace(lock_key=PROJECT_KEY)

    async def no_sidecar_rows(_session: Any, keys: Any) -> list[Any]:
        return []

    monkeypatch.setattr(zip_job.repo, 'photo_files', photo_files)
    monkeypatch.setattr(zip_job, 'bound_job_project', bound)
    monkeypatch.setattr(zip_job, 'read_location_policy', policy)
    monkeypatch.setattr(zip_job, '_ordered', ordered)
    monkeypatch.setattr(zip_job, 'get_by_id', record)
    monkeypatch.setattr(zip_job, 'build_rooted_store', lambda _paths: store)
    monkeypatch.setattr(zip_job, 'storage_root_paths', lambda: None)
    monkeypatch.setattr(zip_job, 'get_photo_path_client', lambda: world.front)
    monkeypatch.setattr(zip_job.sidecar_repo, 'sidecar_rows', no_sidecar_rows)
    return world


def _res(result: Any) -> dict[str, Any]:
    assert result.result is not None
    return dict(result.result)


def _read(world: SimpleNamespace, ctx: _Ctx, result: Any) -> zipfile.ZipFile:
    return zipfile.ZipFile(world.store._path(_res(result)['key']))


def _manifest(z: zipfile.ZipFile) -> dict[str, Any]:
    return json.loads(z.read('manifest.json'))


@pytest.mark.asyncio
async def test_keep_packs_the_originals_byte_for_byte_in_capture_order(
    world: SimpleNamespace,
) -> None:
    before = {k: hashlib.sha256(v).digest() for k, v in SOURCE_BYTES.items()}
    ctx = _Ctx({'location': 'keep', 'sidecars': False})
    result = await zip_job.run_zip_job(ctx)  # type: ignore[arg-type]
    z = _read(world, ctx, result)
    assert [i.filename for i in z.infolist()] == [
        'IMG_1.jpg',
        'IMG_1 (2).jpg',
        'IMG_3.jpg',
        'manifest.json',
    ]
    assert z.read('IMG_1.jpg') == SOURCE_BYTES[2]  # photo 2 was first in the order
    assert z.read('IMG_1 (2).jpg') == SOURCE_BYTES[1]
    assert {i.compress_type for i in z.infolist()} == {zipfile.ZIP_STORED}
    assert _res(result)['n_photos'] == 3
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
    ctx = _Ctx({'location': choice, 'sidecars': False})
    result = await zip_job.run_zip_job(ctx)  # type: ignore[arg-type]
    z = _read(world, ctx, result)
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
    world: SimpleNamespace,
) -> None:
    world.front.fail = {world.files[1].storage_key}
    ctx = _Ctx({'location': 'drop', 'sidecars': False})
    result = await zip_job.run_zip_job(ctx)  # type: ignore[arg-type]
    z = _read(world, ctx, result)
    assert result.with_errors
    assert _res(result)['left_out'] == 1
    assert sorted(i.filename for i in z.infolist()) == ['IMG_1.jpg', 'IMG_3.jpg', 'manifest.json']
    assert all(SOURCE_BYTES[1] not in z.read(n) for n in z.namelist())
    left = _manifest(z)['left_out']
    assert left == [{'image_id': str(world.files[1].image_id), 'reason': 'location_not_rewritten'}]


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

    monkeypatch.setattr(zip_job.sidecar_repo, 'sidecar_rows', rows)
    monkeypatch.setattr(zip_job.metadata_repo, 'keyword_paths', paths)
    ctx = _Ctx({'location': 'keep', 'sidecars': True})
    result = await zip_job.run_zip_job(ctx)  # type: ignore[arg-type]
    z = _read(world, ctx, result)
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
    assert {f['sidecar'] for f in _manifest(z)['files']} == {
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
        await zip_job.run_zip_job(_Ctx({'location': 'keep', 'sidecars': False}))  # type: ignore[arg-type]
    assert world.store.list_prefix(f'store/projects/{PROJECT_KEY}') == [
        f'store/projects/{PROJECT_KEY}/originals/ab/{k:064x}' for k in SOURCE_BYTES
    ]


@pytest.mark.asyncio
async def test_a_cancel_stops_between_slices_and_leaves_no_file(
    world: SimpleNamespace, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(words, 'ZIP_PROGRESS_EVERY', 1)
    ctx = _Ctx({'location': 'keep', 'sidecars': False})
    ctx.cancel_after = 1
    result = await zip_job.run_zip_job(ctx)  # type: ignore[arg-type]
    assert _res(result)['cancelled'] is True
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
        await zip_export.start_zip(object(), uuid.uuid4(), body)  # type: ignore[arg-type]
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
    world = SimpleNamespace(row=None, present=True)

    async def job(*_a: Any) -> Any:
        return world.row

    monkeypatch.setattr(zip_export, '_job', job)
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
    got = await zip_export.read_export(object(), uuid.uuid4(), 'x', now=NOW)  # type: ignore[arg-type]
    assert (got.state, got.size_bytes, got.progress_photos) == ('completed', 77, 3)
    assert got.expires_at == '2026-12-01T10:00:00Z'  # finished 10:00 on the 28th, plus 72 hours
    assert got.file_url == f'/curation/projects/home/library/exports/{status_world.row.id}/file'
    assert got.export_id == str(status_world.row.id)
    assert got.sentence == 'The zip is ready (77 B). It is kept for 72 hours.'
    file = await zip_export.export_file(object(), uuid.uuid4(), 'x', now=NOW)  # type: ignore[arg-type]
    assert file.key == 'store/k.zip'
    assert 'attachment' in file.headers['content-disposition']


@pytest.mark.asyncio
@pytest.mark.parametrize(('age', 'present'), [(73, True), (2, False)])
async def test_a_zip_past_its_72_hours_or_removed_is_expired_and_its_route_answers_410(
    status_world: SimpleNamespace, age: float, present: bool
) -> None:
    status_world.row = _row('completed', finished_hours_ago=age, key='store/k.zip')
    status_world.present = present
    got = await zip_export.read_export(object(), uuid.uuid4(), 'x', now=NOW)  # type: ignore[arg-type]
    assert (got.state, got.state_label, got.file_url, got.size_bytes) == (
        'expired',
        'Expired',
        None,
        None,
    )
    assert 'Make it again' in got.sentence
    with pytest.raises(RequestRejectedError) as gone:
        await zip_export.export_file(object(), uuid.uuid4(), 'x', now=NOW)  # type: ignore[arg-type]
    assert gone.value.status_code == 410
    assert gone.value.detail['error'] == 'zip_expired'


@pytest.mark.asyncio
async def test_a_running_zip_serves_its_progress_and_has_no_file_yet(
    status_world: SimpleNamespace,
) -> None:
    status_world.row = _row('running', finished_hours_ago=None, key=None)
    got = await zip_export.read_export(object(), uuid.uuid4(), 'x', now=NOW)  # type: ignore[arg-type]
    assert (got.state, got.progress_photos, got.file_url, got.expires_at) == (
        'running',
        1,
        None,
        None,
    )
    assert got.sentence == 'Writing 1 of 3 photos.'
    with pytest.raises(RequestRejectedError) as early:
        await zip_export.export_file(object(), uuid.uuid4(), 'x', now=NOW)  # type: ignore[arg-type]
    assert early.value.status_code == 404


def test_the_expiry_removes_only_what_is_older_than_72_hours(tmp_path: Path) -> None:
    store = _Store(tmp_path)
    old = store.reserve_path(zip_export.zip_key(PROJECT_KEY, 'old'))
    new = store.reserve_path(zip_export.zip_key(PROJECT_KEY, 'new'))
    left = store.reserve_path(f'{zip_export.work_prefix(PROJECT_KEY, "job")}/1.copy')
    other = store.reserve_path(zip_export.zip_key(8, 'old'))
    for path in (old, new, left, other):
        path.write_bytes(b'x')
    now = NOW.timestamp()
    for path, hours in ((old, 73), (new, 71), (left, 100), (other, 100)):
        os.utime(path, (now - hours * 3600, now - hours * 3600))
    assert zip_export.expire_files(PROJECT_KEY, now, store=store) == 2  # type: ignore[arg-type]
    assert not old.exists()
    assert not left.exists()
    assert new.exists()
    assert other.exists()
