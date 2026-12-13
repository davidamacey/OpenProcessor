"""The zip job with a fake front and a folder store: shared by the zip's own tests and its share tests."""

from __future__ import annotations

import json
import shutil
import uuid
import zipfile
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from src.clients.photo_path import ExportCopied, SidecarWritten
from src.clients.photo_path_errors import PhotoPathError
from src.db.repos import library_zip as zip_repo
from src.services.library import export_tags, zip_job, zip_redaction, zip_tags


if TYPE_CHECKING:
    from pathlib import Path

    import pytest

PROJECT_KEY = 7
SOURCE_BYTES = {1: b'first original bytes', 2: b'second original bytes', 3: b'third original bytes'}


class Store:
    """The few calls of ``RootedStore`` the job makes, on a folder."""

    def __init__(self, root: Path) -> None:
        self.root = root

    def _path(self, key: str) -> Path:
        # The real store names every key under its ``store/`` root; a key without it is a missing file.
        if not key.startswith('store/'):
            raise FileNotFoundError(key)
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


class Front:
    """A front that makes a copy as ``<marker>:<original reversed>`` into the store (the real one runs ExifTool): a tagged
    copy ends with ``|tags=<json>`` and a copy with a position with ``|position=<json>``. ``failing_tags`` makes a
    request that carries tags fail, as ExifTool does for a format it cannot write."""

    def __init__(self, store: Store, fail: set[str] | None = None) -> None:
        self.store, self.fail = store, fail or set()
        self.failing_tags = False
        self.copies: list[str] = []
        self.asked: list[Any] = []
        self.sidecars_written = 0

    async def export_copy(self, project_key: int, items: Any) -> list[Any]:
        assert project_key == PROJECT_KEY
        out: list[Any] = []
        for i in items:
            self.asked.append(i)
            assert i.destination.startswith('store/projects/'), (
                i.destination
            )  # ExportCopyItem's contract
            if i.key in self.fail or (self.failing_tags and i.tags):
                out.append(PhotoPathError(i.key, 'failed', 'unavailable'))
                continue
            original = self.store.open_read(i.key).read()
            body = f'{i.location}:'.encode() + original[::-1]
            if i.tags:
                body += b'|tags=' + json.dumps(dict(i.tags), sort_keys=True).encode()
            if i.position:
                body += b'|position=' + json.dumps(dict(i.position), sort_keys=True).encode()
            self.store.reserve_path(i.destination).write_bytes(body)
            self.copies.append(i.key)
            out.append(ExportCopied(i.key, i.destination, 1))
        return out

    async def sidecar(self, project_key: int, items: Any) -> list[Any]:
        for i in items:
            self.sidecars_written += 1
            self.store.reserve_path(f'store/{i.destination}').write_bytes(
                b'<xmp for ' + i.key.encode() + b'>'
            )
        return [SidecarWritten(i.key, i.destination, 1) for i in items]


class Ctx:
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


def build_world(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    names: dict[int, str] | None = None,
) -> SimpleNamespace:
    """The job's world: three photos on a folder store, a fake front, policy ``store``. ``names`` are the
    uploader's file names by photo key (1 and 2 collide by default)."""
    store = Store(tmp_path / 'store')
    files: dict[int, zip_repo.PhotoFile] = {}
    file_names = names or {1: 'IMG_1.jpg', 2: 'IMG_1.jpg', 3: 'IMG_3.jpg'}
    for key, data in SOURCE_BYTES.items():
        storage_key = f'store/projects/{PROJECT_KEY}/originals/ab/{key:064x}'
        store.reserve_path(storage_key).write_bytes(data)
        files[key] = zip_repo.PhotoFile(key, uuid.uuid4(), storage_key, file_names[key], len(data))
    front = Front(store)
    world = SimpleNamespace(store=store, files=files, front=front, policy='store', measured=None)

    async def photo_files(_session: Any, _project: Any, keys: Any) -> dict[int, zip_repo.PhotoFile]:
        return {k: files[k] for k in keys if k in files}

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

    async def no_redaction(*_a: Any, **_k: Any) -> dict[int, Any]:
        return {}

    async def context(*_a: Any, **_k: Any) -> export_tags.ExportContext:
        return export_tags.ExportContext(
            faces_on=True, faces_action='show', face_regions_export=False
        )

    async def no_faces(*_a: Any, **_k: Any) -> dict[int, Any]:
        return {}

    monkeypatch.setattr(zip_redaction, 'slice_sources', no_redaction)
    monkeypatch.setattr(zip_job.export_tags, 'read_context', context)
    monkeypatch.setattr(export_tags.faces_repo, 'named_faces', no_faces)
    monkeypatch.setattr(zip_job.repo, 'photo_files', photo_files)
    monkeypatch.setattr(zip_job, 'bound_job_project', bound)
    monkeypatch.setattr(zip_job, 'read_location_policy', policy)
    monkeypatch.setattr(zip_job, '_ordered', ordered)
    monkeypatch.setattr(zip_job, 'get_by_id', record)
    monkeypatch.setattr(zip_job, 'build_rooted_store', lambda _paths: store)
    monkeypatch.setattr(zip_job, 'storage_root_paths', lambda: None)
    monkeypatch.setattr(zip_job, 'get_photo_path_client', lambda: world.front)
    monkeypatch.setattr(zip_tags.sidecar_repo, 'sidecar_rows', no_sidecar_rows)
    return world


def res(result: Any) -> dict[str, Any]:
    assert result.result is not None
    return dict(result.result)


def read_zip(world: SimpleNamespace, result: Any) -> zipfile.ZipFile:
    return zipfile.ZipFile(world.store._path(res(result)['key']))


def manifest_of(z: zipfile.ZipFile) -> dict[str, Any]:
    return json.loads(z.read('manifest.json'))
