"""The Rust front's ``land`` and ``keep`` calls over a :class:`FakeObjectStore`, for the offline
tests of ``/ingest/objects``: an object is "fetched" into a dict of landed files, and kept into a
real folder under the store directory the test points ``OP_STORAGE_URL`` at, so the ingest flow
and the engine fake read the kept original by its key."""

from __future__ import annotations

from typing import TYPE_CHECKING

from _content_fake import FrontCalls

from src.clients.photo_path import KeptFile, LandedObject
from src.clients.photo_path_errors import PhotoPathError
from src.config.env import env_int
from src.domain.content_ref import ContentRef
from src.domain.storage_keys import python_key
from src.services.curation.bulk_ingest.object_store import (
    ObjectFetchError,
    ObjectForbiddenError,
    ObjectGoneError,
    ObjectRef,
)


if TYPE_CHECKING:
    from collections.abc import Sequence
    from pathlib import Path

    import pytest
    from _fake_object_store import FakeObjectStore

    from src.clients.photo_path import ObjectLike


class ObjectFront(FrontCalls):
    def __init__(self, objects: FakeObjectStore, store_dir: Path, project_key: int) -> None:
        super().__init__()
        self.objects = objects
        self.store_dir = store_dir
        self.project_key = project_key
        self.landed: dict[str, bytes] = {}

    async def land(
        self, project_key: int, objects: Sequence[ObjectLike]
    ) -> list[LandedObject | PhotoPathError]:
        self.calls.append(('land', [f'{o.bucket}/{o.key}' for o in objects]))
        # the Rust front reads OP_S3_MAX_OBJECT_MB (INTERFACE 3.4); this fake mimics it
        limit = env_int('OP_S3_MAX_OBJECT_MB', 256, minimum=1) * 1024 * 1024
        out: list[LandedObject | PhotoPathError] = []
        for index, obj in enumerate(objects):
            subject = f's3://{obj.bucket}/{obj.key}'
            if (obj.bucket, obj.key) in self.objects.objects:
                size = len(self.objects.objects[(obj.bucket, obj.key)][0])
                if size > limit:
                    out.append(PhotoPathError(subject, 'too_large', f'{size} bytes'))
                    continue
            try:
                actual, data = self.objects.get(
                    ObjectRef(obj.bucket, obj.key, obj.etag, obj.version_id, obj.size)
                )
            except ObjectGoneError as exc:
                out.append(PhotoPathError(subject, 'not_found', str(exc)))
            except ObjectForbiddenError as exc:
                out.append(PhotoPathError(subject, 'not_allowed', str(exc)))
            except ObjectFetchError as exc:
                out.append(PhotoPathError(subject, 'failed', str(exc)))
            else:
                content = ContentRef.of_bytes(data)
                key = f'landing/{project_key}/{content.sha256}.up.{index}'
                self.landed[key] = data
                out.append(
                    LandedObject(
                        obj.bucket,
                        obj.key,
                        actual.etag,
                        actual.version_id,
                        key,
                        '.' + obj.key.rsplit('.', 1)[-1].lower() if '.' in obj.key else '',
                        content,
                    )
                )
        return out

    async def keep(self, project_key: int, keys: Sequence[str]) -> list[KeptFile | PhotoPathError]:
        self.calls.append(('keep', list(keys)))
        out: list[KeptFile | PhotoPathError] = []
        for key in keys:
            data = self.landed.get(key)
            if data is None:
                out.append(PhotoPathError(key, 'not_found', 'no such landing file'))
                continue
            sha = ContentRef.of_bytes(data).sha256
            kept = f'projects/{project_key}/originals/{sha[:2]}/{sha}'
            path = self.store_dir / kept
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(data)
            out.append(KeptFile(python_key(kept), len(data), True))
        return out

    async def originals_present(
        self, _project_key: int, keys: Sequence[str]
    ) -> list[bool | PhotoPathError]:
        # a Python key is ``store/<front key>``; the front's store is the folder ``keep`` writes into
        return [self.store_dir.joinpath(*key.split('/')[1:]).is_file() for key in keys]


def install_object_front(
    objects: FakeObjectStore, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, project_key: int = 12
) -> ObjectFront:
    """A local store under ``tmp_path`` (``OP_STORAGE_URL``) and a front over ``objects``; every
    caller of ``get_photo_path_client`` gets the front and the bound project has ``project_key``."""
    from src.clients import photo_path
    from src.services.accounts import quota
    from src.services.curation import ingest_index, object_ingest

    async def unlimited(_session: object, _project: object, sizes: list[int]) -> list[bool]:
        return [True] * len(sizes)

    # the owner has no quota: the commit's admission reads the project's owner from the database
    monkeypatch.setattr(quota, 'admit', unlimited)
    store_dir = tmp_path / 'store'
    store_dir.mkdir()
    monkeypatch.setenv('OP_STORAGE_URL', f'file://{store_dir}')
    front = ObjectFront(objects, store_dir, project_key)
    monkeypatch.setattr(photo_path, 'get_photo_path_client', lambda: front)
    monkeypatch.setattr(ingest_index, 'get_photo_path_client', lambda: front)
    monkeypatch.setattr(object_ingest, 'current_project_key', lambda: project_key)
    return front
