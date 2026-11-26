"""Every reader of an export's manifest answers the same on a folder store and on a bucket, and a
bucket answer is one object read: never a download, never a scratch folder."""

from __future__ import annotations

import asyncio
import json
import uuid
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any
from unittest.mock import AsyncMock, MagicMock

import pytest
from fixtures.fake_bucket import FakeBucketClient, files_under, use_bucket_store

from src.routers.curation import export as export_router, export_single_class as single_router
from src.services.curation import dataset_readiness as dr, export_datasets
from src.services.curation.export_current import flip_current
from src.services.curation.export_manifest import (
    ExportManifestUnreadableError,
    read_export_manifest_of,
)
from src.services.curation.export_support import export_path, export_store, exports_key


if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path

MULTI, SINGLE = '20260101T000000Z', '20260102T000000Z'
PREFIX = 'projects/1/derived/exports'


class Backend:
    """The store a test runs on and the way to put an export in it."""

    def __init__(self, client: FakeBucketClient | None, scratch: Path | None) -> None:
        self.client = client
        self.scratch = scratch

    def make(self, *parts: str, manifest: bytes | None) -> None:
        if self.client is not None:
            if manifest is not None:
                self.client.put(f'{PREFIX}/{"/".join(parts)}/manifest.json', manifest)
            self.client.put(f'{PREFIX}/{"/".join(parts)}/data.yaml', b'names: [a]\n')
            return
        folder = export_path(exports_key(*parts), write=True)
        folder.mkdir(parents=True)
        if manifest is not None:
            (folder / 'manifest.json').write_bytes(manifest)

    def current(self, *parts: str) -> None:
        link = exports_key(*parts[:-1], 'current')
        flip_current(export_store(), link, parts[-1])

    def touched_nothing(self) -> None:
        if self.client is not None:
            assert self.client.downloads == []
            assert self.scratch is not None
            assert files_under(self.scratch) == []


@pytest.fixture(params=['local', 'bucket'])
def backend(
    request: pytest.FixtureRequest, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> Backend:
    if request.param == 'local':
        request.getfixturevalue('export_store')
        return Backend(None, None)
    client, scratch = use_bucket_store(monkeypatch, tmp_path)
    return Backend(client, scratch)


def _manifest(**fields: Any) -> bytes:
    return json.dumps({'version_tag': 'v1', 'image_count': 7, **fields}).encode()


def test_the_manifest_of_an_export_is_read_on_both_stores(backend: Backend) -> None:
    backend.make(MULTI, manifest=_manifest())
    assert read_export_manifest_of(export_path(exports_key(MULTI))) == {
        'version_tag': 'v1',
        'image_count': 7,
    }
    backend.touched_nothing()


def test_an_export_without_a_manifest_reads_as_none(backend: Backend) -> None:
    backend.make(MULTI, manifest=None)
    assert read_export_manifest_of(export_path(exports_key(MULTI))) is None


@pytest.mark.parametrize('body', [b'{not json', b'[1, 2]'])
def test_an_unreadable_manifest_is_an_error_never_no_manifest(
    backend: Backend, body: bytes
) -> None:
    backend.make(MULTI, manifest=body)
    with pytest.raises(ExportManifestUnreadableError):
        read_export_manifest_of(export_path(exports_key(MULTI)))


def test_the_scan_lists_both_kinds_and_marks_the_current_ones(backend: Backend) -> None:
    backend.make(MULTI, manifest=_manifest(version_tag='multi'))
    backend.make('plates', SINGLE, manifest=_manifest(version_tag='single'))
    backend.make('plates', '20260103T000000Z', manifest=_manifest(version_tag='newer'))
    backend.make('empty_profile', manifest=None)
    backend.current(MULTI)
    backend.current('plates', SINGLE)

    rows = export_datasets.scan_export_datasets()

    assert sorted(
        (r['kind'], r['profile_name'], r['version_tag'], r['is_current']) for r in rows
    ) == [
        ('single_class', 'plates', 'newer', False),
        ('single_class', 'plates', 'single', True),
        ('yolo', None, 'multi', True),
    ]
    backend.touched_nothing()


def test_no_export_is_no_dataset(backend: Backend) -> None:
    assert export_datasets.scan_export_datasets() == []


def test_the_multi_class_status_names_idle_unknown_and_success(backend: Backend) -> None:
    assert export_router._last_export_status().status == 'idle'

    backend.make(MULTI, manifest=None)
    backend.current(MULTI)
    unknown = export_router._last_export_status()
    assert (unknown.status, unknown.export_name) == ('unknown', MULTI)

    backend.make('20260105T000000Z', manifest=_manifest(finished_at='2026-01-05T00:00:00+00:00'))
    backend.current('20260105T000000Z')
    done = export_router._last_export_status()
    assert (done.status, done.export_name, done.image_count) == ('success', '20260105T000000Z', 7)
    backend.touched_nothing()


def test_the_single_class_status_names_idle_unknown_and_success(backend: Backend) -> None:
    idle = asyncio.run(single_router.export_single_class_status('plates'))
    assert idle['status'] == 'idle'

    backend.make('plates', MULTI, manifest=None)
    backend.current('plates', MULTI)
    unknown = asyncio.run(single_router.export_single_class_status('plates'))
    assert (unknown['status'], unknown['export_name']) == ('unknown', MULTI)

    backend.make('plates', SINGLE, manifest=_manifest(class_names=['plate']))
    backend.current('plates', SINGLE)
    done = asyncio.run(single_router.export_single_class_status('plates'))
    assert (done['status'], done['export_name'], done['class_names']) == (
        'success',
        SINGLE,
        ['plate'],
    )
    backend.touched_nothing()


@asynccontextmanager
async def _no_tx(_session: Any, _project: Any) -> AsyncIterator[None]:
    yield


def test_the_readiness_step_judges_the_current_export_from_its_manifest(
    backend: Backend, monkeypatch: pytest.MonkeyPatch
) -> None:
    exported_at = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)
    record = MagicMock(created_at=exported_at, kind='yolo')
    monkeypatch.setattr(dr, 'project_tx', _no_tx)
    monkeypatch.setattr(dr, 'get_export', AsyncMock(return_value=record))
    monkeypatch.setattr(dr, 'last_item_change', AsyncMock(return_value=None))
    assert asyncio.run(dr._export_state(MagicMock(), uuid.uuid4())) is None  # no export yet

    backend.make(MULTI, manifest=_manifest(dataset_export_id=str(uuid.uuid4())))
    backend.current(MULTI)
    state = asyncio.run(dr._export_state(MagicMock(), uuid.uuid4()))

    assert state is not None
    assert state[0] == 'ok'
    backend.touched_nothing()
