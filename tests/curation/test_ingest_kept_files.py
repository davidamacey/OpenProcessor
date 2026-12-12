"""``ingest_kept_files``: the part of ``ingest_uploaded`` that runs after the photos are kept.

The phone's job keeps a photo when the upload ends and ingests it later, so the ingest half must stand on its own:
building each photo's file, path and identifier, the video split, the ingest call and the merge. The split changes
no result of ``ingest_uploaded`` (it is keep, then this).
"""

from __future__ import annotations

import uuid
from pathlib import Path
from typing import Any

import pytest

from src.clients.photo_path import KeptFile
from src.clients.photo_path_errors import PhotoPathError
from src.schemas.curation.internal_ingest import UploadedRequest
from src.services.curation import uploaded_ingest
from src.services.curation.ingest_models import BatchIngestResult, IngestResult, IngestSummary
from src.services.curation.uploaded_ingest import ingest_kept_files, ingest_uploaded


def _photo(index: int, sha: str, extension: str = '.jpg') -> dict[str, Any]:
    return {
        'index': index,
        'key': f'landing/12/{sha * 64}.u1.{index}',
        'identifier': f'IMG_{index}',
        'extension': extension,
        'size': 10,
        'imohash': sha * 32,
        'sha256': sha * 64,
    }


def _request(*photos: dict[str, Any]) -> UploadedRequest:
    return UploadedRequest.model_validate(
        {'project_key': 12, 'source': 'phone', 'photos': list(photos)}
    )


def _kept(sha: str) -> KeptFile:
    return KeptFile(f'store/projects/12/originals/{sha * 2}/{sha * 64}', 10, False)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    state: dict[str, Any] = {
        'keeps': 0,
        'quota': 0,
        'ingested': [],
        'registered': [],
        'metadata': [],
    }

    class Client:
        async def keep(self, _project: int, keys: list[str]) -> list[Any]:
            state['keeps'] += 1
            return [_kept(k[11:12]) for k in keys]

    async def ingest_landed(_service: Any, files: Any, **kw: Any) -> BatchIngestResult:
        state['ingested'].append(
            (list(files), list(kw['image_paths']), list(kw['identifiers']), kw['source'])
        )
        state['metadata'].append(kw['client_metadata'])
        results = [
            IngestResult(status='success', image_path=p, source_identifier=i)
            for p, i in zip(kw['image_paths'], kw['identifiers'], strict=True)
        ]
        return BatchIngestResult(
            status='success', summary=IngestSummary(successful=len(results)), results=results
        )

    async def register(landed: Any, *, source: str) -> list[IngestResult]:
        state['registered'].append((list(landed), source))
        return [
            IngestResult(status='success', image_path='video', source_identifier=v.identifier)
            for v in landed
        ]

    async def reserve(_project: Any, _incoming: int) -> None:
        state['quota'] += 1

    async def service(_registry: Any, _recipe: Any = None) -> object:
        return object()

    monkeypatch.setattr(uploaded_ingest.quota, 'precheck_project', reserve)
    monkeypatch.setattr(uploaded_ingest, 'current_project_id', uuid.uuid4)
    monkeypatch.setattr(uploaded_ingest.photo_path, 'get_photo_path_client', Client)
    monkeypatch.setattr(uploaded_ingest.photo_path_keys, 'key_path', lambda k: Path('/s') / k)
    monkeypatch.setattr(uploaded_ingest, 'ingest_landed', ingest_landed)
    monkeypatch.setattr(uploaded_ingest, 'register_landed_videos', register)
    monkeypatch.setattr(uploaded_ingest, 'get_ingest_service', service)
    return state


@pytest.mark.asyncio
async def test_kept_photos_are_ingested_with_no_keep_and_no_quota_check(
    world: dict[str, Any],
) -> None:
    result = await ingest_kept_files(
        _request(_photo(0, 'a'), _photo(1, 'b')), [_kept('a'), _kept('b')], registry=None
    )
    assert world['keeps'] == 0, 'the files are kept already'
    assert world['quota'] == 0, 'the quota is checked where the bytes arrive'
    (files, paths, identifiers, source) = world['ingested'][0]
    assert [f.key for f in files] == [_kept('a').key, _kept('b').key]
    assert paths == [f'/s/{_kept("a").key}', f'/s/{_kept("b").key}']
    assert identifiers == ['IMG_0', 'IMG_1']
    assert source == 'phone'
    assert [r.status for r in result.results] == ['success', 'success']


@pytest.mark.asyncio
async def test_a_photo_that_was_not_kept_fails_alone_in_its_place(world: dict[str, Any]) -> None:
    lost = PhotoPathError('landing/12/x', 'conflict', 'size changed')
    result = await ingest_kept_files(
        _request(_photo(0, 'a'), _photo(1, 'b')), [lost, _kept('b')], registry=None
    )
    assert [(r.status, r.error_kind) for r in result.results] == [
        ('failed', uploaded_ingest.ERROR_KIND_KEEP_FAILED),
        ('success', None),
    ]
    assert len(world['ingested'][0][0]) == 1


@pytest.mark.asyncio
async def test_a_kept_video_is_registered_and_never_sent_to_the_photo_engine(
    world: dict[str, Any],
) -> None:
    result = await ingest_kept_files(
        _request(_photo(0, 'a'), _photo(1, 'b', extension='.mov')),
        [_kept('a'), _kept('b')],
        registry=None,
    )
    ((landed, source),) = world['registered']
    assert [v.key for v in landed] == [_kept('b').key]
    assert source == 'phone'
    assert len(world['ingested'][0][0]) == 1
    assert [r.status for r in result.results] == ['success', 'success']


@pytest.mark.asyncio
async def test_the_client_metadata_of_each_photo_reaches_the_ingest_by_position(
    world: dict[str, Any],
) -> None:
    await ingest_kept_files(
        _request(_photo(0, 'a'), _photo(1, 'b')),
        [_kept('a'), _kept('b')],
        registry=None,
        client_metadata_of=[{'file_name': 'IMG_0001.HEIC'}, None],
    )
    assert world['metadata'] == [[{'file_name': 'IMG_0001.HEIC'}, None]]


@pytest.mark.asyncio
async def test_keep_then_ingest_kept_files_is_what_ingest_uploaded_returns(
    world: dict[str, Any],
) -> None:
    request = _request(_photo(0, 'a'), _photo(1, 'b', extension='.mov'), _photo(2, 'c'))
    whole = await ingest_uploaded(request, registry=None)
    assert world['keeps'] == 1
    assert world['quota'] == 1
    ingested_whole = list(world['ingested'])
    world['ingested'].clear()
    split = await ingest_kept_files(request, [_kept('a'), _kept('b'), _kept('c')], registry=None)
    assert split.model_dump() == whole.model_dump()
    assert world['ingested'] == ingested_whole
