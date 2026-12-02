"""The two internal ingest routes the Rust front calls (interface of chapter 1, section 4).

The real router, the real project binding (``bind_path_project``) and the real flow of
``uploaded_ingest`` run; the registry, the config store, the database session, the front's client and
``ingest_landed`` are replaced by fakes that record the order of their calls."""

from __future__ import annotations

import dataclasses
import datetime as dt
import uuid
from pathlib import Path
from typing import Any

import httpx
import pytest
import pytest_asyncio
from fastapi import FastAPI

from src.clients.photo_path import KeptFile
from src.clients.photo_path_errors import PhotoPathError, PhotoPathUnavailableError
from src.config.curation_accessors import base_curation_config
from src.config.projects import ProjectRecord, ProjectStatus, resources_for_new
from src.core.auth import refusal_response
from src.core.disk_space import require_disk_space
from src.core.error_handlers import engine_unavailable_response
from src.core.exceptions import EngineUnavailableError
from src.routers.curation import _common
from src.routers.curation._project_deps import install_project_exception_handlers
from src.routers.internal import ingest as ingest_router
from src.routers.internal.ingest import router
from src.services.accounts import AccountRefusalError
from src.services.curation import uploaded_ingest
from src.services.curation.ingest_models import BatchIngestResult, IngestResult, IngestSummary


PROJECT_KEY = 12
SLUG = 'cars'


def record(status: ProjectStatus = 'active') -> ProjectRecord:
    now = dt.datetime.now(dt.UTC).isoformat()
    base = ProjectRecord(
        slug=SLUG,
        display_name=SLUG,
        description='',
        status=status,
        revision=1,
        created_at=now,
        updated_at=now,
        origin=None,
        resources=resources_for_new(SLUG, base_curation_config()),
    )
    return dataclasses.replace(base, lock_key=PROJECT_KEY)


class Calls:
    """What the fakes were asked, in order."""

    def __init__(self) -> None:
        self.events: list[str] = []
        self.keep_keys: list[list[str]] = []
        self.ingested: dict[str, Any] = {}


@pytest.fixture
def calls() -> Calls:
    return Calls()


@pytest.fixture
def fake_world(monkeypatch: pytest.MonkeyPatch, calls: Calls) -> dict[str, Any]:
    """Knobs a test can turn: the project status, what ``keep`` answers, whether the front is down."""
    world: dict[str, Any] = {
        'status': 'active',
        'keep_errors': {},
        'front_down': False,
        'bytes_left': None,
        'over_quota': False,
    }

    class Registry:
        stale = False

        async def lookup(self, slug: str) -> ProjectRecord | None:
            return record(world['status']) if slug == SLUG else None

    class Store:
        async def ensure_fresh(self) -> None:
            return None

    async def slug_for_key(key: int) -> str | None:
        calls.events.append('lookup')
        return SLUG if key == PROJECT_KEY else None

    class Client:
        async def keep(self, project_key: int, keys: list[str]) -> list[Any]:
            calls.events.append('keep')
            calls.keep_keys.append(list(keys))
            assert project_key == PROJECT_KEY
            if world['front_down']:
                raise PhotoPathUnavailableError('front is down')
            out: list[Any] = []
            for key in keys:
                if key in world['keep_errors']:
                    out.append(PhotoPathError(key, 'not_found', 'gone'))
                else:
                    sha = key.split('/')[-1].split('.')[0]
                    out.append(KeptFile(f'store/projects/12/originals/{sha[:2]}/{sha}', 1, True))
            return out

    async def ingest_landed(_service: Any, files: Any, **kw: Any) -> BatchIngestResult:
        calls.events.append('ingest')
        calls.ingested = {'files': list(files), **kw}
        if world.get('engine_down'):
            raise EngineUnavailableError('engine not ready')
        results = [
            IngestResult(
                status='success',
                image_id=f'{i:032x}',
                image_path=p,
                source_identifier=ident,
            )
            for i, (p, ident) in enumerate(zip(kw['image_paths'], kw['identifiers'], strict=True))
        ]
        return BatchIngestResult(
            status='success', summary=IngestSummary(successful=len(results)), results=results
        )

    async def get_ingest_service(_registry: Any, _recipe: Any = None) -> object:
        return object()

    async def project_bytes_left(_project_id: Any) -> int | None:
        calls.events.append('bytes_left')
        return world['bytes_left']

    async def precheck_project(_project_id: Any, incoming: int) -> None:
        calls.events.append(f'reserve {incoming}')
        if world['over_quota']:
            raise AccountRefusalError(413, 'quota_exceeded')

    monkeypatch.setattr(ingest_router.quota, 'project_bytes_left', project_bytes_left)
    monkeypatch.setattr(ingest_router, 'current_project_id', uuid.uuid4)
    monkeypatch.setattr(uploaded_ingest.quota, 'precheck_project', precheck_project)
    monkeypatch.setattr(uploaded_ingest, 'current_project_id', uuid.uuid4)
    monkeypatch.setattr('src.routers.curation._project_deps.get_project_registry', Registry)
    monkeypatch.setattr('src.services.config_store.get_config_store', Store)
    monkeypatch.setattr(ingest_router, 'slug_for_key', slug_for_key)
    monkeypatch.setattr(uploaded_ingest.photo_path, 'get_photo_path_client', Client)
    monkeypatch.setattr(
        uploaded_ingest.photo_path_keys,
        'key_path',
        lambda key: Path('/data/store') / key.split('/', 1)[1],
    )
    monkeypatch.setattr(uploaded_ingest, 'ingest_landed', ingest_landed)
    monkeypatch.setattr(uploaded_ingest, 'get_ingest_service', get_ingest_service)
    return world


@pytest_asyncio.fixture
async def client(fake_world: dict[str, Any]):
    app = FastAPI()
    app.include_router(router)
    app.dependency_overrides[require_disk_space] = lambda: None
    app.dependency_overrides[_common._registry_dep] = lambda: object()
    app.exception_handler(EngineUnavailableError)(engine_unavailable_response)
    app.exception_handler(AccountRefusalError)(lambda _r, exc: refusal_response(exc))
    install_project_exception_handlers(app)
    async with httpx.AsyncClient(
        transport=httpx.ASGITransport(app=app), base_url='http://test'
    ) as http:
        yield http


def photo(index: int, sha: str, ident: str | None = None) -> dict[str, Any]:
    return {
        'index': index,
        'key': f'landing/{PROJECT_KEY}/{sha * 64}.u1.{index}',
        'identifier': ident or f'IMG_{index}.jpg',
        'extension': '.jpg',
        'size': 10,
        'imohash': sha * 32,
        'sha256': sha * 64,
    }


def body(*photos: dict[str, Any], **extra: Any) -> dict[str, Any]:
    return {
        'project_key': PROJECT_KEY,
        'source': 'upload',
        'run_id': None,
        'photos': list(photos),
        **extra,
    }


@pytest.mark.asyncio
async def test_the_key_of_a_known_slug(client: httpx.AsyncClient) -> None:
    answer = await client.post(f'/internal/ingest/v1/projects/{SLUG}/upload_check')
    assert answer.status_code == 200
    assert answer.json() == {'project_key': PROJECT_KEY, 'bytes_left': None}


@pytest.mark.asyncio
async def test_the_check_names_the_bytes_the_owner_has_left(
    client: httpx.AsyncClient, fake_world: dict[str, Any]
) -> None:
    fake_world['bytes_left'] = 1234
    answer = await client.post(f'/internal/ingest/v1/projects/{SLUG}/upload_check')
    assert answer.json() == {'project_key': PROJECT_KEY, 'bytes_left': 1234}


@pytest.mark.asyncio
async def test_a_batch_over_the_quota_is_413_and_nothing_is_kept(
    client: httpx.AsyncClient, fake_world: dict[str, Any], calls: Calls
) -> None:
    fake_world['over_quota'] = True
    answer = await client.post(
        '/internal/ingest/v1/uploaded', json=body(photo(0, 'a'), photo(1, 'b'))
    )
    assert answer.status_code == 413
    assert answer.json()['detail']['error'] == 'quota_exceeded'
    assert calls.events == [
        'lookup',
        'reserve 20',
    ]  # the check is the first thing after the binding
    assert calls.keep_keys == []


@pytest.mark.asyncio
async def test_an_unknown_slug_is_the_usual_404(client: httpx.AsyncClient) -> None:
    answer = await client.post('/internal/ingest/v1/projects/nope/upload_check')
    assert answer.status_code == 404
    assert answer.json()['detail']['error'] == 'project_not_found'


@pytest.mark.asyncio
async def test_a_deleting_project_is_the_usual_409(
    client: httpx.AsyncClient, fake_world: dict[str, Any]
) -> None:
    fake_world['status'] = 'deleting'
    answer = await client.post(f'/internal/ingest/v1/projects/{SLUG}/upload_check')
    assert answer.status_code == 409
    assert answer.json()['detail']['error'] == 'project_deleting'


@pytest.mark.asyncio
async def test_uploaded_keeps_once_with_landing_keys_and_ingests_the_kept_files_in_order(
    client: httpx.AsyncClient, calls: Calls
) -> None:
    photos = [photo(0, 'a'), photo(1, 'b', 'second.jpg')]
    answer = await client.post('/internal/ingest/v1/uploaded', json=body(*photos, run_id='r1'))

    assert answer.status_code == 200, answer.text
    assert calls.keep_keys == [[p['key'] for p in photos]]
    files = calls.ingested['files']
    assert [f.key for f in files] == [
        f'store/projects/12/originals/aa/{"a" * 64}',
        f'store/projects/12/originals/bb/{"b" * 64}',
    ]
    assert [(f.content.imohash, f.content.sha256) for f in files] == [
        ('a' * 32, 'a' * 64),
        ('b' * 32, 'b' * 64),
    ]
    assert calls.ingested['image_paths'] == [
        f'/data/store/projects/12/originals/aa/{"a" * 64}',
        f'/data/store/projects/12/originals/bb/{"b" * 64}',
    ]
    assert calls.ingested['identifiers'] == ['IMG_0.jpg', 'second.jpg']
    assert calls.ingested['source'] == 'upload'
    assert calls.ingested['run_id'] == 'r1'
    wire = answer.json()
    assert [r['source_identifier'] for r in wire['results']] == ['IMG_0.jpg', 'second.jpg']
    assert wire['summary']['successful'] == 2
    assert wire['status'] == 'success'


@pytest.mark.asyncio
async def test_a_failed_keep_fails_only_that_photo(
    client: httpx.AsyncClient, fake_world: dict[str, Any], calls: Calls
) -> None:
    photos = [photo(0, 'a'), photo(1, 'b'), photo(2, 'c')]
    fake_world['keep_errors'] = {photos[1]['key']: True}
    answer = await client.post('/internal/ingest/v1/uploaded', json=body(*photos))

    assert answer.status_code == 200, answer.text
    assert [f.key[-64:] for f in calls.ingested['files']] == ['a' * 64, 'c' * 64]
    wire = answer.json()
    assert [r['source_identifier'] for r in wire['results']] == [
        'IMG_0.jpg',
        'IMG_1.jpg',
        'IMG_2.jpg',
    ]
    assert [r['status'] for r in wire['results']] == ['success', 'failed', 'success']
    assert wire['results'][1]['error_kind'] == 'keep_failed'
    assert wire['summary']['failed'] == 1
    assert wire['summary']['successful'] == 2
    assert wire['status'] == 'partial'


@pytest.mark.asyncio
async def test_when_no_photo_is_kept_nothing_is_ingested(
    client: httpx.AsyncClient, fake_world: dict[str, Any], calls: Calls
) -> None:
    only = photo(0, 'a')
    fake_world['keep_errors'] = {only['key']: True}
    answer = await client.post('/internal/ingest/v1/uploaded', json=body(only))

    assert answer.status_code == 200
    assert 'ingest' not in calls.events
    assert answer.json()['status'] == 'error'


@pytest.mark.asyncio
async def test_a_front_that_cannot_answer_is_a_503_with_retry_after(
    client: httpx.AsyncClient, fake_world: dict[str, Any], calls: Calls
) -> None:
    fake_world['front_down'] = True
    answer = await client.post('/internal/ingest/v1/uploaded', json=body(photo(0, 'a')))

    assert answer.status_code == 503
    assert 'retry-after' in answer.headers
    assert 'ingest' not in calls.events


@pytest.mark.asyncio
async def test_an_engine_that_is_not_ready_is_a_503_with_retry_after(
    client: httpx.AsyncClient, fake_world: dict[str, Any]
) -> None:
    fake_world['engine_down'] = True
    answer = await client.post('/internal/ingest/v1/uploaded', json=body(photo(0, 'a')))

    assert answer.status_code == 503
    assert answer.json()['code'] == 'engine_unavailable'
    assert 'retry-after' in answer.headers


@pytest.mark.asyncio
async def test_the_project_lookup_session_is_closed_before_keep_is_called(
    client: httpx.AsyncClient, calls: Calls
) -> None:
    await client.post('/internal/ingest/v1/uploaded', json=body(photo(0, 'a')))
    assert calls.events == ['lookup', 'reserve 10', 'keep', 'ingest']


@pytest.mark.asyncio
async def test_an_archived_project_is_refused_before_keep(
    client: httpx.AsyncClient, fake_world: dict[str, Any], calls: Calls
) -> None:
    fake_world['status'] = 'archived'
    answer = await client.post('/internal/ingest/v1/uploaded', json=body(photo(0, 'a')))

    assert answer.status_code == 409
    assert answer.json()['detail']['error'] == 'project_archived'
    assert 'keep' not in calls.events


@pytest.mark.asyncio
async def test_an_unknown_project_key_is_404(client: httpx.AsyncClient, calls: Calls) -> None:
    other = {**body(photo(0, 'a')), 'project_key': 99}
    other['photos'] = [{**other['photos'][0], 'key': f'landing/99/{"a" * 64}.u1.0'}]
    answer = await client.post('/internal/ingest/v1/uploaded', json=other)

    assert answer.status_code == 404
    assert 'keep' not in calls.events


@pytest.mark.asyncio
async def test_a_landing_key_of_another_project_is_422(client: httpx.AsyncClient) -> None:
    bad = body(photo(0, 'a'))
    bad['photos'][0]['key'] = f'landing/13/{"a" * 64}.u1.0'
    answer = await client.post('/internal/ingest/v1/uploaded', json=bad)
    assert answer.status_code == 422
