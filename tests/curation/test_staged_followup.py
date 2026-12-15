"""The follow-up of a staged ingest: the job that reads the faces and text the ingest left ``pending``.

Offline: the record and the job start are faked. What is proved is when a follow-up is started (staged, and only for a
batch that stored a photo), what it covers (the pending photos, the faces scope only while faces are on), that
batches of one hour share one idempotency key, and that a tick starts at most its cap of projects.
"""

from __future__ import annotations

import datetime as dt
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import Any

import pytest

from src.config.projects import ProjectRecord
from src.core.exceptions import RequestRejectedError
from src.services.curation import staged_followup as sf
from src.services.curation.ingest import CurationIngestService
from src.services.periodic import staged_analysis as tick_mod
from src.services.periodic.runner import TickProject
from tests._fake_args import fake_as, stub_attr


PROJECT = uuid.uuid4()
NOW = dt.datetime(2026, 12, 6, 9, 30, tzinfo=dt.UTC)


class _Record:
    """Everything ``request`` reads or starts, recorded."""

    def __init__(self) -> None:
        self.pending = True
        self.busy = False
        self.faces = True
        self.photos = [SimpleNamespace(photo_key=k, image_id=f'i{k}') for k in (1, 2, 3)]
        self.started: list[dict[str, Any]] = []
        self.wanted: list[tuple[str, ...]] = []


@pytest.fixture
def record(monkeypatch: pytest.MonkeyPatch) -> _Record:
    rec = _Record()

    @asynccontextmanager
    async def tx(_session: Any, _project: Any):
        yield None

    class Session:
        async def __aenter__(self) -> Session:
            return self

        async def __aexit__(self, *_exc: object) -> None:
            return None

        async def run_sync(self, fn: Any) -> Any:
            return uuid.uuid4() if rec.busy else None

    async def has_pending(_session: Any, _project: Any, kinds: Any) -> bool:
        rec.wanted.append(tuple(kinds))
        return rec.pending

    async def pending_photos(scopes: Any, *, limit: int | None = None) -> list[Any]:
        assert limit == sf.BATCH_PHOTOS
        stub_attr(rec, 'photos_scopes', tuple(scopes))
        return rec.photos

    async def values(_project: Any) -> Any:
        return SimpleNamespace()

    async def start(_session: Any, project: Any, **kw: Any) -> None:
        rec.started.append({'project': project, **kw})

    monkeypatch.setattr(sf, 'async_session_factory', lambda: Session)
    monkeypatch.setattr(sf, 'project_tx', tx)
    monkeypatch.setattr(sf, 'has_pending', has_pending)
    monkeypatch.setattr(sf, 'photos_pending_analysis', pending_photos)
    monkeypatch.setattr(sf, 'library_values', values)
    monkeypatch.setattr(sf, 'faces_on', lambda _v: rec.faces)
    monkeypatch.setattr(sf.reprocess_job, 'start', start)
    return rec


@pytest.mark.asyncio
async def test_pending_rows_start_one_reprocess_of_both_scopes_with_the_hour_key(
    record: _Record,
) -> None:
    assert await sf.request(PROJECT, 'lib', now=NOW) is True
    [call] = record.started
    assert call['scopes'] == ['faces', 'ocr']
    assert call['image_ids'] == ['i1', 'i2', 'i3']
    assert call['idempotency_key'] == 'staged_followup:lib:2026120609'
    assert call['request']['targets']['filter']['analysis_pending'] == ['faces', 'ocr']
    assert call['request']['dry_run'] is False
    assert record.wanted == [('face_detector', 'text_reader')]


@pytest.mark.asyncio
async def test_batches_of_one_hour_share_a_key_and_the_next_hour_has_its_own() -> None:
    first = sf.idempotency_key('lib', NOW)
    assert first == sf.idempotency_key('lib', NOW + dt.timedelta(minutes=25))
    assert first != sf.idempotency_key('lib', NOW + dt.timedelta(hours=1))
    assert first != sf.idempotency_key('other', NOW)


@pytest.mark.asyncio
async def test_with_faces_off_only_the_text_scope_is_started(record: _Record) -> None:
    record.faces = False
    assert await sf.request(PROJECT, 'lib', now=NOW) is True
    assert record.started[0]['scopes'] == ['ocr']
    assert record.wanted == [('text_reader',)]


@pytest.mark.asyncio
async def test_nothing_pending_starts_nothing(record: _Record) -> None:
    record.pending = False
    assert await sf.request(PROJECT, 'lib', now=NOW) is False
    assert record.started == []


@pytest.mark.asyncio
async def test_a_live_reprocess_starts_nothing_and_resolves_no_photos(record: _Record) -> None:
    record.busy = True
    assert await sf.request(PROJECT, 'lib', now=NOW) is False
    assert record.started == []
    assert not hasattr(record, 'photos_scopes')


@pytest.mark.asyncio
async def test_a_job_that_became_busy_meanwhile_is_not_an_error(
    record: _Record, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def busy(*_a: Any, **_k: Any) -> None:
        raise RequestRejectedError(409, {'error': 'job_busy'})

    monkeypatch.setattr(sf.reprocess_job, 'start', busy)
    assert await sf.request(PROJECT, 'lib', now=NOW) is False


@pytest.mark.asyncio
async def test_a_batch_that_stored_a_photo_on_a_staged_install_asks_for_the_follow_up(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    asked: list[str] = []

    async def request(_project: Any, slug: str, **_kw: Any) -> bool:
        asked.append(slug)
        return True

    monkeypatch.setattr(sf, 'request', request)
    monkeypatch.setattr(sf, 'current_project_id', lambda: PROJECT)
    monkeypatch.setattr(
        sf, 'current_project', lambda: SimpleNamespace(record=SimpleNamespace(slug='lib'))
    )
    staged = SimpleNamespace(recipe=SimpleNamespace(staged=True))
    plain = SimpleNamespace(recipe=SimpleNamespace(staged=False))
    stored: Any = [SimpleNamespace(status='success'), SimpleNamespace(status='duplicate')]
    nothing: Any = [SimpleNamespace(status='duplicate'), SimpleNamespace(status='failed')]
    await sf.after_batch(fake_as(CurationIngestService, plain), stored)
    await sf.after_batch(fake_as(CurationIngestService, staged), nothing)
    assert asked == []
    await sf.after_batch(fake_as(CurationIngestService, staged), stored)
    assert asked == ['lib']


@pytest.mark.asyncio
async def test_a_follow_up_that_cannot_start_never_fails_the_batch(  # smoke: a follow up that cannot start never fails the batch
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def broken(*_a: Any, **_k: Any) -> bool:
        raise RequestRejectedError(503, 'queue_unavailable')

    monkeypatch.setattr(sf, 'request', broken)
    monkeypatch.setattr(sf, 'current_project_id', lambda: PROJECT)
    monkeypatch.setattr(
        sf, 'current_project', lambda: SimpleNamespace(record=SimpleNamespace(slug='lib'))
    )
    staged = SimpleNamespace(recipe=SimpleNamespace(staged=True))
    one_success: Any = [SimpleNamespace(status='success')]
    await sf.after_batch(fake_as(CurationIngestService, staged), one_success)


def _projects(n: int, kind: str = 'library') -> list[TickProject]:
    return [
        TickProject(uuid.uuid4(), f'p{i}', i, fake_as(ProjectRecord, SimpleNamespace(kind=kind)))
        for i in range(n)
    ]


@pytest.mark.asyncio
@pytest.mark.parametrize(('cap', 'expected'), [(2, 2), (10, 5), (1, 1)])
async def test_a_tick_starts_at_most_its_cap_of_projects(
    monkeypatch: pytest.MonkeyPatch, cap: int, expected: int
) -> None:
    started: list[str] = []

    async def request(_project: Any, slug: str, **_kw: Any) -> bool:
        started.append(slug)
        return True

    async def each(_lock: int, body: Any, *, task: str) -> Any:
        for p in _projects(5):
            await body(p)
        return SimpleNamespace(task=task)

    monkeypatch.setattr(tick_mod.staged_followup, 'request', request)
    monkeypatch.setattr(tick_mod, 'for_each_project', each)
    await tick_mod.tick(now=NOW, cap=cap)
    assert len(started) == expected


@pytest.mark.asyncio
async def test_a_project_that_starts_nothing_does_not_use_the_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    started: list[str] = []

    async def request(_project: Any, slug: str, **_kw: Any) -> bool:
        started.append(slug)
        return slug in {'p3', 'p4'}

    async def each(_lock: int, body: Any, *, task: str) -> Any:
        for p in _projects(5):
            await body(p)

    monkeypatch.setattr(tick_mod.staged_followup, 'request', request)
    monkeypatch.setattr(tick_mod, 'for_each_project', each)
    await tick_mod.tick(now=NOW, cap=2)
    assert started == ['p0', 'p1', 'p2', 'p3', 'p4']


@pytest.mark.asyncio
async def test_a_workspace_is_not_visited(monkeypatch: pytest.MonkeyPatch) -> None:
    async def request(*_a: Any, **_k: Any) -> bool:
        raise AssertionError('a workspace has no faces or text to wait for')

    async def each(_lock: int, body: Any, *, task: str) -> Any:
        for p in _projects(2, kind='workspace'):
            await body(p)

    monkeypatch.setattr(tick_mod.staged_followup, 'request', request)
    monkeypatch.setattr(tick_mod, 'for_each_project', each)
    await tick_mod.tick(now=NOW)
