"""``POST /review/new_class_proposals/resolve`` above and below ``OP_BATCH_SYNC_MAX``, and the
``review_resolve_batch`` job body that writes a larger one a chunk at a time.

A batch up to the bound is written by the request; a larger one queues the job (202). The job pages
through ``job_items`` in chunks of ``human.CHUNK``, checkpoints after each, resumes at its checkpoint and
marks the operation ``written`` only when every id has been through. The chunk write is replaced by a
recorder: what a chunk writes for an item is ``tests/curation/test_new_class_resolve.py``, and the
claims against real rows are ``tests/db/test_label_writes.py`` (pending the wave run).
"""

from __future__ import annotations

import asyncio
import uuid
from contextlib import asynccontextmanager
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

from _class_registry_fake import InMemoryRegistry
from fastapi import FastAPI
from fastapi.testclient import TestClient

from curation.query_fakes import QueryFakeOpenSearch, proposal_ids_stand_in
from src.config.curation_accessors import base_curation_config
from src.routers.curation import review_resolve
from src.services.curation import new_class_resolve
from src.services.curation.new_class_resolve import ResolveOutcome, run_resolve_job
from src.services.record.human import CHUNK, PageOutcome


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    import pytest


ITEMS = base_curation_config().items_index
URL = '/curation/projects/default/review/new_class_proposals/resolve'
OP = str(uuid.UUID('00000000-0000-4000-8000-0000000000aa'))


def _ids(count: int) -> list[str]:
    return [f'c{i:05d}' for i in range(count)]


def _client(count: int, monkeypatch: pytest.MonkeyPatch) -> tuple[TestClient, dict[str, Any]]:
    from _curation_app import mount_curation_routers

    from src.core.db_session import get_db
    from src.routers.curation import _raw_opensearch_dep, router as curation_router

    registry = InMemoryRegistry()
    registry.add('widget', group='thing')
    monkeypatch.setattr('src.routers.curation.review_resolve.get_class_registry', lambda: registry)
    docs = {
        i: {
            'crop_id': i,
            'class_source': 'vlm_new_class_pending',
            'vlm_proposed_class': 'sidecar',
            'needs_new_class': True,
        }
        for i in _ids(count)
    }
    seen: dict[str, Any] = {'resolved': [], 'queued': []}

    async def resolve(crop_ids: Any, params: dict[str, Any]) -> ResolveOutcome:
        seen['resolved'].append(list(crop_ids))
        return ResolveOutcome(list(crop_ids), [])

    async def queue(_session: Any, _project: Any, params: dict[str, Any], crop_ids: Any) -> Any:
        seen['queued'].append(list(crop_ids))
        return SimpleNamespace(id=uuid.UUID(int=7), status='queued')

    monkeypatch.setattr(review_resolve, 'current_project_id', lambda: uuid.UUID(int=1))
    monkeypatch.setattr(review_resolve, 'resolve_items', resolve)
    monkeypatch.setattr(review_resolve, 'queue_resolve_job', queue)
    app = FastAPI()
    mount_curation_routers(app, curation_router)
    fake = QueryFakeOpenSearch({ITEMS: docs})
    app.dependency_overrides[_raw_opensearch_dep] = lambda: fake
    app.dependency_overrides[get_db] = lambda: None
    monkeypatch.setattr(review_resolve, '_pending_crop_ids', proposal_ids_stand_in(fake, ITEMS))
    return TestClient(app), {'widget': registry.load().classes[0].class_id, **seen}


def _resolve(client: TestClient, class_id: int, *, dry_run: bool = False) -> Any:
    return client.post(
        URL, json={'label': 'sidecar', 'class_id': class_id}, params={'dry_run': dry_run}
    )


def test_a_batch_under_the_bound_is_written_by_the_request_in_one_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, seen = _client(100, monkeypatch)
    resp = _resolve(client, seen['widget'])

    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert (body['matched'], body['updated'], body['skipped']) == (100, 100, [])
    assert [sorted(ids) for ids in seen['resolved']] == [_ids(100)]
    assert seen['queued'] == []


def test_a_batch_over_the_bound_queues_the_job_and_writes_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    client, seen = _client(501, monkeypatch)
    resp = _resolve(client, seen['widget'])

    assert resp.status_code == 202, resp.text
    assert resp.json() == {'job_id': str(uuid.UUID(int=7)), 'status': 'queued'}
    assert seen['resolved'] == []
    assert [len(ids) for ids in seen['queued']] == [501]


def test_the_sync_bound_is_the_environment_setting(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_BATCH_SYNC_MAX', '5')
    client, seen = _client(6, monkeypatch)
    assert _resolve(client, seen['widget'], dry_run=True).json()['matched'] == 6  # never queues
    assert seen['queued'] == []
    assert _resolve(client, seen['widget']).status_code == 202


class JobWorld:
    """The job's surroundings, replaced: its id list, the chunk write, the operation row."""

    def __init__(self, monkeypatch: pytest.MonkeyPatch, ids: list[str]) -> None:
        self.ids = ids
        self.pages: list[list[str]] = []
        self.saved: list[dict[str, Any]] = []
        self.skip: set[str] = set()
        self.checkpoints: list[dict[str, Any]] = []
        monkeypatch.setattr(new_class_resolve, 'current_project_id', lambda: uuid.UUID(int=1))
        monkeypatch.setattr(new_class_resolve.job_items, 'read_items', self.read_items)
        monkeypatch.setattr(new_class_resolve, 'write_page', self.write_page)
        monkeypatch.setattr(new_class_resolve, 'save_label_operation', self.save)
        monkeypatch.setattr(new_class_resolve, 'async_session_factory', lambda: self.factory)
        monkeypatch.setattr(new_class_resolve, 'project_tx', self.tx)

    async def read_items(self, _session: Any, _job: Any, *, start: int, limit: int) -> list[str]:
        return self.ids[start : start + limit]

    async def write_page(
        self, _project: Any, op_id: str, _build_for: Any, page: list[str]
    ) -> PageOutcome:
        assert op_id == OP
        self.pages.append(list(page))
        return PageOutcome(
            tuple(i for i in page if i not in self.skip),
            tuple(i for i in page if i in self.skip),
            (),
        )

    async def save(self, _s: Any, _p: Any, op_id: uuid.UUID, **kw: Any) -> None:
        self.saved.append({'op_id': str(op_id), **kw})

    @asynccontextmanager
    async def tx(self, session: Any, _project: Any) -> AsyncIterator[Any]:
        yield session

    @asynccontextmanager
    async def _session(self) -> AsyncIterator[Any]:
        yield object()

    def factory(self) -> Any:
        return self._session()

    def ctx(self, *, resume: dict[str, Any] | None = None, cancel_after: int | None = None) -> Any:
        world = self

        async def checkpoint(data: dict[str, Any]) -> None:
            world.checkpoints.append(data)

        async def progress(*_a: Any) -> None:
            return None

        return SimpleNamespace(
            params={
                'op_id': OP,
                'total': len(self.ids),
                'label': 'sidecar',
                'class_id': 4,
                'class_name': 'car',
                'label_source': 'human',
                'created': False,
            },
            resume_from=resume,
            job_id=uuid.UUID(int=9),
            session=self._session,
            cancelled=lambda: cancel_after is not None and len(world.pages) >= cancel_after,
            checkpoint=checkpoint,
            progress=progress,
        )


def test_the_job_writes_a_chunk_per_page_checkpoints_and_closes_the_operation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    world = JobWorld(monkeypatch, _ids(2 * CHUNK + 500))
    world.skip = {'c00003'}
    result = asyncio.run(run_resolve_job(world.ctx()))

    assert [len(p) for p in world.pages] == [CHUNK, CHUNK, 500]
    assert [c['done'] for c in world.checkpoints] == [CHUNK, 2 * CHUNK, 2 * CHUNK + 500]
    assert result['complete'] is True
    assert (result['matched'], result['updated'], result['skipped']) == (2500, 2499, ['c00003'])
    [closed] = world.saved
    assert (closed['op_id'], closed['status']) == (OP, 'written')
    assert closed['params']['count'] == 2499
    assert closed['params']['label'] == 'sidecar'


def test_a_resumed_job_continues_at_its_checkpoint(monkeypatch: pytest.MonkeyPatch) -> None:
    world = JobWorld(monkeypatch, _ids(CHUNK + 10))
    resume = {'done': CHUNK, 'updated_ids': _ids(CHUNK), 'skipped': []}
    result = asyncio.run(run_resolve_job(world.ctx(resume=resume)))

    assert world.pages == [_ids(CHUNK + 10)[CHUNK:]]
    assert result['updated'] == CHUNK + 10
    assert result['complete'] is True


def test_a_cancelled_job_leaves_the_operation_open(monkeypatch: pytest.MonkeyPatch) -> None:
    world = JobWorld(monkeypatch, _ids(2 * CHUNK))
    result = asyncio.run(run_resolve_job(world.ctx(cancel_after=1)))

    assert len(world.pages) == 1
    assert result['complete'] is False
    assert world.saved == []
