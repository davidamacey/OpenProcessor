"""``GET {P}/ingest/bulk/{run_id}/failures`` pages by keyset: a cursor in, ``next_cursor`` out, every
failed file seen once. The SQL is covered by ``tests/db/test_ingest_failures_plans.py`` (pending the
wave run); a fake of the repository read stands in for it here."""

from __future__ import annotations

import contextlib
import types
import uuid
from typing import TYPE_CHECKING, Any

from _curation_app import shared_curation_app
from fastapi.testclient import TestClient

from src.routers.curation import ingest_bulk
from src.services.curation.bulk_ingest import runs


if TYPE_CHECKING:
    import pytest


RUN = uuid.UUID(int=5)
URL = f'/curation/projects/default/ingest/bulk/{RUN}/failures'
KEYS = [f'/x/{n}.jpg' for n in range(5)]


class _Session:
    async def run_sync(self, fn: Any) -> Any:
        return fn(None)


def _client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    @contextlib.asynccontextmanager
    async def project_tx(_session: Any, _project: Any) -> Any:
        yield None

    def failures(_sync: Any, _source: Any, _job: Any, *, after: Any, limit: int) -> Any:
        rows = [k for k in KEYS if after is None or k > after[0]][:limit]
        return [
            {'k0': k, 'path': k, 'error': 'bad', 'error_kind': 'decode_failed'} for k in rows
        ], len(KEYS)

    async def open_run(_session: Any, _project: Any, _run_id: str) -> Any:
        return types.SimpleNamespace(id=str(RUN), params={'source_id': str(uuid.UUID(int=9))})

    monkeypatch.setattr(runs, 'project_tx', project_tx)
    monkeypatch.setattr(runs.repo, 'failures', failures)
    monkeypatch.setattr(ingest_bulk, 'open_run', open_run)
    monkeypatch.setattr(ingest_bulk, 'current_project_id', lambda: uuid.UUID(int=7))
    app = shared_curation_app(ingest_bulk.router)

    from src.core.db_session import get_db

    async def session() -> Any:
        yield _Session()

    app.dependency_overrides[get_db] = session
    return TestClient(app)


def test_pages_by_cursor_see_every_failure_once(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client(monkeypatch)
    seen: list[str] = []
    params: dict[str, str | int] = {'limit': 2}
    pages = 0
    while True:
        body = client.get(URL, params=params).json()
        pages += 1
        seen += [i['path'] for i in body['items']]
        assert body['total'] == len(KEYS)
        assert 'offset' not in body
        if body['next_cursor'] is None:
            break
        params = {'limit': 2, 'cursor': body['next_cursor']}
    assert pages == 3
    assert seen == KEYS


def test_a_foreign_cursor_is_400(monkeypatch: pytest.MonkeyPatch) -> None:
    resp = _client(monkeypatch).get(URL, params={'cursor': 'garbage'})
    assert resp.status_code == 400
    assert resp.json()['detail']['error'] == 'cursor_invalid'
