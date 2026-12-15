"""``GET {P}/train/runs`` pages by keyset: a cursor in, ``next_cursor`` out, every run seen once.

The SQL is covered by ``tests/db/test_training_runs_plans.py`` (pending the wave run); a fake of the
repository read stands in for it here, so what runs is the cursor handling of the service and the route."""

from __future__ import annotations

import contextlib
import datetime as dt
import types
import uuid
from typing import TYPE_CHECKING, Any

from _curation_app import shared_curation_app
from fastapi.testclient import TestClient

from src.routers.curation.train import router as train_router, runs as runs_router
from src.services.training import jobs
from src.services.training.job_models import TrainJobStatus


if TYPE_CHECKING:
    import pytest


URL = '/curation/projects/default/train/runs'
START = dt.datetime(2026, 12, 1, tzinfo=dt.UTC)
# newest first, as the read answers them
RUNS = [
    types.SimpleNamespace(job_id=uuid.UUID(int=n), created_at=START + dt.timedelta(minutes=n))
    for n in range(5, 0, -1)
]


def _client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    @contextlib.asynccontextmanager
    async def session_factory() -> Any:
        class _Session:
            async def run_sync(self, fn: Any) -> Any:
                return fn(None)

        yield _Session()

    @contextlib.asynccontextmanager
    async def project_tx(_session: Any, _project: Any) -> Any:
        yield None

    def list_page(_sync: Any, *, after: Any, limit: int) -> list[Any]:
        rows = RUNS
        if after is not None:
            rows = [r for r in RUNS if (r.created_at, r.job_id) < (after[0], after[1])]
        return rows[:limit]

    monkeypatch.setattr(jobs, 'async_session_factory', lambda: session_factory)
    monkeypatch.setattr(jobs, 'project_tx', project_tx)
    monkeypatch.setattr(jobs, 'current_project_id', lambda: uuid.UUID(int=7))
    monkeypatch.setattr(jobs.runs_repo, 'list_page', list_page)
    monkeypatch.setattr(jobs.runs_repo, 'count', lambda _sync: len(RUNS))
    monkeypatch.setattr(
        jobs, 'to_status', lambda r: TrainJobStatus(job_id=str(r.job_id), state='queued')
    )
    monkeypatch.setattr(runs_router, 'current_project_id', lambda: uuid.UUID(int=7))
    return TestClient(shared_curation_app(train_router))


def test_pages_by_cursor_see_every_run_once(monkeypatch: pytest.MonkeyPatch) -> None:
    client = _client(monkeypatch)
    seen: list[str] = []
    params: dict[str, str | int] = {'limit': 2}
    pages = 0
    while True:
        body = client.get(URL, params=params).json()
        pages += 1
        seen += [i['job_id'] for i in body['items']]
        assert body['total'] == len(RUNS)
        if body['next_cursor'] is None:
            break
        params = {'limit': 2, 'cursor': body['next_cursor']}
    assert pages == 3
    assert seen == [str(r.job_id) for r in RUNS]


def test_a_foreign_cursor_is_400(monkeypatch: pytest.MonkeyPatch) -> None:
    resp = _client(monkeypatch).get(URL, params={'cursor': 'garbage'})
    assert resp.status_code == 400
    assert resp.json()['detail']['error'] == 'cursor_invalid'
