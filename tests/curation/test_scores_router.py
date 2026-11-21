"""Tests for POST /curation/scores/compute + status/cancel/coverage.

The job itself (queue, busy, run) is covered by ``tests/curation/jobs_a``; these tests drive the
routes with the job seam (``scores_job.start``, ``latest_job``, ``cancel_latest``) replaced.
"""

from __future__ import annotations

from types import SimpleNamespace
from unittest.mock import AsyncMock

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient


@pytest.fixture
def app_client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    from src.core.db_session import get_db
    from src.routers.curation import router as curation_router

    monkeypatch.setenv('OP_SCORES_ENABLED', '1')
    monkeypatch.setattr(
        'src.services.curation.index_bootstrap.ensure_indexes', AsyncMock(return_value=None)
    )
    monkeypatch.setattr('src.routers.curation.scores.current_project_id', lambda: 'project-id')

    app = FastAPI()
    from _curation_app import mount_curation_routers

    mount_curation_routers(app, curation_router)

    async def no_database():
        yield None

    app.dependency_overrides[get_db] = no_database

    return TestClient(app)


def _job_seam(monkeypatch: pytest.MonkeyPatch, latest) -> AsyncMock:
    start = AsyncMock()
    monkeypatch.setattr('src.services.curation.item_scores.job.start', start)
    monkeypatch.setattr(
        'src.services.curation.latest_job.latest_job', AsyncMock(return_value=latest)
    )
    return start


def _queued_view() -> SimpleNamespace:
    return SimpleNamespace(
        id='j1',
        status='queued',
        started_at=None,
        finished_at=None,
        error_message=None,
        params={'scorers': ['uniqueness']},
        progress={},
        result=None,
    )


def test_compute_queues_the_job_and_answers_202_with_its_state(
    app_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    start = _job_seam(monkeypatch, _queued_view())
    r = app_client.post(
        '/curation/projects/default/scores/compute', json={'scorers': ['uniqueness']}
    )
    assert r.status_code == 202, r.text
    assert (r.json()['job_id'], r.json()['status']) == ('j1', 'queued')
    assert start.await_args is not None
    assert start.await_args.args[1:] == ('project-id', ['uniqueness'])


def test_status_reflects_the_newest_job(
    app_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _job_seam(monkeypatch, _queued_view())
    r = app_client.get('/curation/projects/default/scores/status')
    assert r.json()['scorers'] == ['uniqueness']
    assert r.json()['status'] == 'queued'


def test_status_idle_with_no_job(app_client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    _job_seam(monkeypatch, None)
    r = app_client.get('/curation/projects/default/scores/status')
    assert r.status_code == 200
    assert r.json()['status'] == 'idle'


def test_cancel_reports_whether_a_job_was_cancelled(
    app_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _job_seam(monkeypatch, _queued_view())
    cancel = AsyncMock(return_value=True)
    monkeypatch.setattr('src.services.curation.latest_job.cancel_latest', cancel)
    r = app_client.post('/curation/projects/default/scores/cancel')
    assert r.json()['cancelled'] is True
    cancel.assert_awaited_once()


def test_unknown_scorer_400(app_client: TestClient) -> None:
    r = app_client.post(
        '/curation/projects/default/scores/compute', json={'scorers': ['not_a_real_scorer']}
    )
    assert r.status_code == 400
    assert 'not_a_real_scorer' in r.json()['detail']


def test_disabled_when_flag_off_400(
    app_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv('OP_SCORES_ENABLED', raising=False)
    r = app_client.post(
        '/curation/projects/default/scores/compute', json={'scorers': ['uniqueness']}
    )
    assert r.status_code == 400
    assert 'disabled' in r.json()['detail']


def test_coverage_reports_per_kind_counts_from_the_record(
    app_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def tx(_session, _project):
        yield

    async def totals(_session, ids):
        return {ids[0]: SimpleNamespace(items=100, holdout=5)}

    async def counts(_session, _project):
        return {'uniqueness': 7, 'mistakenness': 3}

    monkeypatch.setattr('src.db.session.project_tx', tx)
    monkeypatch.setattr('src.db.repos.project_counts.project_totals', totals)
    monkeypatch.setattr('src.db.repos.score_reads.scored_counts', counts)

    r = app_client.get('/curation/projects/default/scores/coverage')
    assert r.status_code == 200
    coverage = r.json()['coverage']
    assert set(coverage) == {'uniqueness', 'mistakenness'}
    assert coverage['uniqueness']['n_scored'] == 7
    assert coverage['uniqueness']['field'] == 'uniqueness_score'
    assert coverage['uniqueness']['total'] == 100
    assert coverage['uniqueness']['pct'] == 7.0
    assert coverage['mistakenness']['n_scored'] == 3


def test_coverage_of_an_empty_project_is_zero_not_a_division(
    app_client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from contextlib import asynccontextmanager

    @asynccontextmanager
    async def tx(_session, _project):
        yield

    async def totals(_session, ids):
        return {ids[0]: SimpleNamespace(items=0, holdout=0)}

    async def counts(_session, _project):
        return {}

    monkeypatch.setattr('src.db.session.project_tx', tx)
    monkeypatch.setattr('src.db.repos.project_counts.project_totals', totals)
    monkeypatch.setattr('src.db.repos.score_reads.scored_counts', counts)

    coverage = app_client.get('/curation/projects/default/scores/coverage').json()['coverage']
    assert coverage['uniqueness'] == {
        'field': 'uniqueness_score',
        'n_scored': 0,
        'total': 0,
        'pct': 0.0,
    }


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
