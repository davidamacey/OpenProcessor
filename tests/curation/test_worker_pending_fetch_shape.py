"""The region/cascade worker pushes in-flight exclusion into its SQL poll (``crop_id = ANY``)
instead of over-fetching ``batch_size + len(in_flight)`` rows and filtering in Python. (The VLM
worker's statement is ``tests/curation/test_vlm_work_selection_text.py``.)"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import Any

import pytest
from sqlalchemy.dialects import postgresql

from src.db.repos.region_results import pending_region_statement


PROJECT = uuid.UUID('01a1f653-62b8-76b4-966a-c935b412020a')


# =============================================================================
# Region/cascade worker: the poll statement and what _fetch_pending asks of it
# =============================================================================


def _sql(statement: Any) -> str:
    return str(statement.compile(dialect=postgresql.psycopg.dialect()))


def test_cascade_worker_poll_is_one_project_scoped_key_ordered_limited_statement() -> None:
    sql = _sql(pending_region_statement(PROJECT, limit=64))
    assert 'item_region_results.project_id =' in sql
    assert 'ORDER BY item_region_results.item_key' in sql
    assert 'LIMIT' in sql
    # The pending statuses are written into the statement so the partial index matches.
    assert 'item_region_results.status IN' in sql


def test_cascade_worker_poll_pushes_in_flight_exclusion_server_side() -> None:
    busy = _sql(pending_region_statement(PROJECT, limit=64, busy=['0' * 32, '1' * 32]))
    free = _sql(pending_region_statement(PROJECT, limit=64))
    assert 'items.crop_id = ANY' in busy
    assert 'items.crop_id = ANY' not in free


def test_cascade_worker_poll_reads_the_stored_boxes_in_the_same_statement() -> None:
    sql = _sql(pending_region_statement(PROJECT, limit=64))
    assert 'region_boxes.item_key = page.item_key' in sql
    assert 'region_boxes.import_id IS NULL' in sql


def test_cascade_worker_poll_reads_the_run_verify_of_a_live_assist_job_not_yet_spent() -> None:
    """The per-item choice is the ``verify`` param of the project's non-terminal, started assist
    job that lists the item in ``job_items``, and a region write after the job's start spends it."""
    statement = pending_region_statement(PROJECT, limit=64)
    sql = _sql(statement)
    assert 'jobs.params ->> ' in sql
    assert 'JOIN job_items ON job_items.job_id = jobs.id' in sql
    assert 'jobs.project_id =' in sql
    assert 'jobs.kind =' in sql
    assert 'jobs.status IN' in sql
    assert 'jobs.started_at IS NOT NULL' in sql
    # the item's wire id is a column of the page, so the probe of job_items is a plain column
    # equality: ``replace`` is not leakproof and cannot be an index condition under row-level security
    assert 'replace(CAST(items.crop_id AS TEXT), ' in sql
    assert 'job_items.item_id = page.wire_id' in sql
    assert 'page.detected_at <= jobs.started_at' in sql
    params = statement.compile(dialect=postgresql.psycopg.dialect()).params
    assert 'assist_run' in params.values()
    assert 'verify' in params.values()
    live = {'queued', 'running', 'paused', 'cancelling'}
    assert any(set(v) == live for v in params.values() if isinstance(v, list)), params


@pytest.mark.asyncio
async def test_cascade_worker_fetch_pending_asks_for_the_batch_and_the_exclusions(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from scripts.curation.worker import cascade

    asked: dict[str, Any] = {}

    async def poll(_session: Any, project: Any, **kwargs: Any) -> list[Any]:
        asked.update(project=project, **kwargs)
        return []

    @asynccontextmanager
    async def tx(session: Any, _project: Any):
        yield session

    @asynccontextmanager
    async def session():
        yield object()

    monkeypatch.setattr(cascade, 'pending_region_items', poll)
    monkeypatch.setattr(cascade, 'project_tx', tx)
    monkeypatch.setattr(cascade, 'async_session_factory', lambda: lambda: session())
    monkeypatch.setattr(cascade, 'current_project_id', lambda: PROJECT)
    assert await cascade._fetch_pending(batch_size=64, exclude_ids=['x1']) == []
    assert asked['project'] == PROJECT
    assert asked['limit'] == 64
    assert asked['busy'] == ['x1']


if __name__ == '__main__':
    pytest.main([__file__, '-v'])
