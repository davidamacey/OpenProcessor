"""Both the VLM worker (``must_not: {ids: ...}``) and the region/cascade worker (``crop_id = ANY``
in its SQL poll) push in-flight exclusion server-side
instead of over-fetching ``batch_size + len(in_flight)`` docs and
filtering in Python, set ``track_total_hits: False``, sort with a
``crop_id`` tiebreaker, and (VLM worker only) merge what used to be 5
separate ``term`` clauses on ``class_source`` into one ``terms`` clause.
"""

from __future__ import annotations

import uuid
from contextlib import asynccontextmanager
from typing import Any

import pytest
from sqlalchemy.dialects import postgresql

from scripts.curation import vlm_pending
from src.db.repos.region_results import pending_region_statement


PROJECT = uuid.UUID('01a1f653-62b8-76b4-966a-c935b412020a')


# =============================================================================
# VLM worker — _build_pending_query / fetch_pending_ids
# =============================================================================


def _count_term_clauses_on_field(query: Any, field: str) -> int:
    n = 0
    if isinstance(query, dict):
        if 'term' in query and field in query['term']:
            n += 1
        for v in query.values():
            n += _count_term_clauses_on_field(v, field)
    elif isinstance(query, list):
        for v in query:
            n += _count_term_clauses_on_field(v, field)
    return n


def test_vlm_worker_class_source_exclusions_are_one_terms_clause() -> None:
    query = vlm_pending._build_pending_query(0.8, vector_field='pe_embedding')
    must_not = query['bool']['must_not']
    # No separate `term` clauses on class_source left.
    assert _count_term_clauses_on_field(must_not, 'class_source') == 0
    terms_clause = next(
        c['terms']['class_source']
        for c in must_not
        if 'terms' in c and 'class_source' in c.get('terms', {})
    )
    assert set(terms_clause) == {
        'vlm',
        'classifier_vlm_agreement',
        'cluster_majority_agreement',
        'assist_propagated',
        'vlm_unmatched',
        'vlm_new_class_pending',
    }


def test_vlm_worker_build_pending_query_pushes_exclude_ids_server_side() -> None:
    query = vlm_pending._build_pending_query(
        0.8, exclude_ids=['a', 'b'], vector_field='pe_embedding'
    )
    must_not = query['bool']['must_not']
    assert {'ids': {'values': ['a', 'b']}} in must_not


def test_vlm_worker_build_pending_query_omits_ids_clause_when_no_exclusions() -> None:
    query = vlm_pending._build_pending_query(0.8, vector_field='pe_embedding')
    must_not = query['bool']['must_not']
    assert not any('ids' in c for c in must_not)


@pytest.mark.asyncio
async def test_vlm_worker_fetch_pending_ids_query_shape() -> None:
    captured: dict[str, Any] = {}

    class _StubSearch:
        async def search(self, *, index: str, body: dict[str, Any]) -> dict[str, Any]:
            captured['index'] = index
            captured['body'] = body
            return {'hits': {'hits': [{'_id': 'c1'}, {'_id': 'c2'}]}}

        async def get(self, *, index: str, id: str) -> dict[str, Any]:
            raise RuntimeError('404 not found: no settings document (default VLM policy)')

    from src.services.curation.vlm_scope import ScopeCache

    ids = await vlm_pending.fetch_pending_ids(
        _StubSearch(),
        slug='default',
        scope_cache=ScopeCache(),
        batch_size=64,
        classifier_skip_conf=0.8,
        exclude_ids=['x1', 'x2'],
    )
    # The bound project's own items index, never a literal.
    from src.config.curation_accessors import items_index

    assert captured['index'] == items_index()
    assert ids == ['c1', 'c2']
    body = captured['body']
    # Ids come back; the source holds only what counts the item's nested documents.
    assert body['_source'] == ['region_boxes.box_id', 'assist']
    assert 'stored_fields' not in body
    assert body['track_total_hits'] is False
    assert body['sort'] == [
        {'created_at': {'order': 'asc', 'unmapped_type': 'date'}},
        {'crop_id': 'asc'},
    ]
    assert {'ids': {'values': ['x1', 'x2']}} in body['query']['bool']['must_not']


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
    assert 'region_boxes.item_key = item_region_results.item_key' in sql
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
    assert 'job_items.item_id = replace(CAST(items.crop_id AS TEXT), ' in sql
    assert 'item_region_results.detected_at <= jobs.started_at' in sql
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
