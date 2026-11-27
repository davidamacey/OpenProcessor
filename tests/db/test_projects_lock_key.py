"""``get_by_lock_key``: the row for a key, ``None`` for an unknown key, and the unique index serves it."""

from __future__ import annotations

import uuid

import psycopg
import pytest
from _app_plan import app_explain
from fixtures.job_rows import make_project
from sqlalchemy import event

from src.db.repos import projects as repo
from src.db.session import async_session_factory, deployment_tx


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


def _lock_key_of(pg, project: uuid.UUID) -> int:
    """The key of a project (``make_project`` writes its index rows, so a read without a scope
    fails here as it does in production)."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute('SELECT lock_key FROM projects WHERE id = %s', (project,)).fetchone()
    assert row is not None
    return int(row[0])


@pytest.mark.asyncio
async def test_the_row_of_a_known_key_and_none_for_an_unknown_key(pg_env) -> None:
    slug = f'lk{uuid.uuid4().hex[:8]}'
    project = make_project(pg_env, slug)
    key = _lock_key_of(pg_env, project)

    async with async_session_factory()() as session, deployment_tx(session, 'test'):
        found = await repo.get_by_lock_key(session, key)
        missing = await repo.get_by_lock_key(session, 2**31 - 1)

    assert found is not None
    assert (found.id, found.slug, found.lock_key) == (project, slug, key)
    assert missing is None


@pytest.mark.asyncio
async def test_the_lookup_uses_the_unique_index_not_a_sequential_scan(pg_env) -> None:
    """The statement the repository really sends, captured and run under EXPLAIN."""
    key = _lock_key_of(pg_env, make_project(pg_env))
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        # a deployment of 20,000 projects
        conn.execute(
            "INSERT INTO project_slugs (slug) SELECT 'bulk-' || g FROM generate_series(1, 20000) g"
        )
        conn.execute(
            'INSERT INTO projects (id, slug, display_name, status, storage_prefix, '
            "model_prefix, mlflow_experiment, created_by) SELECT gen_random_uuid(), 'bulk-' || g, "
            "'bulk-' || g, 'active', 'projects/bulk-' || g, "
            "'bulk-' || g || '__', 'bulk-' || g, 'test' FROM generate_series(1, 20000) g"
        )
        conn.execute('ANALYZE projects')

    sent: list[tuple[str, dict]] = []

    def capture(_conn, _cursor, statement, parameters, _context, _many) -> None:
        if 'FROM projects' in statement and 'lock_key' in statement:
            sent.append((statement, dict(parameters)))

    async with async_session_factory()() as session, deployment_tx(session, 'test'):
        engine = session.get_bind()
        event.listen(engine, 'before_cursor_execute', capture)
        try:
            await repo.get_by_lock_key(session, key)
        finally:
            event.remove(engine, 'before_cursor_execute', capture)

    assert len(sent) == 1, sent
    statement, parameters = sent[0]
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        plan = '\n'.join(r[0] for r in app_explain(conn, 'EXPLAIN ' + statement, parameters))
    assert 'uq_projects_lock_key' in plan, plan
    assert 'Seq Scan' not in plan, plan
