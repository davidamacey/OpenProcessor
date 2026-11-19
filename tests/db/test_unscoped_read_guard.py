"""The db tier's guard: a statement on a row-level-secured table needs a scope, whatever the rows are.

PostgreSQL evaluates a policy per row, so an unscoped read of an EMPTY table passes and the same
code fails in production once a project has data. ``fixtures.postgres`` installs a
``before_cursor_execute`` listener that refuses such a statement from an engine the app builds.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

import psycopg
import pytest
from fixtures.job_rows import make_project
from fixtures.postgres import UnscopedReadError, install_scope_guard, remove_scope_guard
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from src.config.projects import new_project_names
from src.db.repos import projects as repo
from src.db.session import (
    async_session_factory,
    core_tx,
    deployment_tx,
    project_tx,
    sync_deployment_tx,
    sync_project_tx,
    sync_session_factory,
)


if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = pytest.mark.db

_PROTECTED_READ = text('SELECT count(*) FROM project_indexes')


@pytest.fixture
def without_guard() -> Iterator[None]:
    remove_scope_guard()
    try:
        yield
    finally:
        install_scope_guard()


@pytest.mark.asyncio
async def test_an_unscoped_read_of_an_empty_protected_table_is_refused(bound_async_engine) -> None:
    async with async_session_factory()() as session:
        with pytest.raises(UnscopedReadError, match=r"'project_indexes'"):
            await session.execute(_PROTECTED_READ)


@pytest.mark.asyncio
async def test_the_error_names_the_application_module_that_read(pg_env, bound_async_engine) -> None:
    project = make_project(pg_env)
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        row = conn.execute('SELECT lock_key FROM projects WHERE id = %s', (project,)).fetchone()
    assert row is not None
    async with async_session_factory()() as session:
        with pytest.raises(UnscopedReadError, match=r'src\.db\.repos\.projects:\d+'):
            await repo.get_by_lock_key(session, int(row[0]))


def test_make_project_writes_the_index_rows_a_real_project_has(pg) -> None:
    project = make_project(pg, 'gfproj')
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        rows = conn.execute(
            'SELECT role, index_name FROM project_indexes WHERE project_id = %s ORDER BY role',
            (project,),
        ).fetchall()
    assert rows == [
        (role, name) for role, name in sorted(new_project_names('gfproj').indexes.items())
    ]


@pytest.mark.asyncio
async def test_without_the_listener_the_same_read_passes_on_the_empty_table(
    pg_env, bound_async_engine, without_guard
) -> None:
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        conn.execute('DELETE FROM project_indexes')
    async with async_session_factory()() as session:
        assert (await session.execute(_PROTECTED_READ)).scalar_one() == 0


@pytest.mark.asyncio
async def test_a_read_inside_each_scope_helper_passes(bound_async_engine) -> None:
    project = uuid.uuid4()
    factory = async_session_factory()
    async with factory() as session, project_tx(session, project):
        await session.execute(_PROTECTED_READ)
    async with factory() as session, deployment_tx(session, 'guard test'):
        await session.execute(_PROTECTED_READ)
    async with factory() as session, core_tx(session, 'guard test'):
        await session.execute(_PROTECTED_READ)


@pytest.mark.asyncio
async def test_the_scope_holds_after_a_commit_and_the_auto_begin_after_it(
    bound_async_engine,
) -> None:
    async with async_session_factory()() as session, project_tx(session, uuid.uuid4()):
        await session.execute(text('SELECT 1'))
        await session.commit()
        await session.execute(_PROTECTED_READ)


@pytest.mark.asyncio
async def test_a_connection_opened_beside_the_session_has_no_scope(bound_async_engine) -> None:
    async with (
        async_session_factory()() as session,
        project_tx(session, uuid.uuid4()),
        bound_async_engine.connect() as raw,
    ):
        with pytest.raises(UnscopedReadError):
            await raw.execute(_PROTECTED_READ)


@pytest.mark.asyncio
async def test_a_statement_on_an_unprotected_table_needs_no_scope(bound_async_engine) -> None:
    async with async_session_factory()() as session:
        await session.execute(text('SELECT 1'))
        await session.execute(text('SELECT count(*) FROM alembic_version'))


def test_the_sync_engine_of_a_job_child_is_guarded_too(pg_env) -> None:
    factory = sync_session_factory()
    with factory() as session, pytest.raises(UnscopedReadError, match=r"'project_indexes'"):
        session.execute(_PROTECTED_READ)
    with factory() as session, sync_project_tx(session, uuid.uuid4()):
        session.execute(_PROTECTED_READ)
    with factory() as session, sync_deployment_tx(session, 'guard test'):
        session.execute(_PROTECTED_READ)


def test_an_engine_the_test_builds_is_not_guarded(pg) -> None:
    """The row-level-security tests drive the policy itself: the database refuses, not the guard."""
    make_project(pg)
    engine = pg.engine('app')
    try:
        with engine.connect() as conn, pytest.raises(DBAPIError, match='scope_not_set'):
            conn.execute(_PROTECTED_READ)
    finally:
        engine.dispose()
