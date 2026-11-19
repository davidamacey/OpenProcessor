"""The project lookup of ``POST /internal/ingest/v1/uploaded`` on the production role.

``project_indexes`` is row-level secured and ``op_scope_project()`` raises ``scope_not_set`` the
first time a row is checked against an unset scope. A project with no index rows never reaches that
check, so a test that seeds a bare ``projects`` row (``make_project``) cannot see a read that opens
no scope. ``make_project`` now writes the index rows a real project has from creation.
"""

from __future__ import annotations

import uuid

import psycopg
import pytest
from fixtures.job_rows import make_project
from fixtures.postgres import install_scope_guard, remove_scope_guard
from sqlalchemy.exc import DBAPIError

from src.db.repos import projects as repo
from src.db.session import async_session_factory
from src.services.projects.store import slug_for_key


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


def _project_with_indexes(pg) -> tuple[str, int]:
    slug = f'us{uuid.uuid4().hex[:8]}'
    project = make_project(pg, slug)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute('SELECT lock_key FROM projects WHERE id = %s', (project,)).fetchone()
    assert row is not None
    return slug, int(row[0])


@pytest.mark.asyncio
async def test_a_bare_session_is_refused_for_a_project_that_has_index_rows(pg_env) -> None:
    """Why the old lookup passed here and failed in production: with index rows the bare read raises."""
    _, key = _project_with_indexes(pg_env)
    remove_scope_guard()  # the test guard would refuse first; this asserts the database's own error
    try:
        async with async_session_factory()() as session:
            with pytest.raises(DBAPIError, match='scope_not_set'):
                await repo.get_by_lock_key(session, key)
    finally:
        install_scope_guard()


@pytest.mark.asyncio
async def test_the_slug_of_a_key_is_read_in_a_scope_of_its_own(pg_env) -> None:
    slug, key = _project_with_indexes(pg_env)
    assert await slug_for_key(key) == slug
    assert await slug_for_key(2**31 - 1) is None
