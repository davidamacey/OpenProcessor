"""The project lookup of ``POST /internal/ingest/v1/uploaded`` on the production role.

``class_registries`` is row-level secured and ``op_scope_project()`` raises ``scope_not_set`` the
first time a row is checked against an unset scope. The lookup by lock key reads the ``projects``
row only, so it opens no scope and touches no secured table. ``make_project`` writes the registry
row a real project has, so a read that did reach a secured table would fail here.
"""

from __future__ import annotations

import uuid

import psycopg
import pytest
from fixtures.job_rows import make_project
from fixtures.postgres import install_scope_guard, remove_scope_guard

from src.db.repos import projects as repo
from src.db.session import async_session_factory
from src.services.projects.store import slug_for_key


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


def _project(pg) -> tuple[str, int]:
    slug = f'us{uuid.uuid4().hex[:8]}'
    project = make_project(pg, slug)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute('SELECT lock_key FROM projects WHERE id = %s', (project,)).fetchone()
    assert row is not None
    return slug, int(row[0])


@pytest.mark.asyncio
async def test_a_bare_session_reads_the_project_by_key_without_a_secured_table(pg_env) -> None:
    """The database's own error would be ``scope_not_set`` if the lookup touched a secured table."""
    slug, key = _project(pg_env)
    remove_scope_guard()  # the test guard would refuse first; this asserts the database's own error
    try:
        async with async_session_factory()() as session:
            row = await repo.get_by_lock_key(session, key)
    finally:
        install_scope_guard()
    assert row is not None
    assert row.slug == slug


@pytest.mark.asyncio
async def test_the_slug_of_a_key_is_read_in_a_scope_of_its_own(pg_env) -> None:
    slug, key = _project(pg_env)
    assert await slug_for_key(key) == slug
    assert await slug_for_key(2**31 - 1) is None
