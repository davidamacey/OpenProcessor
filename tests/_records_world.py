"""A migrated database with the bound ``default`` project backed by a real ``projects`` row.

Load the fixtures with ``pytest_plugins = ['_records_world']`` in a test module;
the module must carry ``pytestmark = pytest.mark.db``. The conftest registry stub serves the same
``DEFAULT_RECORD`` object that every request binds, so setting its ``id`` makes a route see the
project's uuid.
"""

from __future__ import annotations

import asyncio
import uuid
from typing import TYPE_CHECKING

import psycopg
import pytest
import pytest_asyncio


if TYPE_CHECKING:
    from collections.abc import AsyncIterator

    from sqlalchemy.ext.asyncio import AsyncSession


def project_lock_key(pg, project: uuid.UUID) -> int:
    """``projects.lock_key`` of the row: the integer the native services name the project by."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute('SELECT lock_key FROM projects WHERE id = %s', (project,)).fetchone()
    assert row is not None
    return row[0]


def make_project_row(pg, slug: str) -> uuid.UUID:
    project = uuid.uuid4()
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('INSERT INTO project_slugs (slug) VALUES (%s)', (slug,))
        conn.execute(
            'INSERT INTO projects (id, slug, display_name, status, index_prefix, storage_prefix, '
            "model_prefix, mlflow_experiment, created_by) VALUES (%s, %s, %s, 'active', %s, %s, %s, %s, 'test')",
            (project, slug, slug, f'{slug}__', f'projects/{slug}', f'{slug}__', slug),
        )
    return project


async def _create_vector_tables(lock_key: int, project: uuid.UUID) -> None:
    from src.db.repos.embedding_spaces import list_spaces
    from src.services.embedding_spaces.ddl import create_space_tables
    from src.services.projects.store import run_repo

    spaces = await run_repo('read the spaces of a test project', list_spaces, project)
    await create_space_tables(lock_key, spaces)


@pytest.fixture
def world(
    pg_env, bound_async_engine, api_async_engine, monkeypatch: pytest.MonkeyPatch
) -> uuid.UUID:
    """The bound project's id, with its row in the database.

    Services called from the test use the bound engine, the app driven through ``TestClient`` the
    API engine double.
    """
    from fixtures.job_rows import seed_default_spaces

    from src.config.project_context import current_project
    from src.services.embedding_spaces import resolve

    slug = f'default-{uuid.uuid4().hex[:8]}'
    project = make_project_row(pg_env, slug)
    # code that resolves a vector field (the item filter, stats, export) reads the project's
    # default spaces from the database by slug and fails closed without them
    seed_default_spaces(pg_env, project)
    lock_key = project_lock_key(pg_env, project)
    # the embedding counts of the dashboard and the review rail read the primary space's vector table
    asyncio.run(_create_vector_tables(lock_key, project))
    resolve.clear_cache()
    record = current_project().record
    monkeypatch.setattr(record, 'id', project, raising=False)
    # bound_project_id() resolves the record's slug through the projects table
    monkeypatch.setattr(record, 'slug', slug, raising=False)
    # the engine names the project's derived files by its key
    monkeypatch.setattr(record, 'lock_key', lock_key, raising=False)
    return project


@pytest_asyncio.fixture
async def session(world) -> AsyncIterator[AsyncSession]:
    from src.db.session import async_session_factory

    async with async_session_factory()() as s:
        yield s
