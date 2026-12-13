"""The catalog reads and the batched delete of a project purge. Runs as the application role against the migrated schema (pending the wave run: needs PostgreSQL 18)."""

from __future__ import annotations

import pytest
from fixtures.job_rows import make_project

from src.db.repos import project_purge
from src.db.session import async_session_factory, project_tx


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


@pytest.mark.asyncio
async def test_the_catalog_names_the_owned_tables_and_a_batch_deletes_nothing_in_a_new_project(
    pg,
) -> None:
    project = make_project(pg)
    async with async_session_factory()() as session:
        keys = await project_purge.foreign_keys(session)
        tables = await project_purge.project_id_tables(session)
        await session.rollback()
    assert any(r.parent == 'projects' for r in keys)
    assert 'items' in tables
    async with async_session_factory()() as session, project_tx(session, project):
        deleted = await project_purge.delete_batch(
            session, project, '"project_classes"', 't.project_id = :pid', 10
        )
    assert deleted == 0
