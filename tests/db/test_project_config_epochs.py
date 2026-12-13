"""The config epochs of the live projects are read in one statement. Runs as the application role against the migrated schema (pending the wave run: needs PostgreSQL 18)."""

from __future__ import annotations

import pytest
from fixtures.job_rows import make_project

from src.db.repos import projects
from src.db.session import async_session_factory, deployment_tx


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


@pytest.mark.asyncio
async def test_an_active_project_is_listed_and_a_deleting_one_is_not(pg) -> None:
    make_project(pg, 'sqc2c-live')
    make_project(pg, 'sqc2c-going', status='deleting')
    async with async_session_factory()() as session, deployment_tx(session, 'test'):
        slugs = {row.slug for row in await projects.live_config_epochs(session)}
    assert 'sqc2c-live' in slugs
    assert 'sqc2c-going' not in slugs
