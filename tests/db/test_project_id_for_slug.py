"""The project id by slug is read by the unique slug. Runs as the application role against the migrated schema (pending the wave run: needs PostgreSQL 18)."""

from __future__ import annotations

import pytest
from fixtures.job_rows import make_project

from src.db.repos import projects
from src.db.session import async_session_factory, deployment_tx


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


@pytest.mark.asyncio
async def test_a_slug_finds_its_project_and_an_unknown_one_finds_none(pg) -> None:
    project = make_project(pg, 'sqc2c-slug')
    async with async_session_factory()() as session, deployment_tx(session, 'test'):
        assert await projects.id_for_slug(session, 'sqc2c-slug') == project
        assert await projects.id_for_slug(session, 'sqc2c-nobody') is None
