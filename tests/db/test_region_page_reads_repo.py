"""The runner of the GET /regions page statements. Runs as the application role against the migrated schema (pending the wave run: needs PostgreSQL 18)."""

from __future__ import annotations

import pytest
from fixtures.job_rows import make_project

from src.db.repos import region_page_reads
from src.db.session import async_session_factory, project_tx


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


@pytest.mark.asyncio
async def test_rows_and_scalar_run_a_bound_statement(pg) -> None:
    project = make_project(pg)
    async with async_session_factory()() as session, project_tx(session, project):
        found = await region_page_reads.rows(session, 'SELECT :n AS n', {'n': 3})
        assert [r[0] for r in found] == [3]
        assert await region_page_reads.scalar(session, 'SELECT :n', {'n': 4}) == 4
