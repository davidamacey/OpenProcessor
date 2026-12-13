"""The run row and the source slugs of a combine run. Runs as the application role against the migrated schema (pending the wave run: needs PostgreSQL 18)."""

from __future__ import annotations

import uuid

import pytest

from src.db.repos import combine_runs
from src.db.session import async_session_factory, deployment_tx


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


@pytest.mark.asyncio
async def test_a_job_without_a_run_has_no_run_and_no_sources(pg) -> None:
    ghost = uuid.uuid4()
    async with async_session_factory()() as session, deployment_tx(session, 'test'):
        assert await combine_runs.find_run(session, ghost) is None
        assert await combine_runs.source_slugs(session, ghost) == []
