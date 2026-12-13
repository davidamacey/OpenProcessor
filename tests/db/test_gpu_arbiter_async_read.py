"""The async read of the arbiter document answers None before anything wrote it. Runs as the application role against the migrated schema (pending the wave run: needs PostgreSQL 18)."""

from __future__ import annotations

import pytest
from fixtures.job_rows import sql

from src.db.repos import gpu_arbiter
from src.db.session import async_session_factory, deployment_tx
from src.domain import gpu_arbiter_state as state


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


@pytest.mark.asyncio
async def test_the_document_reads_none_until_written(pg) -> None:
    sql(pg, 'DELETE FROM deployment_settings WHERE key = %s', state.KEY)
    async with async_session_factory()() as session, deployment_tx(session, 'test'):
        assert await gpu_arbiter.read_value_async(session) is None
