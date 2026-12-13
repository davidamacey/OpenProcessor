"""The grouped reads of jobs behind the queue gauges. Runs as the application role against the migrated schema (pending the wave run: needs PostgreSQL 18)."""

from __future__ import annotations

import pytest

from src.db.repos import job_stats_reads
from src.db.session import async_session_factory, deployment_tx


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


@pytest.mark.asyncio
async def test_the_three_groupings_answer(pg) -> None:
    async with async_session_factory()() as session, deployment_tx(session, 'test'):
        counts, oldest, failed = await job_stats_reads.read_job_gauges(session)
    assert all(status in job_stats_reads.STATUSES for _kind, status in counts)
    assert isinstance(oldest, dict)
    assert isinstance(failed, dict)
