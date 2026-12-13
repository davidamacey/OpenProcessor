"""The training and promotion facts the workflow checklist reads. Runs as the application role against the migrated schema (pending the wave run: needs PostgreSQL 18)."""

from __future__ import annotations

import pytest
from fixtures.job_rows import make_project

from src.db.repos import workflow_reads
from src.db.session import async_session_factory, project_tx


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


@pytest.mark.asyncio
async def test_a_new_project_has_no_run_and_no_promotion(pg) -> None:
    project = make_project(pg)
    async with async_session_factory()() as session, project_tx(session, project):
        assert await workflow_reads.finished_run_classes(session, project) == []
        assert await workflow_reads.count_training_runs(session, project) == 0
        assert await workflow_reads.has_live_promotion(session, project) is False
