"""The digests the upload sweep keeps. Runs as the application role against the migrated schema (pending the wave run: needs PostgreSQL 18)."""

from __future__ import annotations

import pytest
from fixtures.job_rows import make_project

from src.db.repos import dataset_uploads
from src.db.session import async_session_factory, project_tx


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


@pytest.mark.asyncio
async def test_a_new_project_references_no_digest(pg) -> None:
    project = make_project(pg)
    async with async_session_factory()() as session, project_tx(session, project):
        assert await dataset_uploads.referenced_digests(session) == set()
