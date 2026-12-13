"""The dataset_uploads status writes. Runs as the application role against the migrated schema (pending the wave run: needs PostgreSQL 18)."""

from __future__ import annotations

import uuid

import pytest
from fixtures.job_rows import make_project

from src.db.repos import dataset_uploads
from src.db.session import async_session_factory, project_tx


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


@pytest.mark.asyncio
async def test_the_writes_touch_no_row_of_an_unknown_upload(pg) -> None:
    project = make_project(pg)
    ghost = uuid.uuid4()
    async with async_session_factory()() as session, project_tx(session, project):
        await dataset_uploads.set_status(session, ghost, 'failed')
        await dataset_uploads.mark_received(
            session, ghost, size=1, digest='0' * 64, job_id=uuid.uuid4()
        )
