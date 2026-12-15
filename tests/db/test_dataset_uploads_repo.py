"""The dataset_uploads status writes. Runs as the application role against the migrated schema (pending the wave run: needs PostgreSQL 18)."""

from __future__ import annotations

import uuid

import pytest
from fixtures.job_rows import make_project, sql

from src.db.repos import dataset_uploads
from src.db.session import async_session_factory, project_tx


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


@pytest.mark.asyncio
async def test_the_writes_touch_no_row_of_an_unknown_upload(pg) -> None:
    project = make_project(pg)
    ghost = uuid.uuid4()
    real = uuid.uuid4()
    sql(
        pg,
        'INSERT INTO dataset_uploads (id, project_id, filename, size_bytes, storage_key, status, '
        "expires_at) VALUES (%s, %s, 'a.zip', 1, %s, 'receiving', now())",
        real,
        project,
        f'k/{real}',
    )
    held = 'SELECT status, size_bytes, sha256, extract_job_id FROM dataset_uploads WHERE id = %s'
    assert sql(pg, held, real) == [('receiving', 1, None, None)]
    async with async_session_factory()() as session, project_tx(session, project):
        await dataset_uploads.set_status(session, ghost, 'failed')
        await dataset_uploads.mark_received(
            session, ghost, size=1, digest='0' * 64, job_id=uuid.uuid4()
        )
    assert sql(pg, held, real) == [('receiving', 1, None, None)]
    assert sql(pg, 'SELECT count(*) FROM dataset_uploads WHERE id = %s', ghost) == [(0,)]
