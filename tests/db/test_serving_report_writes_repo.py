"""The writes of the serving inventory tick. Runs as the application role against the migrated schema (pending the wave run: needs PostgreSQL 18)."""

from __future__ import annotations

import pytest
from fixtures.job_rows import sql

from src.db.repos import serving_report_writes as writes
from src.db.session import async_session_factory, deployment_tx


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


@pytest.mark.asyncio
async def test_a_server_is_written_marked_unavailable_and_dropped(pg) -> None:
    sql(pg, 'DELETE FROM serving_reports')
    row = {'server': 'sqc2c', 'model': 'm', 'version': 1, 'state': 'ready', 'instances': None}
    async with async_session_factory()() as session, deployment_tx(session, 'test'):
        await writes.write_server(session, 'sqc2c', [row], [])
        await writes.mark_unavailable(session, 'sqc2c')
    assert sql(pg, "SELECT state FROM serving_reports WHERE server = 'sqc2c'") == [('unavailable',)]
    async with async_session_factory()() as session, deployment_tx(session, 'test'):
        await writes.write_server(session, 'sqc2c', [], ['no-such-card'])
        await writes.delete_other_servers(session, ['elsewhere'])
    assert sql(pg, "SELECT count(*) FROM serving_reports WHERE server = 'sqc2c'") == [(0,)]
