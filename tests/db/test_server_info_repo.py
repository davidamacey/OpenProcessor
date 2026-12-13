"""The facts a session reads about its server. Runs as the application role against the migrated schema (pending the wave run: needs PostgreSQL 18)."""

from __future__ import annotations

import pytest

from src.db.repos import server_info
from src.db.session import async_session_factory, deployment_tx


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


@pytest.mark.asyncio
async def test_the_cluster_name_is_a_string(pg) -> None:
    async with async_session_factory()() as session, deployment_tx(session, 'test'):
        assert isinstance(await server_info.cluster_name(session), str)
