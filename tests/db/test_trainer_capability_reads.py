"""The capabilities rows of a queue and the card indexes of known cards. Runs as the application role against the migrated schema (pending the wave run: needs PostgreSQL 18)."""

from __future__ import annotations

import pytest

from src.db.repos import gpu_devices, worker_liveness
from src.db.session import async_session_factory, deployment_tx


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


@pytest.mark.asyncio
async def test_an_unused_queue_has_no_rows_and_unknown_cards_no_index(pg) -> None:
    async with async_session_factory()() as session, deployment_tx(session, 'test'):
        assert await worker_liveness.queue_capabilities(session, 'sqc2c-queue') == []
        assert await gpu_devices.nvml_indexes(session, [('GPU-none', 'nohost')]) == []
