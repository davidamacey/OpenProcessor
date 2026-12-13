"""The transaction-level advisory lock of a periodic tick. Runs as the application role against the migrated schema (pending the wave run: needs PostgreSQL 18)."""

from __future__ import annotations

import pytest

from src.db.engine import current_async_engine
from src.db.repos import tick_locks


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


@pytest.mark.asyncio
async def test_a_second_transaction_does_not_get_a_held_lock(pg) -> None:
    engine = current_async_engine()
    async with engine.connect() as first, first.begin():
        assert await tick_locks.try_xact_lock(first, 987_654, 1) is True
        async with engine.connect() as second, second.begin():
            assert await tick_locks.try_xact_lock(second, 987_654, 1) is False
