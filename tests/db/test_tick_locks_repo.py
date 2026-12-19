"""The transaction-level advisory lock of a periodic tick. Runs as the application role against the migrated schema (pending the wave run: needs PostgreSQL 18)."""

from __future__ import annotations

import pytest
from sqlalchemy import text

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


@pytest.mark.asyncio
async def test_the_lock_transaction_may_stay_idle_for_the_whole_tick_and_no_longer(pg) -> None:
    """RR11: the role's 60 s idle-in-transaction bound ended a tick that held the lock while loading models."""
    engine = current_async_engine()
    async with engine.connect() as conn:
        async with conn.begin():
            assert await tick_locks.try_xact_lock(conn, 987_655, 1) is True
            held = (
                await conn.execute(text('SHOW idle_in_transaction_session_timeout'))
            ).scalar_one()
            assert held == '1h'
        after = (await conn.execute(text('SHOW idle_in_transaction_session_timeout'))).scalar_one()
        assert after == '1min'
