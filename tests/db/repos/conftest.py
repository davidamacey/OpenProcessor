"""Repository tests: an engine disposal after each test that uses the database."""

from collections.abc import AsyncIterator

import pytest_asyncio

from src.db.engine import dispose_engines


@pytest_asyncio.fixture
async def repo_env(pg_env) -> AsyncIterator[None]:
    """``pg_env`` plus an awaited engine disposal, so no pool outlives its event loop."""
    yield
    await dispose_engines()
