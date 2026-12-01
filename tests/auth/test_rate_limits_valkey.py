"""The limiter on a real Valkey: two clients (two API processes) share one count (db tier, pending the wave run: Docker)."""

from __future__ import annotations

import pytest
from limits import parse_many
from limits.aio.strategies import MovingWindowRateLimiter
from limits.storage import storage_from_string
from testcontainers.redis import RedisContainer

from src.domain.access import RATE_LIMIT_KEY_PREFIX, SIGN_IN_PER_ACCOUNT


pytestmark = pytest.mark.db
VALKEY_IMAGE = 'valkey/valkey:9.2.1'


def _client(url: str) -> MovingWindowRateLimiter:
    storage = storage_from_string(
        f'async+{url}',
        implementation='redispy',
        key_prefix=RATE_LIMIT_KEY_PREFIX,
        wrap_exceptions=True,
    )
    return MovingWindowRateLimiter(storage)


@pytest.mark.asyncio
async def test_the_sixth_failed_sign_in_is_refused_across_two_limiter_clients() -> None:
    with RedisContainer(VALKEY_IMAGE) as valkey:
        url = f'redis://{valkey.get_container_host_ip()}:{valkey.get_exposed_port(6379)}/0'
        first, second = _client(url), _client(url)
        minute = parse_many(SIGN_IN_PER_ACCOUNT)[0]
        for i in range(5):
            assert await (first if i % 2 == 0 else second).hit(minute, 'account') is True
        assert await first.test(minute, 'account') is False
        assert await second.test(minute, 'account') is False
        assert await second.hit(minute, 'account') is False
        assert await second.test(minute, 'other') is True
