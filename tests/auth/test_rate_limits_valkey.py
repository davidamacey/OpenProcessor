"""The limiter on a real Valkey: two clients (two API processes) share one count (db tier, pending the wave run: Docker)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from fixtures.containers import DOCKER_CLIENT, on_loopback, remove_container
from fixtures.seed_timeout import seed_setup_budget
from limits import parse_many
from limits.aio.strategies import MovingWindowRateLimiter
from limits.storage import storage_from_string
from testcontainers.redis import RedisContainer

from src.domain.access import RATE_LIMIT_KEY_PREFIX, SIGN_IN_PER_ACCOUNT


if TYPE_CHECKING:
    from collections.abc import Iterator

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


@pytest.fixture
def valkey_url() -> Iterator[str]:
    valkey = on_loopback(RedisContainer(VALKEY_IMAGE, docker_client_kw=DOCKER_CLIENT), 6379)
    with seed_setup_budget():
        try:
            valkey.start()
            url = f'redis://{valkey.get_container_host_ip()}:{valkey.get_exposed_port(6379)}/0'
        except BaseException:
            remove_container(valkey)
            raise
    yield url
    with seed_setup_budget():
        remove_container(valkey)


@pytest.mark.asyncio
async def test_the_sixth_failed_sign_in_is_refused_across_two_limiter_clients(
    valkey_url: str,
) -> None:
    first, second = _client(valkey_url), _client(valkey_url)
    minute = parse_many(SIGN_IN_PER_ACCOUNT)[0]
    for i in range(5):
        assert await (first if i % 2 == 0 else second).hit(minute, 'account') is True
    assert await first.test(minute, 'account') is False
    assert await second.test(minute, 'account') is False
    assert await second.hit(minute, 'account') is False
    assert await second.test(minute, 'other') is True
