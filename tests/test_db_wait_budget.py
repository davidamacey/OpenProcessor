"""The waits of a request that can get no database resource add up to a bounded time.

Gate 6.3 held an ACCESS EXCLUSIVE lock on the tables of the timeline and sent 200 concurrent
requests: every answer was the right 503 ``database_busy``, but the slowest took 15.8 s against a bar
of 6 s, because a request waits for a pooled connection (the project registry's refresh, the config
store's refresh, its own session) and then for the lock, one after another.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import pytest

from src.db import engine, roles


if TYPE_CHECKING:
    from pathlib import Path


# the bar the gate holds an overloaded or locked request to
ANSWER_WITHIN_S = 6
# a request waits for a pooled connection up to this many times before its first statement: the
# registry's refresh and the config store's refresh (poll pool), then its own session
CHECKOUT_WAITS = 3


def _seconds(setting: str) -> float:
    found = re.fullmatch(r'(\d+)(ms|s)', setting)
    assert found, setting
    return int(found[1]) / (1000 if found[2] == 'ms' else 1)


def test_the_waits_of_one_request_cannot_add_up_past_the_bar() -> None:
    worst = CHECKOUT_WAITS * engine.POOL_TIMEOUT_S + _seconds(
        roles.APP_ROLE_SETTINGS['lock_timeout']
    )
    assert worst < ANSWER_WITHIN_S, worst


def test_the_request_pool_and_the_poll_pool_use_the_short_wait() -> None:
    for build in (engine._pool_options(4), engine._pool_options(1)):
        assert build['pool_timeout'] == engine.POOL_TIMEOUT_S
        assert build['max_overflow'] == 0


@pytest.fixture
def engines(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    """Engines build lazily (no connection is made), so their pool settings can be read offline."""
    for role in ('app', 'owner', 'super', 'vector'):
        secret = tmp_path / f'{role}_password'
        secret.write_text('x')
        monkeypatch.setenv(f'OP_DB_{role.upper()}_PASSWORD_FILE', str(secret))
    monkeypatch.setenv('OP_DB_HOST', 'localhost')
    monkeypatch.setenv('WEB_CONCURRENCY', '4')
    monkeypatch.setattr(engine, '_engines', {})


def _timeout(pool_engine: Any) -> float:
    sync = getattr(pool_engine, 'sync_engine', pool_engine)
    return sync.pool.timeout()


def test_each_engine_keeps_the_wait_of_its_job(engines: None) -> None:
    """Only the API request path and the poll pool it refreshes from are short. A Celery child's
    claim, heartbeat and terminal write share two connections and keep 5 s: a heartbeat that gave
    up on a busy pool would lose its lease."""
    assert _timeout(engine.get_async_engine()) == 1  # a request: 503 database_busy
    assert _timeout(engine.get_poll_engine()) == 1  # the request path's registry and config refresh
    assert _timeout(engine.get_sync_engine()) == 5  # a job's claim, heartbeat, terminal write
    assert _timeout(engine.new_worker_async_engine('w')) == 30
    assert _timeout(engine.new_tick_async_engine('t')) == 5
    assert _timeout(engine.new_vector_async_engine('v')) == 30
