"""The waits of a request that can get no database resource add up to a bounded time.

Gate 6.3 held an ACCESS EXCLUSIVE lock on the tables of the timeline and sent 200 concurrent
requests: every answer was the right 503 ``database_busy``, but the slowest took 15.8 s against a bar
of 6 s, because a request waits for a pooled connection (the project registry's refresh, the config
store's refresh, its own session) and then for the lock, one after another.
"""

from __future__ import annotations

import re

from src.db import engine, roles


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
