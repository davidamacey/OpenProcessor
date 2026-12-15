"""A key lookup is kept per process under the ``accounts`` revision (offline, no database).

The API read ``api_keys`` joined to ``users`` for every authenticated request (3.2M statements in 2.3 days,
audit 2026-12-05). A hit now issues no statement; a write that revokes a key or changes its person bumps
``deployment_counters('accounts')``, so the next read of the counter (at most a second later) drops every
older entry; and a counter that cannot be read serves nothing from the cache.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from collections.abc import Iterator
from contextlib import asynccontextmanager
from typing import Any

import pytest
from fixtures.counters import install_watch

from src.db.repos import accounts, deployment_counters as counters
from src.db.repos.projects import PROJECTS_REVISION
from src.domain.account_records import KeyRecord
from src.domain.api_key_secrets import secret_digest
from src.services.accounts import credentials
from src.services.projects.counter_watch import CounterWatch


NOW = dt.datetime(2026, 12, 5, 12, 0, tzinfo=dt.UTC)


class Database:
    """``api_keys`` as a dict of records; counts the statements a lookup runs."""

    def __init__(self) -> None:
        self.keys: dict[bytes, KeyRecord] = {}
        self.statements = 0
        self.counters = {PROJECTS_REVISION: 1, counters.ACCOUNTS_COUNTER: 1}
        self.counter_reads = 0
        self.down = False

    def read_counters(self, names: Any) -> dict[str, int]:
        self.counter_reads += 1
        if self.down:
            raise OSError('database is down')
        return dict(self.counters)


def _record(**changes: Any) -> KeyRecord:
    values: dict[str, Any] = {
        'key_key': 7,
        'id': uuid.uuid4(),
        'kind': 'person',
        'service_name': None,
        'project_id': None,
        'scopes': ['library:read'],
        'last_used_at': None,
        'expires_at': None,
        'revoked_at': None,
        'user_key': 3,
        'user_id': uuid.uuid4(),
        'role': 'user',
        'is_owner': False,
        'state': 'active',
    }
    return KeyRecord(**{**values, **changes})


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> Iterator[Database]:
    database = Database()

    @asynccontextmanager
    async def credential_tx(_reason: str) -> Any:
        yield object()

    async def key_by_secret(_session: Any, digest: bytes) -> KeyRecord | None:
        database.statements += 1
        return database.keys.get(digest)

    monkeypatch.setattr(credentials, 'credential_tx', credential_tx)
    monkeypatch.setattr(accounts, 'key_by_secret', key_by_secret)
    credentials._KEY_CACHE.clear()
    # a window of zero: every ask reads the counters, so a test moves the revision without a clock
    install_watch(CounterWatch(database.read_counters, window_s=0.0))
    yield database
    install_watch(None)
    credentials._KEY_CACHE.clear()


def _secret(database: Database, **changes: Any) -> str:
    secret = uuid.uuid4().hex
    database.keys[secret_digest(secret)] = _record(**changes)
    return secret


def test_a_second_lookup_of_the_same_key_issues_no_statement(world: Database) -> None:
    secret = _secret(world)
    first = asyncio.run(credentials.lookup_key(secret))
    assert first is not None
    assert world.statements == 1
    for _ in range(50):
        assert asyncio.run(credentials.lookup_key(secret)) == first
    assert world.statements == 1


def test_a_revoked_key_is_refused_once_the_revision_moves(world: Database) -> None:
    secret = _secret(world)
    before = asyncio.run(credentials.lookup_key(secret))
    assert before is not None
    assert before.revoked_at is None
    world.keys[secret_digest(secret)] = _record(revoked_at=NOW)
    world.counters[counters.ACCOUNTS_COUNTER] += 1
    after = asyncio.run(credentials.lookup_key(secret))
    assert after is not None
    assert after.revoked_at == NOW
    assert world.statements == 2


def test_a_person_who_was_disabled_shows_as_disabled_once_the_revision_moves(
    world: Database,
) -> None:
    secret = _secret(world)
    before = asyncio.run(credentials.lookup_key(secret))
    assert before is not None
    assert before.state == 'active'
    world.keys[secret_digest(secret)] = _record(state='disabled')
    world.counters[counters.ACCOUNTS_COUNTER] += 1
    after = asyncio.run(credentials.lookup_key(secret))
    assert after is not None
    assert after.state == 'disabled'


def test_a_revision_that_cannot_be_read_serves_nothing_from_the_cache(world: Database) -> None:
    secret = _secret(world)
    asyncio.run(credentials.lookup_key(secret))
    assert world.statements == 1
    world.down = True
    asyncio.run(credentials.lookup_key(secret))
    asyncio.run(credentials.lookup_key(secret))
    assert world.statements == 3, 'with the counter unreadable every lookup goes to the database'
    world.down = False
    asyncio.run(credentials.lookup_key(secret))
    asyncio.run(credentials.lookup_key(secret))
    assert world.statements == 3, (
        'the counter is back and unchanged: the first entry is still right'
    )


def test_a_key_that_is_not_found_is_never_kept(world: Database) -> None:
    secret = uuid.uuid4().hex
    assert asyncio.run(credentials.lookup_key(secret)) is None
    world.keys[secret_digest(secret)] = _record()
    assert asyncio.run(credentials.lookup_key(secret)) is not None


def test_a_touch_is_carried_into_the_cached_record(
    world: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    secret = _secret(world)
    record = asyncio.run(credentials.lookup_key(secret))
    assert record is not None

    async def touch(_session: Any, _key: int, **_kw: Any) -> bool:
        return True

    monkeypatch.setattr(accounts, 'touch_key', touch)
    asyncio.run(credentials.touch_key(record, NOW))
    kept = asyncio.run(credentials.lookup_key(secret))
    assert kept is not None
    assert kept.last_used_at == NOW
    assert world.statements == 1
