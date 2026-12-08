"""The process snapshot of the revision counters (offline, no database).

One statement reads every watched counter; the registry's poll and a cache's ``revision`` share it, so a
process reads about once a second, and a read that fails leaves nothing trusted.
"""

from __future__ import annotations

import asyncio
from typing import Any

import pytest
from fixtures.counters import install_watch
from sqlalchemy import create_engine
from sqlalchemy.orm import Session

from src.db.repos import deployment_counters as counters
from src.db.repos.projects import PROJECTS_REVISION
from src.services.projects import counter_watch
from src.services.projects.counter_watch import CounterWatch
from src.services.projects.registry import PostgresProjectSource


class Reader:
    """A database of counters that counts its statements and can go down."""

    def __init__(self, **values: int) -> None:
        self.values: dict[str, int] = {PROJECTS_REVISION: 1, counters.ACCOUNTS_COUNTER: 1, **values}
        self.statements: list[list[str]] = []
        self.down = False

    def __call__(self, names: Any) -> dict[str, int]:
        self.statements.append(sorted(names))
        if self.down:
            msg = 'database is down'
            raise OSError(msg)
        return {n: v for n, v in self.values.items() if n in names}


class Clock:
    def __init__(self) -> None:
        self.now = 1000.0

    def __call__(self) -> float:
        return self.now


@pytest.fixture
def clock(monkeypatch: pytest.MonkeyPatch) -> Clock:
    fake = Clock()
    monkeypatch.setattr(counter_watch.time, 'monotonic', fake)
    return fake


@pytest.fixture(autouse=True)
def _no_global_watch() -> Any:
    yield
    install_watch(None)


def test_a_hundred_asks_inside_the_window_run_one_statement_for_every_counter(clock: Clock) -> None:
    reader = Reader()
    watch = CounterWatch(reader)

    async def ask() -> list[int | None]:
        out = []
        for _ in range(100):
            out.append(await watch.revision(counters.ACCOUNTS_COUNTER))
            out.append(await watch.revision(PROJECTS_REVISION))
            clock.now += 0.001
        return out

    assert set(asyncio.run(ask())) == {1}
    assert len(reader.statements) == 1
    assert reader.statements[0] == [counters.ACCOUNTS_COUNTER, PROJECTS_REVISION]


def test_a_value_that_moved_is_seen_after_the_window_and_not_before(clock: Clock) -> None:
    reader = Reader()
    watch = CounterWatch(reader)
    assert asyncio.run(watch.revision(counters.ACCOUNTS_COUNTER)) == 1
    reader.values[counters.ACCOUNTS_COUNTER] = 2
    clock.now += 0.5
    assert asyncio.run(watch.revision(counters.ACCOUNTS_COUNTER)) == 1
    clock.now += 0.6
    assert asyncio.run(watch.revision(counters.ACCOUNTS_COUNTER)) == 2


def test_a_counter_added_to_the_watch_is_read_at_once_and_a_missing_row_is_zero(
    clock: Clock,
) -> None:
    reader = Reader()
    watch = CounterWatch(reader)
    asyncio.run(watch.revision(counters.ACCOUNTS_COUNTER))
    assert asyncio.run(watch.revision('project_settings:p1')) == 0
    reader.values['project_settings:p1'] = 3
    watch.expire()
    assert asyncio.run(watch.revision('project_settings:p1')) == 3
    assert 'project_settings:p1' in reader.statements[-1]


def test_a_failed_read_knows_nothing_and_does_not_retry_inside_the_window(clock: Clock) -> None:
    reader = Reader()
    watch = CounterWatch(reader)
    assert asyncio.run(watch.revision(counters.ACCOUNTS_COUNTER)) == 1
    reader.down = True
    clock.now += 1.1
    assert asyncio.run(watch.revision(counters.ACCOUNTS_COUNTER)) is None
    reads = len(reader.statements)
    clock.now += 0.2
    assert asyncio.run(watch.revision(counters.ACCOUNTS_COUNTER)) is None
    assert len(reader.statements) == reads
    reader.down = False
    clock.now += 1.0
    assert asyncio.run(watch.revision(counters.ACCOUNTS_COUNTER)) == 1


def test_the_registry_poll_and_a_cache_share_one_statement(clock: Clock) -> None:
    reader = Reader()
    install_watch(CounterWatch(reader))
    assert PostgresProjectSource().read_revision() == 1
    assert asyncio.run(counter_watch.get_counter_watch().revision(counters.ACCOUNTS_COUNTER)) == 1
    assert len(reader.statements) == 1


def test_a_session_that_bumped_a_counter_expires_the_snapshot_when_it_commits(clock: Clock) -> None:
    reader = Reader()
    watch = CounterWatch(reader)
    install_watch(watch)
    asyncio.run(watch.revision(counters.ACCOUNTS_COUNTER))
    engine = create_engine('sqlite://')
    with Session(engine) as session:
        session.info[counters.BUMPED_INFO_KEY] = True
        session.commit()
    reader.values[counters.ACCOUNTS_COUNTER] = 2
    assert asyncio.run(watch.revision(counters.ACCOUNTS_COUNTER)) == 2
    with Session(engine) as quiet:
        quiet.commit()
    assert asyncio.run(watch.revision(counters.ACCOUNTS_COUNTER)) == 2
    assert len(reader.statements) == 2
