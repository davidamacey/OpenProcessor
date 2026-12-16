"""``read_values`` keeps a project's library settings per process under its settings revision (offline).

The settings row was read by almost every library read (3.9M statements in 2.3 days, audit 2026-12-05). A hit
now issues no statement; every write bumps ``deployment_counters('project_settings:<id>')`` in its own
transaction, so a change shows in another process within a second; a transaction that wrote reads its own row;
a counter that cannot be read serves nothing from the cache.
"""

from __future__ import annotations

import asyncio
import uuid
from collections.abc import Iterator
from types import SimpleNamespace
from typing import Any

import pytest
from fixtures.counters import install_watch

from src.db.repos import deployment_counters as counters
from src.db.repos.projects import PROJECTS_REVISION
from src.services.library import settings
from src.services.projects.counter_watch import CounterWatch
from tests._fake_args import fake_session


PROJECT = uuid.uuid4()
NAME = counters.settings_counter(PROJECT)


class Database:
    def __init__(self) -> None:
        self.language = 'en'
        self.reads = 0
        self.counters = {PROJECTS_REVISION: 1, counters.ACCOUNTS_COUNTER: 1, NAME: 1}
        self.down = False

    def read_counters(self, _names: Any) -> dict[str, int]:
        if self.down:
            raise OSError('database is down')
        return dict(self.counters)

    def write(self, language: str) -> None:
        """What ``put_settings`` does: change the row and bump the counter in one transaction."""
        self.language = language
        self.counters[NAME] += 1


class Session:
    def __init__(self) -> None:
        self.sync_session = SimpleNamespace(info={})


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> Iterator[Database]:
    database = Database()

    async def get_settings(_session: Any, _project: uuid.UUID, **_kw: Any) -> Any:
        database.reads += 1
        return SimpleNamespace(library={'language': database.language}, revision=1)

    monkeypatch.setattr(settings.repo, 'get_settings', get_settings)
    settings._VALUES_CACHE.clear()
    install_watch(CounterWatch(database.read_counters, window_s=0.0))
    yield database
    install_watch(None)
    settings._VALUES_CACHE.clear()


def _read(session: Session) -> Any:
    return asyncio.run(settings.read_values(fake_session(session), PROJECT))


def test_a_second_read_issues_no_statement(world: Database) -> None:
    session = Session()
    first = _read(session)
    for _ in range(50):
        assert _read(session) == first
    assert world.reads == 1


def test_a_write_by_another_process_shows_once_the_revision_moves(world: Database) -> None:
    session = Session()
    assert _read(session).language == 'en'
    world.write('fr')
    assert _read(session).language == 'fr'
    assert world.reads == 2


def test_a_transaction_that_wrote_reads_its_own_row(world: Database) -> None:
    session = Session()
    assert _read(session).language == 'en'
    session.sync_session.info[counters.SETTINGS_WRITTEN_INFO_KEY] = {PROJECT}
    world.language = 'de'  # written in this transaction, the counter not yet visible to anyone else
    assert _read(session).language == 'de'
    assert _read(session).language == 'de'
    assert world.reads == 3, 'every read of the writing transaction goes to the row'


def test_the_sync_bump_marks_the_write_like_the_async_one() -> None:
    executed: list[object] = []
    sync_session: Any = SimpleNamespace(info={}, execute=executed.append)
    counters.bump_settings_revision_sync(sync_session, PROJECT)
    assert sync_session.info[counters.SETTINGS_WRITTEN_INFO_KEY] == {PROJECT}
    assert sync_session.info[counters.BUMPED_INFO_KEY] is True
    assert len(executed) == 1, 'one counter upsert'


def test_a_counter_that_cannot_be_read_serves_nothing_from_the_cache(world: Database) -> None:
    session = Session()
    assert _read(session).language == 'en'
    world.down = True
    world.language = 'it'
    assert _read(session).language == 'it'
    assert _read(session).language == 'it'
    assert world.reads == 3


def test_a_project_nobody_set_up_reads_the_defaults_once(
    world: Database, monkeypatch: pytest.MonkeyPatch
) -> None:
    async def none(_session: Any, _project: uuid.UUID, **_kw: Any) -> None:
        world.reads += 1

    monkeypatch.setattr(settings.repo, 'get_settings', none)
    session = Session()
    assert _read(session) == settings.LibraryValues()
    assert _read(session) == settings.LibraryValues()
    assert world.reads == 1
