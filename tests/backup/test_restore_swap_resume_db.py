"""A crash at any journal step of the swap resumes with no hand on the database (C11-9, ch11 run 4).

The swap's own crash harness (``test_restore_swap.py``) proves the executor ends right once it runs again. This file
proves it can run again: on a real server, the cluster is left as a killed worker leaves it at each journal step
(the next step's first statement done, the journal not yet moved), then

- the backup worker's start gate passes (it used to wait for the live database, which step 3 closes, and exit
  with ``dependency_unavailable: database``);
- ``db-migrate``, which every service's start waits on, skips instead of failing on the closed database;
- the executor, through the ``postgres`` database only, finishes the swap: the live name accepts connections and
  the kept database is there.
"""

from __future__ import annotations

import functools
from typing import TYPE_CHECKING

import psycopg
import pytest
from psycopg import sql

from scripts.db import migrate
from src.config.database import MAINTENANCE_DATABASE, DatabaseSettings
from src.config.queue import TaskQueues
from src.db import schema_check
from src.domain.maintenance import RestoreJournal
from src.services.backup import maintenance_writer as writer, swap
from src.tasks import app as tasks_app
from src.utils import maintenance_state


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

    from fixtures.postgres import PgDatabase

    from src.services.backup.post_restore import KeptFacts

pytestmark = pytest.mark.db

STAMP = '20261201030000'
RUN_ID = '5d0f3c1a-7e2b-4a69-9c84-1b6e2d7f0a35'
TARGET_ID = '9a4c2e71-3b8d-4f06-8e15-c7d0b2a6f394'


class _Clock:
    def __init__(self) -> None:
        self.now = 0.0

    def sleep(self, seconds: float) -> None:
        self.now += seconds


def _run(conn: psycopg.Connection, statement: str, *names: str) -> None:
    conn.execute(sql.SQL(statement).format(*(sql.Identifier(n) for n in names)))


@pytest.fixture
def names(pg_own: PgDatabase, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[str, str, str]]:
    """The live database (a migrated copy), its restore twin, and the kept name; the process points at them."""
    live = pg_own.settings.name
    restore, before = f'{live}_restore_{STAMP}', f'{live}_before_{STAMP}'
    with psycopg.connect(pg_own.server.conninfo(), autocommit=True) as conn:
        _run(conn, 'CREATE DATABASE {} TEMPLATE {}', restore, live)
    for name, value in pg_own.environ().items():
        monkeypatch.setenv(name, value)
    try:
        yield live, restore, before
    finally:
        with psycopg.connect(pg_own.server.conninfo(), autocommit=True) as conn:
            for name in (restore, before):
                _run(conn, 'DROP DATABASE IF EXISTS {} WITH (FORCE)', name)


@pytest.fixture
def state_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / 'maintenance' / 'state.json'
    path.parent.mkdir()
    monkeypatch.setattr(maintenance_state, 'state_path', lambda: path)
    return path


def _leave_as_crashed(conninfo: str, live: str, restore: str, before: str, step: int) -> None:
    """The cluster a worker killed at journal ``step`` leaves: the next step's first statement already ran (step 3
    closes the live database, step 4 first closes the restore database, then commits the swap)."""
    with psycopg.connect(conninfo, autocommit=True) as conn:
        if step >= swap.STEP_QUIESCE:
            _run(conn, 'ALTER DATABASE {} WITH ALLOW_CONNECTIONS false', live)
        if step >= swap.STEP_CLOSE:
            _run(conn, 'ALTER DATABASE {} WITH ALLOW_CONNECTIONS false', restore)
        if step >= swap.STEP_SET_ASIDE:
            with conn.transaction():
                _run(conn, 'ALTER DATABASE {} RENAME TO {}', live, before)
                _run(conn, 'ALTER DATABASE {} RENAME TO {}', restore, live)
                _run(conn, 'ALTER DATABASE {} WITH ALLOW_CONNECTIONS true', live)


def _journal_at(step: int, restore: str, before: str) -> None:
    journal = RestoreJournal(
        run_id=RUN_ID,
        target_id=TARGET_ID,
        stamp=STAMP,
        step=0,
        restore_db=restore,
        before_db=before,
        updated_at='2026-12-01T03:00:00+00:00',
    )
    writer.enter('read_only', 'restore', RUN_ID, journal=journal)
    if step:
        writer.advance(step, 'offline', journal.model_copy(update={'step': step}))


def _executor(settings: DatabaseSettings, clock: _Clock) -> swap.SwapDeps:
    def nothing(_journal: RestoreJournal, *_rest: object) -> None:
        return None

    def settle(_journal: RestoreJournal, _kept: KeptFacts) -> None:
        return None

    return swap.SwapDeps(
        live=settings.name,
        cluster=swap.PgCluster(
            swap.super_engine(settings, MAINTENANCE_DATABASE, autocommit=True), settings.name
        ),
        stop_work=lambda: 0,
        resume=lambda _paused: None,
        settle=settle,
        reconcile=nothing,
        restore_files=nothing,
        start_health=nothing,
        record_rollback=lambda _journal, _code: None,
        sleep=clock.sleep,
        clock=lambda: clock.now,
    )


@pytest.mark.parametrize('step', range(swap.STEP_OFF))
def test_a_worker_killed_at_any_step_restarts_and_the_swap_finishes_with_no_hand_on_the_database(
    pg_own: PgDatabase,
    names: tuple[str, str, str],
    state_file: Path,
    monkeypatch: pytest.MonkeyPatch,
    step: int,
) -> None:
    live, restore, before = names
    _journal_at(step, restore, before)
    _leave_as_crashed(pg_own.server.conninfo(), live, restore, before, step)

    monkeypatch.setattr(tasks_app, 'reject_retired_env', lambda: None)
    monkeypatch.setattr(tasks_app, '_consumed_queues', lambda: {TaskQueues.BACKUP}, raising=False)
    monkeypatch.setattr(
        schema_check,
        'wait_for_dependencies',
        functools.partial(schema_check.wait_for_dependencies, budget_s=1.0, interval_s=0.2),
    )
    tasks_app._on_worker_init()

    upgraded: list[str] = []
    monkeypatch.setattr(migrate, 'bind_script_actor', lambda _reason: None)
    monkeypatch.setattr(migrate, 'upgrade', lambda *_a, **_k: upgraded.append('upgrade'))
    monkeypatch.setattr(migrate, 'post_upgrade', lambda: upgraded.append('post_upgrade'))
    assert migrate.main(['upgrade']) == 0
    assert upgraded == [], 'db-migrate touched the database while the swap journal was open'

    settings = DatabaseSettings.from_env()
    deps = _executor(settings, _Clock())
    assert swap.run(deps) == 'done'
    assert deps.cluster.databases([live, restore, before]) == {live: True, before: False}
    assert not state_file.exists()


@pytest.mark.parametrize('step', [swap.STEP_CLOSE, swap.STEP_SET_ASIDE])
def test_the_two_transaction_state_of_an_older_executor_is_finished_forward_on_the_server(
    pg_own: PgDatabase, names: tuple[str, str, str], state_file: Path, step: int
) -> None:
    """{before, restore, no live}: an executor that renamed in two transactions (before 4 Dec) was killed between
    them; the swap's step 5 renames the restore database into the live name and opens it."""
    live, restore, before = names
    _journal_at(step, restore, before)
    with psycopg.connect(pg_own.server.conninfo(), autocommit=True) as conn:
        _run(conn, 'ALTER DATABASE {} WITH ALLOW_CONNECTIONS false', live)
        _run(conn, 'ALTER DATABASE {} RENAME TO {}', live, before)
    deps = _executor(DatabaseSettings.from_env(), _Clock())
    assert swap.run(deps) == 'done'
    assert deps.cluster.databases([live, restore, before]) == {live: True, before: False}
    assert not state_file.exists()


def test_without_a_journal_db_migrate_upgrades(
    state_file: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    upgraded: list[str] = []
    monkeypatch.setattr(migrate, 'bind_script_actor', lambda _reason: None)
    monkeypatch.setattr(migrate, 'upgrade', lambda *_a, **_k: upgraded.append('upgrade'))
    monkeypatch.setattr(migrate, 'post_upgrade', lambda: upgraded.append('post_upgrade'))
    assert migrate.main(['upgrade']) == 0
    assert upgraded == ['upgrade', 'post_upgrade']
