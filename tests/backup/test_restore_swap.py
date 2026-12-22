"""The restore's executor: the swap of databases driven by the journal.

Offline: a fake cluster plays ``pg_database`` (a rename onto an existing name or of a database with sessions is
refused, as PostgreSQL refuses it; the swap's renames commit together or not at all, as one transaction does) and
every other step; the real maintenance file is written in a temporary folder. A crash (an exception nothing
catches, like a killed worker) is simulated after every statement of a whole run, then the executor runs again. Against PostgreSQL (``-m db``, pending the wave run): the cluster statements.
"""

from __future__ import annotations

import tempfile
import uuid
from contextlib import contextmanager
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from sqlalchemy import Engine
from sqlalchemy.exc import OperationalError

from src.clients.restic import ResticFailedError
from src.config.database import MAINTENANCE_DATABASE
from src.domain import backup_policy as policy
from src.domain.maintenance import REASON_RESTORE_STOPPED, RestoreJournal, words
from src.services.backup import maintenance_writer as writer, swap
from src.utils import maintenance_state
from tests._fake_args import fake_as


if TYPE_CHECKING:
    from collections.abc import Iterator, Sequence

    from fixtures.postgres import PgDatabase

    from src.services.backup.post_restore import KeptFacts

LIVE = 'openprocessor'
STAMP = '20261201030000'
RESTORE = f'{LIVE}_restore_{STAMP}'
BEFORE = f'{LIVE}_before_{STAMP}'
RUN_ID = '5d0f3c1a-7e2b-4a69-9c84-1b6e2d7f0a35'
TARGET_ID = '9a4c2e71-3b8d-4f06-8e15-c7d0b2a6f394'


class Crash(BaseException):
    """Raised after the n-th statement: nothing in the executor catches it."""


def _refused(why: str) -> OperationalError:
    return OperationalError('fake statement', {}, Exception(why))


@dataclass
class World:
    """The cluster, the work and the record of everything the executor did."""

    dbs: dict[str, bool] = field(default_factory=lambda: {LIVE: True, RESTORE: True})
    sessions: dict[str, int] = field(default_factory=lambda: {LIVE: 4, RESTORE: 0})
    running: int = 0
    crash_at: int | None = None
    count: int = 0
    renames: list[tuple[str, str]] = field(default_factory=list)
    calls: dict[str, int] = field(default_factory=dict)
    rollbacks: list[str | None] = field(default_factory=list)
    resumed: list[tuple[list[Any], bool]] = field(default_factory=list)
    kept: list[KeptFacts] = field(default_factory=list)
    fail: dict[str, int] = field(default_factory=dict)
    sessions_stay: bool = False
    session_comes_back: str | None = None
    """A session opens on this database between the sessions' end and the swap (once)."""
    clock: float = 0.0
    slept: float = 0.0
    snapshots: list[dict[str, bool]] = field(default_factory=list)
    lock_holder: str | None = None
    lock_seen_during: set[str] = field(default_factory=set)

    def tick(self, what: str) -> None:
        if self.lock_holder is not None:
            self.lock_seen_during.add(what)
        self.snapshots.append(dict(self.dbs))
        self.calls[what] = self.calls.get(what, 0) + 1
        self.count += 1
        if self.crash_at is not None and self.count == self.crash_at:
            raise Crash(what)

    def failing(self, what: str) -> None:
        if self.fail.get(what, 0) > 0:
            self.fail[what] -= 1
            raise _refused(f'{what} failed')

    def sleep(self, seconds: float) -> None:
        self.clock += seconds
        self.slept += seconds


class FakeCluster:
    def __init__(self, world: World) -> None:
        self.w = world

    def databases(self, names: Sequence[str]) -> dict[str, bool]:
        self.w.failing('databases')
        found = {n: self.w.dbs[n] for n in names if n in self.w.dbs}
        self.w.tick('databases')
        return found

    def set_allow_connections(self, name: str, *, allow: bool) -> None:
        self.w.failing('allow')
        if name not in self.w.dbs:
            raise _refused(f'database "{name}" does not exist')
        self.w.dbs[name] = allow
        self.w.tick('allow')

    def terminate_sessions(self, name: str) -> int:
        self.w.failing('terminate')
        if not self.w.sessions_stay:
            self.w.sessions[name] = 0
        self.w.tick('terminate')
        return self.w.sessions.get(name, 0)

    def swap(self, renames: Sequence[tuple[str, str]], opened: str) -> None:
        """One transaction: every statement is checked on a copy, the copy replaces the cluster at the commit."""
        self.w.failing('swap')
        if self.w.session_comes_back is not None:
            self.w.sessions[self.w.session_comes_back] = 1
            self.w.session_comes_back = None
        dbs, sessions = dict(self.w.dbs), dict(self.w.sessions)
        for old, new in renames:
            if old not in dbs:
                raise _refused(f'database "{old}" does not exist')
            if new in dbs:
                raise _refused(f'database "{new}" already exists')
            if sessions.get(old, 0):
                raise _refused(f'database "{old}" is being accessed by other users')
            dbs[new] = dbs.pop(old)
            sessions[new] = sessions.pop(old, 0)
        dbs[opened] = True
        self.w.dbs, self.w.sessions = dbs, sessions
        self.w.renames.extend(renames)
        self.w.tick('swap')

    def drop(self, name: str) -> None:
        self.w.dbs.pop(name, None)
        self.w.sessions.pop(name, None)
        self.w.tick('drop')

    @contextmanager
    def singleton(self) -> Iterator[bool]:
        if self.w.lock_holder is not None:
            yield False
            return
        self.w.lock_holder = 'executor'
        try:
            yield True
        finally:
            self.w.lock_holder = None

    def size_bytes(self, name: str) -> int:
        if name not in self.w.dbs:
            raise _refused(f'database "{name}" does not exist')
        self.w.tick('size')
        return 1000 if name == LIVE else 2000


def writer_held() -> bool:
    return maintenance_state.load(maintenance_state.state_path()) is not None


def _deps(world: World) -> swap.SwapDeps:
    def stop_work() -> int:
        world.tick('stop_work')
        return world.running

    def step(name: str):
        def done(journal: RestoreJournal, *rest: Any) -> None:
            world.failing(name)
            if name == 'settle':
                world.kept.append(rest[0])
            world.tick(name)

        return done

    def record(journal: RestoreJournal, code: str | None) -> None:
        world.rollbacks.append(code)
        world.tick('record_rollback')

    def resume(paused: Any) -> None:
        world.resumed.append((list(paused), writer_held()))

    return swap.SwapDeps(
        live=LIVE,
        cluster=FakeCluster(world),
        stop_work=stop_work,
        settle=step('settle'),
        reconcile=step('reconcile'),
        restore_files=step('files'),
        start_health=step('health'),
        record_rollback=record,
        resume=resume,
        sleep=world.sleep,
        clock=lambda: world.clock,
    )


@pytest.fixture
def state_file(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    path = tmp_path / 'maintenance' / 'state.json'
    path.parent.mkdir()
    monkeypatch.setattr(maintenance_state, 'state_path', lambda: path)
    return path


def _counting(w: World, monkeypatch: pytest.MonkeyPatch) -> None:
    """Make every maintenance write count as a statement (a crash may come after any of them)."""
    real_advance, real_leave = writer.advance, writer.leave

    def advance(step: int, level: str, journal: RestoreJournal | None = None, **kw: Any) -> Any:
        out = real_advance(step, level, journal, **kw)
        w.tick(f'advance:{step}:{level}')
        return out

    def leave() -> None:
        real_leave()
        w.tick('leave')

    monkeypatch.setattr(writer, 'advance', advance)
    monkeypatch.setattr(writer, 'leave', leave)


@pytest.fixture
def world(monkeypatch: pytest.MonkeyPatch) -> World:
    w = World()
    _counting(w, monkeypatch)
    return w


def _prepared(state_file: Path, **more: Any) -> RestoreJournal:
    journal = RestoreJournal(
        run_id=RUN_ID,
        target_id=TARGET_ID,
        stamp=STAMP,
        step=0,
        restore_db=RESTORE,
        before_db=BEFORE,
        updated_at='2026-12-01T03:00:00+00:00',
        **more,
    )
    writer.enter('read_only', 'restore', RUN_ID, journal=journal)
    return journal


def _end(world: World, state_file: Path) -> tuple[Any, ...]:
    return (
        sorted(world.dbs.items()),
        state_file.exists(),
        world.calls.get('settle', 0) > 0,
        world.calls.get('reconcile', 0) > 0,
        world.calls.get('files', 0) > 0,
        world.calls.get('health', 0),
        world.rollbacks,
    )


def _whole_run(state_file: Path) -> tuple[World, tuple[Any, ...]]:
    w = World()
    _prepared(state_file)
    assert swap.run(_deps(w)) == 'done'
    return w, _end(w, state_file)


def test_an_uninterrupted_run_swaps_the_names_and_ends_maintenance(
    world: World, state_file: Path
) -> None:
    _prepared(state_file)
    assert swap.run(_deps(world)) == 'done'
    assert world.dbs == {LIVE: True, BEFORE: False}
    assert world.renames == [(LIVE, BEFORE), (RESTORE, LIVE)]
    assert not state_file.exists()
    assert world.calls['health'] == 1
    assert world.kept[0].name == BEFORE
    assert (world.kept[0].size_bytes, world.kept[0].restored_size_bytes) == (2000, 1000)
    assert world.slept >= policy.DRAIN_S


def _count_whole_run() -> int:
    """The statements of one uninterrupted run, counted by running it once."""
    with tempfile.TemporaryDirectory() as tmp, pytest.MonkeyPatch.context() as mp:
        path = Path(tmp) / 'maintenance' / 'state.json'
        path.parent.mkdir()
        mp.setattr(maintenance_state, 'state_path', lambda: path)
        w = World()
        _counting(w, mp)
        _prepared(path)
        swap.run(_deps(w))
        return w.count


# Derived at collection, so a statement added to `swap.run` adds a crash point and none is skipped.
CRASH_POINTS = range(1, _count_whole_run() + 1)


@pytest.mark.parametrize('crash_at', CRASH_POINTS)
def test_a_crash_after_any_statement_then_a_second_run_ends_like_an_uninterrupted_run(
    world: World, state_file: Path, crash_at: int
) -> None:
    _prepared(state_file)
    world.crash_at = crash_at
    with pytest.raises(Crash) as crashed:
        swap.run(_deps(world))
    world.crash_at = None
    swap.run(_deps(world))
    ended = _end(world, state_file)
    expected: tuple[Any, ...] = (
        sorted({LIVE: True, BEFORE: False}.items()),
        False,
        True,
        True,
        True,
        1,
        [],
    )
    if str(crashed.value) == 'leave':
        # The file is gone with the journal: the health report of this restore is not started again. The
        # nightly health tick of every library (chapter 9) still runs it.
        expected = (*expected[:5], 0, [])
    assert ended == expected, f'crash after statement {crash_at} ({crashed.value})'


@pytest.mark.parametrize('crash_at', CRASH_POINTS)
def test_at_every_point_exactly_one_database_carries_the_live_name(
    world: World, state_file: Path, crash_at: int
) -> None:
    _prepared(state_file)
    world.crash_at = crash_at
    with pytest.raises(Crash):
        swap.run(_deps(world))
    world.crash_at = None
    swap.run(_deps(world))
    for seen in world.snapshots:
        assert LIVE in seen, seen
    assert world.renames == [(LIVE, BEFORE), (RESTORE, LIVE)]


def test_the_whole_run_count_covers_every_crash_point() -> None:
    whole_run_count = _count_whole_run()
    assert whole_run_count == len(CRASH_POINTS)
    assert whole_run_count > 20


def test_steps_4_to_6_cannot_be_left_by_hand_while_a_crash_leaves_them_pending(
    world: World, state_file: Path
) -> None:
    _prepared(state_file)
    world.fail['settle'] = swap.FORWARD_TRIES
    with pytest.raises(swap.SwapStoppedError, match='restore stopped at step 6'):
        swap.run(_deps(world))
    held = maintenance_state.load(state_file)
    assert held is not None
    assert held.journal is not None
    assert held.journal.step == swap.STEP_SWITCH
    assert held.state.level == 'offline'
    assert held.state.reason == REASON_RESTORE_STOPPED
    assert held.state.message == words('offline', REASON_RESTORE_STOPPED)[1]
    assert held.journal.error is not None
    assert held.journal.error.startswith('step 6: OperationalError')
    with pytest.raises(writer.MaintenanceWriteError):
        writer.leave()
    resumed: list[Any] = []
    real_advance = writer.advance

    def seen(step: int, level: str, journal: RestoreJournal | None = None, **kw: Any) -> Any:
        out = real_advance(step, level, journal, **kw)
        resumed.append(maintenance_state.load(state_file))
        return out

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(writer, 'advance', seen)
        assert swap.run(_deps(world)) == 'done'
    assert resumed[0].state.reason == 'restore'
    assert resumed[0].journal.error is None
    assert world.dbs == {LIVE: True, BEFORE: False}


def test_a_failed_step_after_the_renames_is_tried_again_and_never_runs_backwards(
    world: World, state_file: Path
) -> None:
    _prepared(state_file)
    world.fail['swap'] = 1
    world.fail['reconcile'] = swap.FORWARD_TRIES - 1
    assert swap.run(_deps(world)) == 'done'
    assert world.renames == [(LIVE, BEFORE), (RESTORE, LIVE)]
    assert world.calls['reconcile'] == 1


def test_a_failure_after_step_3_takes_it_back_and_the_live_database_accepts_connections(
    world: World, state_file: Path
) -> None:
    _prepared(state_file)
    world.sessions_stay = True
    assert swap.run(_deps(world)) == 'rolled_back'
    assert world.dbs == {LIVE: True}
    assert world.renames == []
    assert world.rollbacks == [None]
    assert not state_file.exists()


def test_a_job_still_running_stops_the_restore_with_its_code_and_swaps_nothing(
    world: World, state_file: Path
) -> None:
    _prepared(state_file)
    world.running = 1
    assert swap.run(_deps(world)) == 'rolled_back'
    assert world.rollbacks == ['jobs_still_running']
    assert world.dbs == {LIVE: True}
    assert world.renames == []
    assert world.calls.get('allow', 0) == 0
    assert world.slept >= policy.DRAIN_S + policy.QUIESCE_S
    assert not state_file.exists()


def test_a_swap_that_rolls_back_resumes_what_the_drain_paused_after_maintenance_ends(
    world: World, state_file: Path
) -> None:
    _prepared(state_file, paused_jobs=[('a-job', None)])
    world.running = 1
    assert swap.run(_deps(world)) == 'rolled_back'
    assert world.resumed == [([('a-job', None)], False)]


def test_a_long_wait_rewrites_the_journal_so_the_stall_tick_does_not_send_a_second_executor(
    world: World, state_file: Path
) -> None:
    _prepared(state_file)
    world.running = 1
    swap.run(_deps(world))
    beats = world.calls.get(f'advance:{swap.STEP_OFFLINE}:offline', 0)
    assert beats >= (policy.DRAIN_S + policy.QUIESCE_S) // swap.HEARTBEAT_S
    assert swap.HEARTBEAT_S < policy.EXECUTOR_STALL_S


def test_a_rollback_never_drops_the_restore_database_when_no_live_database_exists(
    world: World, state_file: Path
) -> None:
    _prepared(state_file)
    del world.dbs[LIVE]
    with pytest.raises(swap.SwapError, match='is kept'):
        swap.run(_deps(world))
    assert RESTORE in world.dbs
    assert state_file.exists()


def test_a_second_run_after_a_rollback_that_dropped_the_restore_database_only_finishes_it(
    world: World, state_file: Path
) -> None:
    journal = _prepared(state_file)
    writer.advance(2, 'offline', journal.model_copy(update={'step': 2}))
    del world.dbs[RESTORE]
    assert swap.run(_deps(world)) == 'rolled_back'
    assert world.dbs == {LIVE: True}
    assert world.renames == []
    assert not state_file.exists()


def test_a_second_executor_is_refused_while_the_lock_is_held_and_touches_nothing(
    world: World, state_file: Path
) -> None:
    _prepared(state_file)
    before = state_file.read_bytes()
    world.lock_holder = 'another executor'
    assert swap.run(_deps(world)) == 'busy'
    assert world.count == 0
    assert state_file.read_bytes() == before
    world.lock_holder = None
    assert swap.run(_deps(world)) == 'done'


def test_the_lock_is_held_through_every_statement_and_released_after_a_crash(
    world: World, state_file: Path
) -> None:
    _prepared(state_file)
    world.crash_at = 12
    with pytest.raises(Crash):
        swap.run(_deps(world))
    assert world.lock_holder is None
    world.crash_at = None
    swap.run(_deps(world))
    assert set(world.calls) == world.lock_seen_during
    assert world.lock_holder is None


def test_without_a_journal_the_executor_does_nothing(world: World, state_file: Path) -> None:
    assert swap.run(_deps(world)) == 'nothing'
    assert world.count == 0


def test_the_start_of_a_restore_is_read_from_its_stamp() -> None:
    started = swap.started_at(STAMP)
    assert (started.year, started.hour, started.tzinfo is not None) == (2026, 3, True)


# --- what a kill leaves at each journal step, and the next executor (C11-9, ch11 run 5) ----------------------

SWAPPED = {LIVE: True, BEFORE: False}
NOT_SWAPPED = {LIVE: True, RESTORE: True}
KILL_STATES: dict[str, tuple[int, dict[str, bool]]] = {
    'step 0, prepared': (0, NOT_SWAPPED),
    'step 1, offline': (swap.STEP_OFFLINE, NOT_SWAPPED),
    'step 2, work stopped': (swap.STEP_QUIESCE, NOT_SWAPPED),
    'step 3, live closed': (swap.STEP_CLOSE, {LIVE: False, RESTORE: True}),
    'inside step 4, both closed, no commit': (swap.STEP_CLOSE, {LIVE: False, RESTORE: False}),
    'inside step 4, committed, journal still 3': (swap.STEP_CLOSE, SWAPPED),
    'step 4, swapped': (swap.STEP_SET_ASIDE, SWAPPED),
    'step 5, checked': (swap.STEP_SWITCH, SWAPPED),
    'step 6, settled': (swap.STEP_SETTLE, SWAPPED),
    'step 7, read only': (swap.STEP_READ_ONLY, SWAPPED),
    'step 8, reconciled': (swap.STEP_RECONCILE, SWAPPED),
    'step 9, files back': (swap.STEP_FILES, SWAPPED),
}


def _journal_at(state_file: Path, step: int) -> None:
    journal = _prepared(state_file)
    if step:
        level = 'read_only' if step >= swap.STEP_READ_ONLY else 'offline'
        writer.advance(step, level, journal.model_copy(update={'step': step}))


@pytest.mark.parametrize('state', KILL_STATES, ids=list(KILL_STATES))
def test_a_kill_at_each_journal_step_is_finished_by_the_next_executor_with_the_live_name_never_gone(
    world: World, state_file: Path, state: str
) -> None:
    step, dbs = KILL_STATES[state]
    world.dbs = dict(dbs)
    world.sessions = {name: (4 if allow and name == LIVE else 0) for name, allow in dbs.items()}
    _journal_at(state_file, step)
    assert swap.run(_deps(world)) == 'done'
    assert world.dbs == SWAPPED
    assert not state_file.exists()
    assert world.calls.get('settle', 0) == int(step < swap.STEP_SETTLE)
    assert world.calls['health'] == 1
    assert world.renames == ([(LIVE, BEFORE), (RESTORE, LIVE)] if RESTORE in dbs else [])
    for seen in world.snapshots:
        assert LIVE in seen, seen


@pytest.mark.parametrize('step', [swap.STEP_CLOSE, swap.STEP_SET_ASIDE])
def test_the_two_transaction_state_of_an_older_executor_is_finished_forward(
    world: World, state_file: Path, step: int
) -> None:
    """{before, restore, no live}: an executor that renamed in two transactions was killed between them."""
    world.dbs = {BEFORE: False, RESTORE: True}
    world.sessions = {BEFORE: 0, RESTORE: 2}
    _journal_at(state_file, step)
    assert swap.run(_deps(world)) == 'done'
    assert world.dbs == SWAPPED
    assert world.renames == [(RESTORE, LIVE)]
    assert not state_file.exists()


def test_a_swap_transaction_that_fails_changes_no_name_and_the_step_is_tried_again(
    world: World, state_file: Path
) -> None:
    _prepared(state_file)
    world.fail['swap'] = 1
    assert swap.run(_deps(world)) == 'done'
    assert world.calls['swap'] == 1
    assert world.renames == [(LIVE, BEFORE), (RESTORE, LIVE)]
    assert world.dbs == SWAPPED
    for seen in world.snapshots:
        assert LIVE in seen, seen


def test_a_session_that_comes_back_before_the_commit_rolls_the_swap_back_and_the_retry_ends_it(
    world: World, state_file: Path
) -> None:
    _prepared(state_file)
    world.session_comes_back = RESTORE
    assert swap.run(_deps(world)) == 'done'
    assert world.renames == [(LIVE, BEFORE), (RESTORE, LIVE)]
    assert world.dbs == SWAPPED
    for seen in world.snapshots:
        assert LIVE in seen, seen


def test_a_swap_that_fails_every_try_keeps_both_names_and_the_next_executor_ends_it(
    world: World, state_file: Path
) -> None:
    _prepared(state_file)
    world.fail['swap'] = swap.FORWARD_TRIES
    with pytest.raises(swap.SwapStoppedError, match='restore stopped at step 4'):
        swap.run(_deps(world))
    assert world.dbs == {LIVE: False, RESTORE: False}
    held = maintenance_state.load(state_file)
    assert held is not None
    assert held.journal is not None
    assert held.journal.step == swap.STEP_CLOSE
    assert swap.run(_deps(world)) == 'done'
    assert world.dbs == SWAPPED
    assert world.renames == [(LIVE, BEFORE), (RESTORE, LIVE)]


# --- the cluster statements against PostgreSQL (pending the wave run) -------------------------------------


@pytest.fixture
def scratch_databases(pg_env: PgDatabase) -> Iterator[tuple[swap.PgCluster, str, str]]:
    first, second = (f'op_swap_{uuid.uuid4().hex[:8]}' for _ in range(2))
    with psycopg.connect(pg_env.server.conninfo(), autocommit=True) as conn:
        conn.execute(f'CREATE DATABASE {first}')
    engine = swap.super_engine(pg_env.settings, MAINTENANCE_DATABASE, autocommit=True)
    try:
        yield swap.PgCluster(engine, pg_env.settings.name), first, second
    finally:
        with psycopg.connect(pg_env.server.conninfo(), autocommit=True) as conn:
            for name in (first, second):
                conn.execute(f'DROP DATABASE IF EXISTS {name} WITH (FORCE)')
        engine.dispose()


@pytest.mark.db
def test_the_server_refuses_a_swap_while_a_session_is_connected_and_renames_nothing(
    pg_env: PgDatabase, scratch_databases: tuple[swap.PgCluster, str, str]
) -> None:
    cluster, first, second = scratch_databases
    with psycopg.connect(pg_env.server.conninfo(first)):
        with pytest.raises(OperationalError, match='being accessed by other users'):
            cluster.swap([(first, second)], opened=second)
        assert cluster.databases([first, second]) == {first: True}
        cluster.set_allow_connections(first, allow=False)
        assert cluster.terminate_sessions(first) == 0
    cluster.swap([(first, second)], opened=second)
    assert cluster.databases([first, second]) == {second: True}
    psycopg.connect(pg_env.server.conninfo(second)).close()
    assert cluster.size_bytes(second) > 0
    cluster.drop(second)
    assert cluster.databases([second]) == {}


@pytest.mark.db
def test_both_renames_of_a_swap_commit_together_or_not_at_all(
    pg_env: PgDatabase, scratch_databases: tuple[swap.PgCluster, str, str]
) -> None:
    """A database rename runs inside a transaction block (PostgreSQL 18 refuses only SET TABLESPACE there): the
    first rename is taken back when the second one fails."""
    cluster, first, second = scratch_databases
    third = f'{second}_x'
    with psycopg.connect(pg_env.server.conninfo(), autocommit=True) as conn:
        conn.execute(f'CREATE DATABASE {second}')
    try:
        with (
            psycopg.connect(pg_env.server.conninfo(second)),
            pytest.raises(OperationalError, match='being accessed by other users'),
        ):
            cluster.swap([(first, third), (second, first)], opened=first)
        assert cluster.databases([first, second, third]) == {first: True, second: True}
        cluster.set_allow_connections(first, allow=False)
        cluster.swap([(first, third), (second, first)], opened=first)
        assert cluster.databases([first, second, third]) == {first: True, third: False}
    finally:
        with psycopg.connect(pg_env.server.conninfo(), autocommit=True) as conn:
            conn.execute(f'DROP DATABASE IF EXISTS {third} WITH (FORCE)')


@pytest.mark.db
def test_a_second_executor_on_the_server_does_not_get_the_lock_while_the_first_holds_it(
    pg_env: PgDatabase,
) -> None:
    engines = [
        swap.super_engine(pg_env.settings, MAINTENANCE_DATABASE, autocommit=True) for _ in range(2)
    ]
    try:
        first, second = (swap.PgCluster(e, pg_env.settings.name) for e in engines)
        with first.singleton() as held:
            assert held
            with second.singleton() as also:
                assert not also
        with second.singleton() as after:
            assert after
    finally:
        for engine in engines:
            engine.dispose()


@pytest.mark.db
def test_the_superuser_ends_the_application_roles_sessions(
    pg_env: PgDatabase, scratch_databases: tuple[swap.PgCluster, str, str]
) -> None:
    cluster, _first, _second = scratch_databases
    with psycopg.connect(pg_env.conninfo('app')):
        assert cluster.terminate_sessions(pg_env.settings.name) == 0


def test_the_executor_is_a_routed_task_with_no_job_kind_on_purpose() -> None:
    from src.config.job_kinds import KIND_BY_TASK
    from src.config.queue import TaskQueues
    from src.config.task_routes import NON_JOB_TASKS, ROUTES

    assert ROUTES[swap.SWAP_TASK] == TaskQueues.BACKUP
    assert swap.SWAP_TASK in NON_JOB_TASKS
    for name in NON_JOB_TASKS:
        assert name in ROUTES, name
        assert name not in KIND_BY_TASK, name


# --- undo: the same executor with the names swapped -----------------------------------------------------------

UNDO_STAMP = '20261202090000'
UNDONE = f'{LIVE}_undone_{UNDO_STAMP}'


def _undo_world() -> World:
    return World(dbs={LIVE: True, BEFORE: False}, sessions={LIVE: 3, BEFORE: 0})


def _undo_prepared() -> RestoreJournal:
    journal = RestoreJournal(
        run_id=RUN_ID,
        target_id=TARGET_ID,
        stamp=UNDO_STAMP,
        step=0,
        restore_db=BEFORE,
        before_db=swap.undone_name(LIVE, UNDO_STAMP),
        updated_at='2026-12-02T09:00:00+00:00',
    )
    writer.enter('read_only', 'restore', RUN_ID, journal=journal)
    return journal


def test_an_undo_brings_the_kept_library_back_and_drops_the_restored_one(state_file: Path) -> None:
    w = _undo_world()
    journal = _undo_prepared()
    assert swap.is_undo(journal, LIVE)
    assert swap.run(_deps(w)) == 'done'
    assert w.dbs == {LIVE: True}
    assert w.renames == [(LIVE, UNDONE), (BEFORE, LIVE)]
    assert not state_file.exists()


def test_a_restore_journal_is_not_an_undo(state_file: Path) -> None:
    assert not swap.is_undo(_prepared(state_file), LIVE)


def _repository_away(world: World) -> swap.SwapDeps:
    def away(journal: RestoreJournal) -> None:
        raise ResticFailedError('the repository cannot be listed', exit_code=1)

    return replace(_deps(world), reconcile=away)


def test_an_undo_ends_maintenance_while_the_backup_place_is_away(state_file: Path) -> None:
    w = _undo_world()
    _undo_prepared()
    assert swap.run(_repository_away(w)) == 'done'
    assert w.dbs == {LIVE: True}
    assert not state_file.exists()
    assert w.calls['files'] == 1


def test_a_restore_waits_offline_while_the_backup_place_is_away(state_file: Path) -> None:
    w = World()
    _prepared(state_file)
    with pytest.raises(swap.SwapStoppedError) as raised:
        swap.run(_repository_away(w))
    assert raised.value.step == swap.STEP_RECONCILE
    held = maintenance_state.load(state_file)
    assert held is not None
    assert held.state.level == 'offline'
    assert w.calls.get('files', 0) == 0


@pytest.mark.parametrize('crash_at', range(1, 40, 3))
def test_an_undo_crashed_anywhere_ends_the_same_when_run_again(
    state_file: Path, monkeypatch: pytest.MonkeyPatch, crash_at: int
) -> None:
    w = _undo_world()
    _counting(w, monkeypatch)
    _undo_prepared()
    w.crash_at = crash_at
    try:
        swap.run(_deps(w))
    except Crash:
        w.crash_at = None
        if state_file.exists():
            swap.run(_deps(w))
    assert w.dbs == {LIVE: True}
    assert not state_file.exists()
    for seen in w.snapshots:
        assert LIVE in seen, seen


def test_an_undo_taken_back_before_the_renames_keeps_the_kept_library(state_file: Path) -> None:
    w = _undo_world()
    w.running = 1
    _undo_prepared()
    assert swap.run(_deps(w)) == 'rolled_back'
    assert w.dbs == {LIVE: True, BEFORE: False}
    assert w.rollbacks == ['jobs_still_running']
    assert not state_file.exists()


# --- one restore lock per install, offline ---------------------------------------------------------------


class _RecordingConnection:
    def __init__(self, statements: list[tuple[str, dict[str, Any]]]) -> None:
        self.statements = statements

    def __enter__(self) -> _RecordingConnection:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def execute(self, statement: Any, params: dict[str, Any]) -> Any:
        self.statements.append((str(statement), params))

        class _Result:
            @staticmethod
            def scalar_one() -> bool:
                return True

        return _Result()


class _RecordingEngine:
    def __init__(self) -> None:
        self.statements: list[tuple[str, dict[str, Any]]] = []

    def connect(self) -> _RecordingConnection:
        return _RecordingConnection(self.statements)


def test_the_restore_lock_is_keyed_by_the_live_database_name_so_two_installs_do_not_share_it() -> (
    None
):
    engine = _RecordingEngine()
    cluster = swap.PgCluster(fake_as(Engine, engine), 'op_install_a')
    with cluster.singleton() as held:
        assert held
    take, release = engine.statements
    assert 'hashtext(:key)' in take[0]
    assert 'hashtext(:key)' in release[0]
    assert take[1] == release[1] == {'class': 110, 'key': 'op_install_a'}


@pytest.mark.db
def test_two_installs_on_one_server_each_get_their_own_restore_lock(pg_env: PgDatabase) -> None:
    engines = [
        swap.super_engine(pg_env.settings, MAINTENANCE_DATABASE, autocommit=True) for _ in range(2)
    ]
    try:
        first, second = (
            swap.PgCluster(e, name)
            for e, name in zip(engines, ('op_install_a', 'op_install_b'), strict=True)
        )
        with first.singleton() as held:
            assert held
            with second.singleton() as other:
                assert other
    finally:
        for engine in engines:
            engine.dispose()
