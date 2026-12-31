"""The seed cache's upkeep (``fixtures.seed_janitor``) and its prune rules, offline: a recorded fake
connection.

What needs a server (the drops themselves) is the wave run of ``tests/db/test_seed_cache.py``."""

from __future__ import annotations

import os
import socket
import subprocess
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import pytest
from fixtures import seed_cache
from fixtures.seed_janitor import CacheJanitor, pid_alive


if TYPE_CHECKING:
    from collections.abc import Iterator

NOW = datetime(2026, 12, 15, 12, 0, tzinfo=UTC)
HOUR = timedelta(hours=1)
GIB = 2**30


class _Cursor:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self._rows

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows[0] if self._rows else None


class _Conn:
    """Records each statement; answers a query from ``answers`` by a fragment of its text."""

    def __init__(self, log: list[str], answers: dict[str, list[tuple[Any, ...]]]) -> None:
        self.log, self.answers = log, answers

    def __enter__(self) -> _Conn:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def execute(self, query: Any, params: Any = None) -> _Cursor:
        text = query if isinstance(query, str) else query.as_string(None)
        self.log.append(text if params is None else f'{text} {params}')
        for fragment, rows in self.answers.items():
            if fragment in text:
                return _Cursor(rows)
        return _Cursor([])


class _Locks:
    """Every lock is free except the named ones."""

    def __init__(self, busy: set[str]) -> None:
        self.busy = busy
        self.held: list[str] = []

    @contextmanager
    def hold(self, name: str, *, shared: bool = False, wait: bool = True) -> Iterator[bool]:
        free = name not in self.busy
        self.held.append(name)
        yield free


def _entry(name: str, recipe: str, *, age: timedelta, used: timedelta = HOUR, base: str = 'b' * 64):
    return (name, recipe, base, NOW - age, NOW - used, GIB, '')


def _janitor(
    entries: list[tuple[Any, ...]],
    *,
    busy: set[str] | None = None,
    runs: list[tuple[Any, ...]] | None = None,
) -> tuple[CacheJanitor, list[str]]:
    log: list[str] = []
    janitor = CacheJanitor(lambda _db: '', 'run-x', cap_gb=100.0)
    janitor._locks = _Locks(busy or set())
    registry = {
        'SELECT now()': [(NOW,)],
        'FROM seed_cache_entries': entries,
        'FROM seed_runs': runs or [],
    }
    admin = {
        "LIKE 'op\\_seed\\_%'": [(e[0],) for e in entries],
        'SELECT 1 FROM pg_database': [(1,)],
    }
    janitor._registry = lambda: _Conn(log, registry)
    janitor._admin = lambda: _Conn(log, admin)
    return janitor, log


def test_a_prune_drops_the_old_entries_and_never_a_test_copy_and_ends_with_a_checkpoint() -> None:
    janitor, log = _janitor(
        [
            _entry('op_seed_old', 'm:old', age=7 * HOUR),
            _entry('op_seed_new', 'm:new', age=HOUR),
        ]
    )
    report = janitor.prune()
    assert report.entries == ['op_seed_old']
    assert (report.freed_bytes, report.kept_bytes) == (GIB, GIB)
    drops = [s for s in log if s.startswith('DROP DATABASE')]
    assert drops == [
        'DROP DATABASE IF EXISTS "op_seed_old" WITH (FORCE)',
    ]
    assert any(
        s.startswith('DELETE FROM seed_cache_entries WHERE') and 'op_seed_old' in s for s in log
    )
    assert log[-1] == 'CHECKPOINT'
    assert report.summary() == 'pruned 1 seed databases (1.0 GiB), 1.0 GiB kept'


def test_a_prune_leaves_an_entry_a_build_or_a_copy_holds() -> None:
    janitor, log = _janitor(
        [_entry('op_seed_old', 'm:old', age=7 * HOUR)], busy={'seed:m:old:' + 'b' * 16}
    )
    assert janitor.prune().entries == []
    assert not any(s.startswith('DROP DATABASE IF EXISTS "op_seed_old"') for s in log)


def test_a_prune_over_the_cap_keeps_the_base_in_use_and_drops_the_older_one() -> None:
    janitor, _log = _janitor(
        [
            _entry('op_seed_a', 'm:a', age=HOUR, used=3 * HOUR, base='a' * 64),
            _entry('op_seed_b', 'm:b', age=HOUR, used=timedelta(minutes=1), base='c' * 64),
        ]
    )
    janitor._cap_gb = 1.0
    assert janitor.prune().entries == ['op_seed_a']


def test_the_cache_makes_room_before_it_builds_the_next_seed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The seeds of a whole run are about 86 GiB: they filled a CI runner, and the seed server passed its cap by tens of
    GB, because the cap was applied once, before the first build."""
    monkeypatch.delenv('OP_TEST_SEED_CACHE_GB', raising=False)
    janitor, log = _janitor(
        [
            _entry('op_seed_oldest', 'm:oldest', age=HOUR, used=3 * HOUR),
            _entry('op_seed_older', 'm:older', age=HOUR, used=2 * HOUR),
            _entry('op_seed_newest', 'm:newest', age=HOUR, used=HOUR),
        ]
    )
    cache = seed_cache.SeedCache(
        seed_cache.CacheSetup(
            conninfo=lambda _db: '',
            build_base=lambda _name: None,
            template_parts=dict,
            image_id='i',
            server_command=[],
            run_id='run-x',
            worker='main',
            cap_gb=1.0,
        )
    )
    cache._locks, cache._registry, cache._admin = janitor._locks, janitor._registry, janitor._admin

    def stop_at_the_recipe(_conninfo: str) -> None:
        raise RuntimeError('the recipe would run now')

    monkeypatch.setattr(seed_cache, 'recipe_connection', stop_at_the_recipe)
    with pytest.raises(RuntimeError, match='the recipe would run now'):
        cache._build(seed_cache.Seed(_recipe), 'op_base', 'b' * 64, None, seed_cache.CopyTiming())
    created = next(i for i, s in enumerate(log) if s.startswith('CREATE DATABASE'))
    drops = [s.split('"')[1] for s in log[:created] if s.startswith('DROP DATABASE')]
    assert drops == ['op_seed_oldest', 'op_seed_older']


def _recipe(_conn: Any) -> dict[str, Any]:
    return {'project': 'p'}


def _over_cap(runs: list[tuple[Any, ...]]) -> CacheJanitor:
    janitor, _log = _janitor(
        [
            _entry('op_seed_a', 'm:a', age=HOUR, used=3 * HOUR, base='a' * 64),
            _entry('op_seed_b', 'm:b', age=HOUR, used=timedelta(minutes=1), base='c' * 64),
        ],
        runs=runs,
    )
    janitor._cap_gb = 1.0
    return janitor


def test_a_server_start_prune_keeps_the_cap_off_while_a_run_is_live() -> None:
    live = [('run-live', socket.gethostname(), os.getpid(), NOW)]
    assert _over_cap(live).prune(on_start=True).entries == []
    assert _over_cap(live).prune().entries == ['op_seed_a']  # make test-seed-prune keeps the cap


def test_a_server_start_prune_applies_the_cap_when_no_run_is_live() -> None:
    assert _over_cap([]).prune(on_start=True).entries == ['op_seed_a']


def test_a_blank_cap_variable_falls_back_to_the_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OP_TEST_SEED_CACHE_GB', '')
    assert _over_cap([])._cap_bytes() == 1.0 * 2**30


def test_a_process_that_ended_is_not_alive_before_its_parent_has_taken_its_exit_code() -> None:
    """A stopped round leaves its test workers so for a moment, and the seed server must go with it all the same."""
    with subprocess.Popen(['sleep', '60']) as child:
        assert pid_alive(child.pid)
        child.kill()
        os.waitid(os.P_PID, child.pid, os.WEXITED | os.WNOWAIT)  # ended, and still in the table
        assert not pid_alive(child.pid)
