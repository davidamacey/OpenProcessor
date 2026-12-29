"""The seed cache's upkeep (``fixtures.seed_janitor``) and the seed server's prune and unclean-stop rules,
offline: a recorded fake connection for the janitor, a temporary folder for the data directory.

What needs a server (the drops themselves) is the wave run of ``tests/db/test_seed_cache.py``."""

from __future__ import annotations

import os
import socket
from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING, Any

import pytest
from fixtures import seed_cache, seed_server
from fixtures.seed_janitor import CacheJanitor


if TYPE_CHECKING:
    from collections.abc import Iterator
    from pathlib import Path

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


@pytest.mark.parametrize(
    ('make_room', 'dropped'),
    [
        (True, ['op_seed_oldest', 'op_seed_older']),
        (False, []),
    ],
)
def test_a_servers_own_cache_makes_room_before_it_builds_the_next_seed(
    monkeypatch: pytest.MonkeyPatch, make_room: bool, dropped: list[str]
) -> None:
    """A run's own server lives in the memory or on the disk of one CI runner: the seeds of a whole run (about
    86 GiB) filled it, because the cap was applied once, before the first build. The seed server keeps its cap
    for the start of a run and the prune."""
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
            make_room=make_room,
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
    assert drops == dropped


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


# --- an unclean stop ----------------------------------------------------------------------------------


def _folder(root: Path, *, pid_file: bool) -> Path:
    data = root / seed_server.DATA_DIR_NAME
    (data / '18' / 'docker' / 'base').mkdir(parents=True)
    (data / '18' / 'docker' / 'base' / 'rel').write_text('x')
    (data / 'stray').write_text('x')
    if pid_file:
        (data / '18' / 'docker' / 'postmaster.pid').write_text('1')
    return data


def test_a_folder_whose_server_left_its_pid_file_and_does_not_answer_is_emptied(
    tmp_path: Path,
) -> None:
    data = _folder(tmp_path, pid_file=True)
    found = seed_server.forget_unclean(data, down=lambda _url: True, stopped=lambda: True)
    assert [f.rsplit('/', 3)[-1] for f in found] == ['postmaster.pid']
    assert data.is_dir()
    assert list(data.iterdir()) == []


def test_a_folder_after_a_clean_shutdown_is_kept(tmp_path: Path) -> None:
    data = _folder(tmp_path, pid_file=False)
    assert seed_server.forget_unclean(data, down=lambda _url: True, stopped=lambda: True) == []
    assert (data / '18' / 'docker' / 'base' / 'rel').is_file()


def test_a_server_that_answers_is_never_touched(tmp_path: Path) -> None:
    data = _folder(tmp_path, pid_file=True)
    assert seed_server.forget_unclean(data, down=lambda _url: False, stopped=lambda: True) == []
    assert (data / '18' / 'docker' / 'postmaster.pid').is_file()


def test_only_a_folder_named_for_the_seed_cache_is_ever_emptied(tmp_path: Path) -> None:
    other = tmp_path / 'home'
    (other / 'docker').mkdir(parents=True)
    (other / 'postmaster.pid').write_text('1')
    with pytest.raises(ValueError, match='test-seed-pg'):
        seed_server.forget_unclean(other, down=lambda _url: True, stopped=lambda: True)
    assert (other / 'postmaster.pid').is_file()


def _boom(*_args: object) -> bool:
    raise OSError('ambiguous')


def test_a_probe_that_raises_or_a_server_that_is_not_plainly_down_refuses(tmp_path: Path) -> None:
    data = _folder(tmp_path, pid_file=True)
    assert seed_server.forget_unclean(data, down=_boom, stopped=lambda: True) == []
    assert seed_server.forget_unclean(data, down=lambda _u: True, stopped=_boom) == []
    assert (data / '18' / 'docker' / 'postmaster.pid').is_file()


def test_a_running_container_refuses_even_when_the_port_is_closed(tmp_path: Path) -> None:
    data = _folder(tmp_path, pid_file=True)
    assert seed_server.forget_unclean(data, down=lambda _u: True, stopped=lambda: False) == []
    assert (data / '18' / 'docker' / 'postmaster.pid').is_file()


def test_a_symlinked_data_folder_is_refused(tmp_path: Path) -> None:
    data = _folder(tmp_path, pid_file=True)
    link = tmp_path / 'test-seed-pg-link' / 'test-seed-pg'
    link.parent.mkdir()
    link.symlink_to(data)
    with pytest.raises(ValueError, match='real folder'):
        seed_server.forget_unclean(link, down=lambda _u: True, stopped=lambda: True)
    assert (data / '18' / 'docker' / 'postmaster.pid').is_file()


def test_only_a_refused_connection_counts_as_no_listener() -> None:
    assert seed_server.no_listener('postgresql://u:p@127.0.0.1:1/postgres') is True
