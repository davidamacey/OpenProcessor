"""The seed server's helper (``tests/fixtures/seed_server.py``) and its compose file, offline.

The helper's ``url``, ``status`` and ``reset`` run against a recorded fake connection and a fake Docker
runner; the compose file is read as data. Plan: ``docs/design/db_test_speed_plan.md`` section 5.4.
"""

from __future__ import annotations

import os
import re
import socket
from datetime import UTC, datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any

import yaml
from fixtures import postgres, seed_cache, seed_server


if TYPE_CHECKING:
    import pytest


COMPOSE = Path(__file__).resolve().parents[2] / 'docker' / 'test' / 'compose.seed.yml'


class FakeCursor:
    def __init__(self, rows: list[tuple[Any, ...]]) -> None:
        self._rows = rows

    def fetchall(self) -> list[tuple[Any, ...]]:
        return self._rows

    def fetchone(self) -> tuple[Any, ...] | None:
        return self._rows[0] if self._rows else None


class FakeConnection:
    """Records every statement as text; answers a SELECT from ``answers`` by a fragment of its text."""

    def __init__(
        self, log: list[tuple[str, str]], dbname: str, answers: dict[str, list[tuple[Any, ...]]]
    ) -> None:
        self.log, self.dbname, self.answers = log, dbname, answers

    def __enter__(self) -> FakeConnection:
        return self

    def __exit__(self, *exc: object) -> None:
        return None

    def execute(self, query: Any, params: Any = None) -> FakeCursor:
        text = query if isinstance(query, str) else query.as_string(None)
        self.log.append((self.dbname, text))
        for fragment, rows in self.answers.items():
            if fragment in text:
                return FakeCursor(rows)
        return FakeCursor([])


def fake_connect(log: list[tuple[str, str]], answers: dict[str, list[tuple[Any, ...]]]) -> Any:
    def connect(url: str, dbname: str) -> FakeConnection:
        assert url.startswith('postgresql://op_super:')
        return FakeConnection(log, dbname, answers)

    return connect


def test_url_is_built_from_the_port_and_the_test_superuser(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv('OP_TEST_SEED_SERVER_PORT', raising=False)
    assert (
        seed_server.url()
        == f'postgresql://op_super:{postgres._PASSWORDS["super"]}@127.0.0.1:4620/postgres'
    )
    monkeypatch.setenv('OP_TEST_SEED_SERVER_PORT', '4777')
    assert seed_server.url().endswith('@127.0.0.1:4777/postgres')


def test_status_prints_size_count_and_both_image_ids() -> None:
    answers: dict[str, list[tuple[Any, ...]]] = {
        'datname = ': [(1,)],
        'seed_cache_entries': [(3, 5_368_709_120)],
    }
    text = seed_server.status(
        fake_connect([], answers), lambda _c, _i: ('sha256:aaa', 'sha256:bbb')
    )
    assert 'entries: 3' in text
    assert 'cache size: 5.0 GiB' in text
    assert 'running container image: sha256:aaa' in text
    assert f'{postgres.POSTGRES_IMAGE} image: sha256:bbb' in text
    assert 'MISMATCH' in text


def test_status_says_match_when_the_image_ids_agree() -> None:
    text = seed_server.status(
        fake_connect([], {'datname = ': [(1,)], 'seed_cache_entries': [(0, 0)]}),
        lambda _c, _i: ('sha256:same',) * 2,
    )
    assert 'MISMATCH' not in text
    assert 'images match' in text


def test_status_on_a_fresh_server_reports_an_empty_cache_without_reading_the_registry() -> None:
    log: list[tuple[str, str]] = []
    text = seed_server.status(fake_connect(log, {}), lambda _c, _i: ('sha256:same',) * 2)
    assert 'entries: 0' in text
    assert 'registry: none yet (no seed built on this server)' in text
    assert all(db == 'postgres' for db, _ in log)


def test_reset_emits_only_drop_database_and_registry_statements() -> None:
    log: list[tuple[str, str]] = []
    answers = {
        'FROM pg_database': [
            ('op_seed_registry',),
            ('op_seed_base_ab12',),
            ('op_seed_cd34',),
            ('op_t_run_gw0_1',),
        ],
    }
    seed_server.reset(fake_connect(log, answers))
    statements = [text for _db, text in log if 'FROM pg_database' not in text]
    allowed = ('ALTER DATABASE', 'DROP DATABASE', 'DELETE FROM "seed_')
    assert statements, 'nothing was reset'
    assert all(s.startswith(allowed) for s in statements), statements
    dropped = [s for s in statements if s.startswith('DROP DATABASE')]
    assert len(dropped) == 3
    assert all('"op_seed_registry"' not in s for s in statements)
    assert all('WITH (FORCE)' in s for s in dropped)
    assert {'seed_cache_entries', 'seed_runs'} <= {
        s.split()[2].strip('"') for s in statements if s.startswith('DELETE')
    }


def test_reset_runs_on_the_maintenance_database_and_the_registry_only() -> None:
    log: list[tuple[str, str]] = []
    seed_server.reset(
        fake_connect(log, {'FROM pg_database': [('op_seed_registry',), ('op_seed_x',)]})
    )
    assert {db for db, _ in log} <= {'postgres', 'op_seed_registry'}


def test_reset_without_a_registry_drops_nothing_else() -> None:
    log: list[tuple[str, str]] = []
    seed_server.reset(fake_connect(log, {'FROM pg_database': []}))
    assert not [t for _d, t in log if t.startswith(('DROP', 'DELETE'))]


def _compose() -> dict[str, Any]:
    return yaml.safe_load(COMPOSE.read_text())


def _settings(command: list[str]) -> dict[str, str]:
    pairs = [command[i + 1] for i, a in enumerate(command) if a == '-c']
    return dict(p.split('=', 1) for p in pairs)


def test_compose_service_shape() -> None:
    svc = _compose()['services']['seed-pg']
    assert svc['restart'] == 'no'
    assert svc['stop_signal'] == 'SIGINT'  # a fast shutdown, with test sessions still connected
    assert svc['shm_size'] == '16gb'
    assert svc['healthcheck']['test'][0] in ('CMD', 'CMD-SHELL')
    assert 'pg_isready' in ' '.join(svc['healthcheck']['test'])
    assert svc['ports'] == ['127.0.0.1:${OP_TEST_SEED_SERVER_PORT:-4620}:5432']
    assert svc['image'] == '${POSTGRES_IMAGE:-' + postgres.POSTGRES_IMAGE + '}'
    assert svc['environment']['POSTGRES_PASSWORD'] == postgres._PASSWORDS['super']
    assert svc['environment']['POSTGRES_USER'] == 'op_super'


def test_the_databases_are_in_memory_under_100_gb_and_never_on_a_disk() -> None:
    svc = _compose()['services']['seed-pg']
    assert svc['volumes'] == ['/etc/passwd:/etc/passwd:ro']
    (data,) = svc['tmpfs']
    size = re.fullmatch(rf'{postgres.PG_VOLUME}:size=(\d+)g,mode=0700,uid=.*,gid=.*', data)
    assert size, data
    shared = int(svc['shm_size'].removesuffix('gb'))
    assert seed_cache.DEFAULT_CACHE_GB < int(size[1]) <= 100 - shared


def test_compose_is_non_durable_like_the_workers_and_keeps_synchronous_commit() -> None:
    """fsync and full_page_writes off as on every worker server; synchronous_commit on, because with it off a
    VACUUM after a bulk load cannot mark pages all-visible (the comment of ``postgres.SERVER_COMMAND``)."""
    mine = _settings(_compose()['services']['seed-pg']['command'])
    shared = _settings(postgres.SERVER_COMMAND)
    non_durable = {'fsync': 'off', 'full_page_writes': 'off', 'synchronous_commit': 'on'}
    twelve_builders = {'max_wal_size': '8GB'}
    assert mine == {**shared, **non_durable, **twelve_builders}


def test_live_runs_names_the_runs_whose_process_is_there() -> None:
    now = datetime(2026, 12, 30, tzinfo=UTC)
    host = socket.gethostname()
    here, gone = ('run-here', host, os.getpid(), now), ('run-gone', host, 2**22 + 1, now)
    answers: dict[str, list[tuple[Any, ...]]] = {
        'datname = ': [(1,)],
        'SELECT now()': [(now,)],
        'FROM seed_runs': [here, gone],
    }
    assert seed_server.live_runs(fake_connect([], answers)) == [
        f'run-here ({host}, pid {os.getpid()})'
    ]
    assert seed_server.live_runs(fake_connect([], {})) == []
