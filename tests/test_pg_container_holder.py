"""The test PostgreSQL container is removed when it fails to start.

``DockerContainer.__enter__`` stops the container when ``start`` raises
(testcontainers-python, core/container.py); ``_ContainerHolder`` calls ``start`` directly, so a
container that was created and then failed its readiness wait stayed on the host until the
reaper found it.
"""

from __future__ import annotations

import sys
import types
from typing import Any, ClassVar

import pytest
from fixtures.postgres import (
    POSTGRES_IMAGE,
    SERVER_COMMAND,
    URL_ENV,
    DatabaseUnavailable,
    _ContainerHolder,
    pg_server,
)


class _FailingContainer:
    instances: list[_FailingContainer]

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        self.stopped = 0
        type(self).instances.append(self)

    def with_command(self, _command: list[str]) -> _FailingContainer:
        return self

    def with_tmpfs_mount(self, *_paths: str) -> _FailingContainer:
        return self

    def start(self) -> None:
        raise RuntimeError('readiness wait timed out')

    def stop(self) -> None:
        self.stopped += 1


def test_a_container_that_fails_to_start_is_stopped(monkeypatch: pytest.MonkeyPatch) -> None:
    _stand_in_postgres(monkeypatch, _FailingContainer)

    holder = _ContainerHolder()
    holder.start()

    assert holder.server is None
    assert holder.error is not None
    assert 'readiness wait timed out' in holder.error
    assert [c.stopped for c in _FailingContainer.instances] == [1]


class _RecordingContainer(_FailingContainer):
    args: tuple[Any, ...]
    command: list[str]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        type(self).args = args

    def with_command(self, command: list[str]) -> _RecordingContainer:
        type(self).command = command
        return self


def test_the_container_runs_the_products_image_built_first_and_preloads_vchord(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The server is the product's own image (docker/postgres), built before the container starts,
    and its command preloads VectorChord as docker-compose.yml does."""
    _stand_in_postgres(monkeypatch, _RecordingContainer)
    built: list[str] = []

    def build() -> str:
        built.append('x')
        return POSTGRES_IMAGE

    monkeypatch.setattr('fixtures.postgres.ensure_postgres_image', build)

    _ContainerHolder().start()

    assert built == ['x']
    assert _RecordingContainer.args[0] == POSTGRES_IMAGE
    assert 'shared_preload_libraries=vchord,pg_stat_statements' in ' '.join(SERVER_COMMAND)


def test_an_image_that_cannot_be_built_is_reported_as_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _stand_in_postgres(monkeypatch, _StartedContainer)

    def fail() -> str:
        raise RuntimeError('no docker daemon')

    monkeypatch.setattr('fixtures.postgres.ensure_postgres_image', fail)
    holder = _ContainerHolder()
    holder.start()

    assert holder.server is None
    assert holder.error is not None
    assert 'no docker daemon' in holder.error
    assert _StartedContainer.instances == []


class _StartedContainer(_FailingContainer):
    def start(self) -> None:
        pass

    def get_container_host_ip(self) -> str:
        return '127.0.0.1'

    def get_exposed_port(self, _port: int) -> int:
        return 5432


def _stand_in_postgres(monkeypatch: pytest.MonkeyPatch, container: type[_FailingContainer]) -> None:
    container.instances = []
    monkeypatch.setattr('fixtures.postgres.ensure_postgres_image', lambda: POSTGRES_IMAGE)
    module = types.ModuleType('testcontainers.community.postgres')
    module.PostgresContainer = container  # type: ignore[attr-defined]  # a stand-in module
    monkeypatch.setitem(sys.modules, 'testcontainers.community.postgres', module)


def test_a_process_starts_its_own_container_and_removes_it_at_the_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(URL_ENV, raising=False)
    _stand_in_postgres(monkeypatch, _StartedContainer)
    monkeypatch.setattr('fixtures.postgres.psycopg.connect', lambda *_a, **_k: _Connection())

    fixture = pg_server.__wrapped__()
    server = next(fixture)

    assert (server.host, server.port) == ('127.0.0.1', 5432)
    assert [c.stopped for c in _StartedContainer.instances] == [0]
    fixture.close()
    assert [c.stopped for c in _StartedContainer.instances] == [1]


def test_the_superusers_password_is_set_again_on_a_server_of_its_own(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The image's entrypoint hashed it with 4,096 iterations; ``scram_iterations=1`` applies only to
    passwords set from now on (https://www.postgresql.org/docs/18/runtime-config-connection.html)."""
    monkeypatch.delenv(URL_ENV, raising=False)
    _stand_in_postgres(monkeypatch, _StartedContainer)
    _Connection.executed = []
    monkeypatch.setattr('fixtures.postgres.psycopg.connect', lambda *_a, **_k: _Connection())

    fixture = pg_server.__wrapped__()
    next(fixture)
    fixture.close()

    [statement] = [repr(s) for s in _Connection.executed]
    assert 'ALTER ROLE' in statement
    assert "Identifier('op_super')" in statement
    assert "Literal('op-test-super-password')" in statement


def test_the_test_server_runs_the_non_durable_settings_and_keeps_synchronous_commit() -> None:
    """Plan 5.1: the settings of the per-worker servers (and, by a test of its own, the seed server's)."""
    command = ' '.join(SERVER_COMMAND)
    for setting in (
        'scram_iterations=1',
        'maintenance_work_mem=1GB',
        'wal_level=minimal',
        'max_wal_senders=0',
        'fsync=off',
        'full_page_writes=off',
    ):
        assert f'-c {setting}' in command
    assert 'synchronous_commit' not in command  # it stays on: VACUUM must see the load committed


def test_a_server_that_wal_level_minimal_would_refuse_is_not_configured() -> None:
    """At ``wal_level=minimal`` the server will not start with ``max_wal_senders`` above zero
    (https://www.postgresql.org/docs/18/runtime-config-wal.html)."""
    settings = dict(pair.split('=', 1) for pair in SERVER_COMMAND if '=' in pair)
    assert settings['wal_level'] == 'minimal'
    assert settings['max_wal_senders'] == '0'


def test_a_server_named_by_the_url_is_used_and_no_container_is_started(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(URL_ENV, 'postgresql://op_super:secret@db.example:5433/postgres')
    _stand_in_postgres(monkeypatch, _StartedContainer)
    monkeypatch.setattr('fixtures.postgres.psycopg.connect', lambda *_a, **_k: _Connection())

    _Connection.executed = []

    fixture = pg_server.__wrapped__()
    server = next(fixture)
    fixture.close()

    assert (server.host, server.port) == ('db.example', 5433)
    assert _StartedContainer.instances == []
    assert _Connection.executed == []  # a server that is not ours keeps its passwords


def test_a_container_that_cannot_start_is_reported_as_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(URL_ENV, raising=False)
    _stand_in_postgres(monkeypatch, _FailingContainer)

    with pytest.raises(DatabaseUnavailable, match='readiness wait timed out'):
        next(pg_server.__wrapped__())


class _Connection:
    executed: ClassVar[list[Any]] = []

    def __enter__(self) -> _Connection:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None

    def execute(self, statement: Any) -> None:
        type(self).executed.append(statement)
