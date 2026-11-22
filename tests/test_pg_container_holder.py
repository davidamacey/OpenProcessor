"""The test PostgreSQL container is removed when it fails to start.

``DockerContainer.__enter__`` stops the container when ``start`` raises
(testcontainers-python, core/container.py); ``_ContainerHolder`` calls ``start`` directly, so a
container that was created and then failed its readiness wait stayed on the host until the
reaper found it.
"""

from __future__ import annotations

import sys
import types
from typing import Any

import pytest
from fixtures.postgres import URL_ENV, DatabaseUnavailable, _ContainerHolder, pg_server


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


class _StartedContainer(_FailingContainer):
    def start(self) -> None:
        pass

    def get_container_host_ip(self) -> str:
        return '127.0.0.1'

    def get_exposed_port(self, _port: int) -> int:
        return 5432


def _stand_in_postgres(monkeypatch: pytest.MonkeyPatch, container: type[_FailingContainer]) -> None:
    container.instances = []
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


def test_a_server_named_by_the_url_is_used_and_no_container_is_started(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(URL_ENV, 'postgresql://op_super:secret@db.example:5433/postgres')
    _stand_in_postgres(monkeypatch, _StartedContainer)
    monkeypatch.setattr('fixtures.postgres.psycopg.connect', lambda *_a, **_k: _Connection())

    fixture = pg_server.__wrapped__()
    server = next(fixture)
    fixture.close()

    assert (server.host, server.port) == ('db.example', 5433)
    assert _StartedContainer.instances == []


def test_a_container_that_cannot_start_is_reported_as_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv(URL_ENV, raising=False)
    _stand_in_postgres(monkeypatch, _FailingContainer)

    with pytest.raises(DatabaseUnavailable, match='readiness wait timed out'):
        next(pg_server.__wrapped__())


class _Connection:
    def __enter__(self) -> _Connection:
        return self

    def __exit__(self, *_exc: object) -> None:
        return None
