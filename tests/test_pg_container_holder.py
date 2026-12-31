"""The test PostgreSQL container is removed when it fails to start.

``DockerContainer.__enter__`` stops the container when ``start`` raises
(testcontainers-python, core/container.py); ``_ContainerHolder`` calls ``start`` directly, so a
container that was created and then failed its readiness wait stayed on the host until the
reaper found it.
"""

from __future__ import annotations

import re
import sys
import types
from pathlib import Path
from typing import Any, ClassVar

import pytest
from docker.errors import APIError, NotFound
from fixtures.containers import DOCKER_CLIENT, ContainerNotRemovedWarning, remove_container
from fixtures.postgres import (
    DATA_ON_DISK_ENV,
    DATA_SIZE,
    IMAGE_BUILT_ENV,
    PG_VOLUME,
    POSTGRES_IMAGE,
    SERVER_COMMAND,
    URL_ENV,
    DatabaseUnavailable,
    _ContainerHolder,
    ensure_postgres_image,
    pg_server,
)
from requests.exceptions import ReadTimeout


class _FailingContainer:
    instances: list[_FailingContainer]

    def __init__(self, *_args: Any, **_kwargs: Any) -> None:
        self.stopped = 0
        self.ports: dict[str, Any] = {}
        type(self).instances.append(self)

    def with_command(self, _command: list[str]) -> _FailingContainer:
        return self

    def with_tmpfs_mount(self, _path: str, *, size: str) -> _FailingContainer:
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
    kwargs: dict[str, Any]
    command: list[str]
    tmpfs: tuple[str, ...]

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        type(self).tmpfs = ()
        type(self).args = args
        type(self).kwargs = kwargs

    def with_command(self, command: list[str]) -> _RecordingContainer:
        type(self).command = command
        return self

    def with_tmpfs_mount(self, path: str, *, size: str) -> _RecordingContainer:
        type(self).tmpfs = (path, size)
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
    assert _RecordingContainer.kwargs['docker_client_kw'] == DOCKER_CLIENT
    assert 'shared_preload_libraries=vchord,pg_stat_statements' in ' '.join(SERVER_COMMAND)


@pytest.mark.parametrize(('given', 'tmpfs'), [('', (PG_VOLUME, DATA_SIZE)), ('1', ())])
def test_the_data_directory_is_in_memory_unless_the_host_is_too_small_for_it(
    monkeypatch: pytest.MonkeyPatch, given: str, tmpfs: tuple[str, ...]
) -> None:
    """On disk it is the image's own anonymous volume, which testcontainers removes with the container."""
    monkeypatch.setenv(DATA_ON_DISK_ENV, given)
    _stand_in_postgres(monkeypatch, _RecordingContainer)
    _ContainerHolder().start()
    assert _RecordingContainer.tmpfs == tmpfs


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


class _RecordingImage:
    built: ClassVar[list[str]] = []

    def __init__(self, *_args: Any, tag: str, **_kwargs: Any) -> None:
        self.tag = tag

    def build(self) -> None:
        type(self).built.append(self.tag)


@pytest.mark.parametrize(('given', 'builds'), [(None, [POSTGRES_IMAGE]), ('1', [])])
def test_an_image_the_runner_has_built_is_not_built_again(
    monkeypatch: pytest.MonkeyPatch, given: str | None, builds: list[str]
) -> None:
    """A second build moves the tag to another image id, and the seed server, on the first one, is refused."""
    monkeypatch.delenv(IMAGE_BUILT_ENV, raising=False)
    if given:
        monkeypatch.setenv(IMAGE_BUILT_ENV, given)
    monkeypatch.setattr(_RecordingImage, 'built', [])
    monkeypatch.setattr('testcontainers.core.image.DockerImage', _RecordingImage)

    assert ensure_postgres_image() == POSTGRES_IMAGE
    assert _RecordingImage.built == builds


class _SlowDaemonContainer:
    """Its ``stop`` raises the given errors in turn, then succeeds."""

    def __init__(self, *errors: Exception) -> None:
        self.errors = list(errors)
        self.calls = 0

    def stop(self) -> None:
        self.calls += 1
        if self.errors:
            raise self.errors.pop(0)


@pytest.mark.filterwarnings('error')
@pytest.mark.parametrize(
    ('errors', 'calls'),
    [
        ((), 1),
        ((ReadTimeout('60 s'),), 2),
        ((APIError('did not receive an exit event'), NotFound('gone')), 2),
    ],
)
def test_a_removal_the_daemon_did_not_finish_is_asked_again(
    errors: tuple[Exception, ...], calls: int
) -> None:
    container = _SlowDaemonContainer(*errors)
    remove_container(container)
    assert container.calls == calls


def test_a_container_that_cannot_be_removed_is_a_warning_and_no_failed_test() -> None:
    container = _SlowDaemonContainer(*(ReadTimeout('60 s') for _ in range(9)))
    with pytest.warns(ContainerNotRemovedWarning, match='60 s'):
        remove_container(container)
    assert container.calls == 3


def test_an_error_that_is_not_the_daemons_is_raised() -> None:
    with pytest.raises(TypeError):
        remove_container(_SlowDaemonContainer(TypeError('a defect of the harness')))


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
    vars(module)['PostgresContainer'] = container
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
    assert [c.ports for c in _StartedContainer.instances] == [{'5432': ('127.0.0.1', None)}]
    fixture.close()
    assert [c.stopped for c in _StartedContainer.instances] == [1]


def test_every_container_a_test_starts_is_published_on_loopback_only() -> None:
    """The passwords of the test servers are in this repository: no other machine may reach one."""
    here = Path(__file__).resolve().parent
    starts = re.compile(r'\b(?:Postgres|Redis|Docker)Container\(')
    found = {
        str(path.relative_to(here)): (len(starts.findall(text)), text.count('on_loopback('))
        for path in here.rglob('*.py')
        if path != Path(__file__).resolve() and starts.search(text := path.read_text())
    }
    assert set(found) >= {'fixtures/postgres.py', 'auth/test_rate_limits_valkey.py'}
    assert {name for name, (made, bound) in found.items() if made != bound} == set()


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
