"""/ready probes the database and the queue and names every dependency that is down;
/live probes nothing (FastAPI testing: https://fastapi.tiangolo.com/tutorial/testing/)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

from src.config.database import DatabaseConfigError
from src.db.schema_check import ProbeFailedError


if TYPE_CHECKING:
    from collections.abc import Callable


def _ok() -> None:
    return None


def _down(reason: str) -> Callable[[], None]:
    def probe() -> None:
        raise ProbeFailedError(reason)

    return probe


@pytest.fixture
def client(monkeypatch: pytest.MonkeyPatch) -> TestClient:
    from src.routers import health

    async def up_frame_engine() -> tuple[bool, str]:
        return True, 'is_server_live OK'

    async def up_models() -> tuple[bool, str, list[dict[str, str]]]:
        return True, 'models READY', []

    monkeypatch.setattr(health, '_probe_frame_engine', up_frame_engine)
    monkeypatch.setattr(health, '_probe_required_models', up_models)
    app = FastAPI()
    app.include_router(health.router)
    return TestClient(app)


def _probes(monkeypatch: pytest.MonkeyPatch, **probes: Callable[[], None]) -> None:
    from src.routers import health

    table = {'database': _ok, 'queue': _ok, **probes}
    monkeypatch.setattr(health, 'startup_probes', lambda: table)


def test_both_up_is_ready(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> None:
    _probes(monkeypatch)
    response = client.get('/ready')
    assert response.status_code == 200
    body = response.json()
    assert body['status'] == 'ready'
    assert body['services']['database']['ok'] is True
    assert body['services']['queue']['ok'] is True


def test_database_down_is_503_naming_database_while_live_answers(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _probes(monkeypatch, database=_down('OperationalError'))
    response = client.get('/ready')
    assert response.status_code == 503
    assert response.json()['services']['database'] == {
        'ok': False,
        'detail': 'OperationalError',
    }
    assert client.get('/live').status_code == 200
    assert client.get('/ready').status_code == 503


def test_every_down_dependency_is_named(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _probes(monkeypatch, database=_down('db'), queue=_down('broker did not answer'))
    body = client.get('/ready').json()
    assert body['services']['database']['ok'] is False
    assert body['services']['queue']['ok'] is False
    assert body['services']['queue']['detail'] == 'broker did not answer'


def _raises(exc: Exception) -> Callable[[], None]:
    def probe() -> None:
        raise exc

    return probe


@pytest.mark.parametrize(
    'error',
    [
        DatabaseConfigError('OP_DB_APP_PASSWORD_FILE', 'the password file /secret/x is unreadable'),
        RuntimeError('boom /secret/path'),
    ],
)
@pytest.mark.parametrize('name', ['database', 'queue'])
def test_a_probe_that_cannot_run_is_503_naming_the_dependency(
    client: TestClient, monkeypatch: pytest.MonkeyPatch, name: str, error: Exception
) -> None:
    _probes(monkeypatch, **{name: _raises(error)})
    response = client.get('/ready')
    assert response.status_code == 503
    entry = response.json()['services'][name]
    assert entry['ok'] is False
    assert entry['detail'] == type(error).__name__
    assert '/secret' not in response.text


def test_an_incomplete_core_library_is_503_with_the_reason_while_live_answers(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services import core_library

    reason = "the library 'core' does not exist yet: the db-migrate step creates it"

    async def missing() -> str:
        return reason

    _probes(monkeypatch)
    monkeypatch.setattr(core_library, 'core_library_problem', missing)
    response = client.get('/ready')
    assert response.status_code == 503
    assert response.json()['services']['core_library'] == {'ok': False, 'detail': reason}
    assert client.get('/live').status_code == 200


def test_a_core_check_that_cannot_run_is_503_without_the_message(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services import core_library

    async def broken() -> str:
        msg = 'boom /secret/path'
        raise RuntimeError(msg)

    _probes(monkeypatch)
    monkeypatch.setattr(core_library, 'core_library_problem', broken)
    response = client.get('/ready')
    assert response.status_code == 503
    assert response.json()['services']['core_library'] == {'ok': False, 'detail': 'RuntimeError'}
    assert '/secret' not in response.text


def test_the_core_library_is_not_probed_while_the_database_is_down(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    _probes(monkeypatch, database=_down('db'))
    assert 'core_library' not in client.get('/ready').json()['services']
