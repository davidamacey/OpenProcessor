"""A statement that waits past the role's ``lock_timeout`` is transient overload: 503 ``database_busy``.

The application role cancels a lock wait after 5 s with SQLSTATE 55P03 ``lock_not_available``
(PostgreSQL errcodes appendix, class 55; psycopg raises ``psycopg.errors.LockNotAvailable``, a
subclass of ``OperationalError``). Like a pool timeout it is retryable, so it answers 503 with
``Retry-After``; any other server error stays a 500.
"""

from __future__ import annotations

import psycopg
import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient
from sqlalchemy.exc import OperationalError

from src.core.db_session import install_database_error_handlers


def _client(orig: Exception) -> TestClient:
    app = FastAPI()
    install_database_error_handlers(app)

    @app.get('/work')
    def work() -> None:
        raise OperationalError('UPDATE photo_state SET favourite = true', {}, orig)

    return TestClient(app, raise_server_exceptions=False)


def test_a_lock_timeout_answers_503_database_busy_with_retry_after() -> None:
    orig = psycopg.errors.LockNotAvailable('canceling statement due to lock timeout')
    assert orig.sqlstate == '55P03'

    response = _client(orig).get('/work')

    assert response.status_code == 503
    body = response.json()
    assert body['code'] == 'database_busy'
    assert body['detail']
    assert body['request_id']
    assert response.headers['Retry-After'] == '2'


@pytest.mark.parametrize(
    'orig',
    [
        psycopg.errors.QueryCanceled('canceling statement due to statement timeout'),
        psycopg.errors.UndefinedTable('relation "nope" does not exist'),
    ],
)
def test_other_server_errors_stay_500(orig: Exception) -> None:
    response = _client(orig).get('/work')

    assert response.status_code == 500
