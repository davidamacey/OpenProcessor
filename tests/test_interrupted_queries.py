"""A query stopped by pytest-timeout is cancelled, and its connection serves the next test."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import psycopg
import pytest
from psycopg import connection, pq


def test_a_wait_the_timeout_ends_cancels_the_query_and_reads_its_end(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    waits: list[Any] = []
    cancelled: list[float] = []

    def wait(gen: Any, *_a: Any, **_k: Any) -> None:
        waits.append(gen)
        if len(waits) == 1:
            pytest.fail('Timeout (>400.0s) from pytest-timeout.')
        raise psycopg.errors.QueryCanceled

    monkeypatch.setattr(connection.waiting, 'wait', wait)
    conn: Any = SimpleNamespace(
        pgconn=SimpleNamespace(socket=0, transaction_status=pq.TransactionStatus.ACTIVE),
        _try_cancel=lambda *, timeout: cancelled.append(timeout),
    )
    query: Any = object()
    with pytest.raises(pytest.fail.Exception, match='from pytest-timeout'):
        psycopg.Connection.wait(conn, query)
    assert cancelled, 'the server still runs the query'
    assert waits == [query, query], 'the end of the cancelled query was not read'
