"""The statements of the one-beat session lock (``src/tasks/beat_lock.py``): take it and probe the connection.

Both run on the direct, autocommit connection that beat keeps open for its life.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any


if TYPE_CHECKING:
    import psycopg


def try_lock(conn: psycopg.Connection[Any], key: int, name: str) -> bool:
    """``pg_try_advisory_lock(key, hashtext(name))``: whether this session now holds the lock."""
    row = conn.execute('SELECT pg_try_advisory_lock(%s, hashtext(%s))', (key, name)).fetchone()
    return row is not None and bool(row[0])


def probe(conn: psycopg.Connection[Any]) -> None:
    """One round trip; raises ``psycopg.Error`` when the connection is gone."""
    conn.execute('SELECT 1').fetchone()
