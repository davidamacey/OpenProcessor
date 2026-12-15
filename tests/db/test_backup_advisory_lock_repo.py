"""The session advisory lock a roles bootstrap takes around its writes. Runs as the application role against the migrated schema (pending the wave run: needs PostgreSQL 18)."""

from __future__ import annotations

import psycopg
import pytest

from src.db.repos import backup_databases


pytestmark = pytest.mark.db


_HELD = (
    "SELECT count(*) FROM pg_locks WHERE locktype = 'advisory' AND pid = pg_backend_pid() "
    'AND classid = %s AND objid = %s'
)


def test_the_lock_is_taken_and_released(pg) -> None:
    key = (987_655, 1)
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        assert conn.execute(_HELD, key).fetchone() == (0,)
        backup_databases.advisory_lock(conn, key)
        assert conn.execute(_HELD, key).fetchone() == (1,)
        backup_databases.advisory_unlock(conn, key)
        assert conn.execute(_HELD, key).fetchone() == (0,)
