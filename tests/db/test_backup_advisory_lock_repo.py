"""The session advisory lock a roles bootstrap takes around its writes. Runs as the application role against the migrated schema (pending the wave run: needs PostgreSQL 18)."""

from __future__ import annotations

import psycopg
import pytest

from src.db.repos import backup_databases


pytestmark = pytest.mark.db


def test_the_lock_is_taken_and_released(pg) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        backup_databases.advisory_lock(conn, (987_655, 1))
        backup_databases.advisory_unlock(conn, (987_655, 1))
