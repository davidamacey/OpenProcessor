"""The statements of the one-beat session lock. Runs as the application role against the migrated schema (pending the wave run: needs PostgreSQL 18)."""

from __future__ import annotations

import psycopg
import pytest

from src.db.repos import beat_lock


pytestmark = pytest.mark.db


def test_the_lock_is_held_once_per_name_and_the_probe_answers(pg) -> None:
    with (
        psycopg.connect(pg.conninfo('super'), autocommit=True) as first,
        psycopg.connect(pg.conninfo('super'), autocommit=True) as second,
    ):
        assert beat_lock.try_lock(first, 987_656, 'sqc2c') is True
        assert beat_lock.try_lock(second, 987_656, 'sqc2c') is False
        beat_lock.probe(first)
