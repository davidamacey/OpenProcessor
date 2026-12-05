"""The server holds the autovacuum parameters of revision 0053 (pending the wave run: needs PostgreSQL 18)."""

from __future__ import annotations

from typing import TYPE_CHECKING

import psycopg
import pytest

from src.db.migrations.schema_0053 import changes


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase


pytestmark = pytest.mark.db


def test_reloptions_hold_the_tuned_values(pg: PgDatabase) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        rows: dict[str, list[str]] = dict(
            conn.execute(
                'SELECT relname, reloptions FROM pg_class WHERE relname = ANY(%s) AND relkind = %s',
                (list(changes.TUNING), 'r'),
            ).fetchall()
        )
    assert set(rows) == set(changes.TUNING)
    for table, params in changes.TUNING.items():
        held = dict(option.split('=') for option in rows[table])
        for name, value in params.items():
            assert float(held[name]) == value, (table, name)
