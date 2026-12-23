"""Which project-scoped tables a statement wrote to, recorded by the database itself.

The isolation sweep proves that a write route changed no row of another project. Digesting every
scoped table of every project after every route costs routes x tables x projects reads (over 200
tables, a snapshot is 0.2 s and a sweep took the better part of an hour under load). A statement-level
trigger on each table records the table's name in an unlogged table when any statement inserts,
updates, deletes or truncates in it; the sweep then digests only the tables a route touched. A table
no trigger fired for cannot have changed, so nothing a route writes escapes the comparison.

PostgreSQL's trigger documentation: https://www.postgresql.org/docs/18/sql-createtrigger.html
(a ``FOR EACH STATEMENT`` trigger fires once per statement, ``TRUNCATE`` included).
The function is ``SECURITY DEFINER`` (the application role cannot write to the audit schema) and the
log is append-only: a unique key would make two transactions that touch two tables in opposite
order wait on each other.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import psycopg
from psycopg import sql


if TYPE_CHECKING:
    from collections.abc import Sequence

    from curation.cross_project_leak._row_witness import ScopedTable

SCHEMA = 'sweep_audit'
_TRIGGER = 'sweep_touch'

_SETUP = f"""
CREATE SCHEMA IF NOT EXISTS {SCHEMA};
CREATE UNLOGGED TABLE IF NOT EXISTS {SCHEMA}.touched (tbl text NOT NULL);
CREATE OR REPLACE FUNCTION {SCHEMA}.touch() RETURNS trigger
    LANGUAGE plpgsql SECURITY DEFINER SET search_path = pg_catalog AS $fn$
BEGIN
    INSERT INTO {SCHEMA}.touched (tbl) VALUES (TG_TABLE_SCHEMA || '.' || TG_TABLE_NAME);
    RETURN NULL;
END
$fn$;
"""

_DRAIN = sql.SQL(
    'WITH d AS (DELETE FROM {}.touched RETURNING tbl) SELECT DISTINCT tbl FROM d ORDER BY tbl'
).format(sql.Identifier(SCHEMA))
_COUNT_TRIGGERS = 'SELECT count(*) FROM pg_trigger WHERE tgname = %s AND NOT tgisinternal'


def install(super_conninfo: str, tables: Sequence[ScopedTable]) -> None:
    """The audit table, its function and one trigger per scoped table (idempotent)."""
    with psycopg.connect(super_conninfo, autocommit=True) as conn:
        conn.execute(_SETUP)
        for table in tables:
            conn.execute(
                sql.SQL('DROP TRIGGER IF EXISTS {} ON {}').format(
                    sql.Identifier(_TRIGGER), table.ident
                )
            )
            conn.execute(
                sql.SQL(
                    'CREATE TRIGGER {} AFTER INSERT OR UPDATE OR DELETE OR TRUNCATE ON {} '
                    'FOR EACH STATEMENT EXECUTE FUNCTION {}.touch()'
                ).format(sql.Identifier(_TRIGGER), table.ident, sql.Identifier(SCHEMA))
            )
        armed = conn.execute(_COUNT_TRIGGERS, (_TRIGGER,)).fetchone()
        conn.execute(sql.SQL('DELETE FROM {}.touched').format(sql.Identifier(SCHEMA)))
    assert armed is not None
    assert armed[0] == len(tables), (
        f'{armed[0]} audit triggers for {len(tables)} scoped tables: a table would be unwatched'
    )


def drain(super_conn: psycopg.Connection) -> frozenset[str]:
    """The labels (``schema.table``) of the tables written to since the last drain; the log is emptied
    (``super_conn``: an autocommit connection of the superuser)."""
    return frozenset(row[0] for row in super_conn.execute(_DRAIN))
