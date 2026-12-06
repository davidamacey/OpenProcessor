"""Every foreign key of the migrated database is led by an index (pending the wave run: needs PostgreSQL 18).

Deleting a row looks up the rows that reference it through the referencing column; with no index that is a
scan of the referencing table for each deleted row. The audit of 2026-12-05 counted 3,626 deleted jobs and
about 3,700 scans of each of ``events``, ``near_dup_pending``, ``ingest_source_files`` and ``label_operations``
(2.4 billion tuples), and the hand-kept list of ``_storage_plan.FOREIGN_KEY_INDEXES`` had never named them.
This test reads ``pg_constraint`` and ``pg_index``, so a foreign key a later revision adds is held to the rule
without anyone adding it to a list.

A key is covered by an index (or a primary key, or a unique constraint) whose first column is the key's first
column and that holds every row with the column set: a plain index, or a partial one whose predicate is
``<column> IS NOT NULL``. The foreign keys that point at a table no row of which is ever deleted are the one
exception (``_db_audit_plan.NEVER_DELETED``): ``users`` (the trigger ``users_never_deleted`` refuses the
delete), ``analysers``, ``claim_kinds`` and ``embedding_model_versions`` (shipped catalogues).
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import _db_audit_plan as plan
import psycopg
import pytest


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

_UNINDEXED = """
SELECT c.conrelid::regclass::text, c.conname, a.attname, c.confrelid::regclass::text
FROM pg_constraint c
JOIN pg_attribute a ON a.attrelid = c.conrelid AND a.attnum = c.conkey[1]
WHERE c.contype = 'f' AND c.connamespace = 'public'::regnamespace
AND NOT EXISTS (
  SELECT 1 FROM pg_index x
  WHERE x.indrelid = c.conrelid AND x.indisvalid AND x.indkey[0] = c.conkey[1]
  AND (x.indpred IS NULL
       OR pg_get_expr(x.indpred, x.indrelid) = '(' || a.attname || ' IS NOT NULL)')
)
ORDER BY 1, 2
"""


def test_every_foreign_key_that_a_delete_looks_up_is_led_by_an_index(pg: PgDatabase) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        found = conn.execute(_UNINDEXED).fetchall()
    unindexed = [
        (table, column, referenced)
        for table, _name, column, referenced in found
        if referenced.rsplit('.', maxsplit=1)[-1] not in plan.NEVER_DELETED
    ]
    assert unindexed == [], (
        'a foreign key with no index led by its column: a delete scans the table'
    )


def test_the_guard_sees_a_key_with_no_index(pg: PgDatabase) -> None:
    """The query finds a missing index: on a scratch pair of tables it names the unindexed key and stops naming
    it once the index exists."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('CREATE TABLE guard_parent (id int PRIMARY KEY)')
        conn.execute(
            'CREATE TABLE guard_child (id int PRIMARY KEY, parent int REFERENCES guard_parent)'
        )
        try:
            names = {row[0] for row in conn.execute(_UNINDEXED).fetchall()}
            assert 'guard_child' in names
            conn.execute('CREATE INDEX ix_guard_child_parent ON guard_child (parent)')
            names = {row[0] for row in conn.execute(_UNINDEXED).fetchall()}
            assert 'guard_child' not in names
        finally:
            conn.execute('DROP TABLE guard_child')
            conn.execute('DROP TABLE guard_parent')
