"""Kept data sizes: the counter table, its triggers, and the first count.

Revision ID: 0019g_project_data_sizes
Revises: 0019f_media_trash

Chapter 4 stage 3, fix lane FX-K1A (ruling M16). ``GET /query/stats`` reported sizes by apportioning
``pg_total_relation_size`` of shared tables. This revision adds ``project_data_sizes(project_id, kind,
slot, bytes, rows)`` and, on the shared tables ``items`` and ``text_lines``, statement-level triggers
with transition tables that add the summed logical row size (``ROW_SIZES``) and the row count of every
changed row to one of 16 slot rows (``schema_0019g/size_counters.py``). The triggers are made first and the first count
runs in the same transaction: ``CREATE TRIGGER`` holds a lock that blocks writers until the commit, so
no row is missed or counted twice. The vector tables are made by ``op_vector`` and get the same
triggers when a space is made (``src/db/vector_ddl.py``) or, for a table that already exists, the next
time ``create_space_tables`` runs; the reconcile job counts their rows.

Official documentation read: PostgreSQL 18 CREATE TRIGGER (transition relations: AFTER triggers,
``REFERENCING`` once per kind, one event per trigger, none for TRUNCATE;
https://www.postgresql.org/docs/18/sql-createtrigger.html), ``pg_column_size`` and ``octet_length``
(https://www.postgresql.org/docs/18/functions-admin.html, functions-string.html), CREATE FUNCTION (``SET`` clauses,
``SECURITY DEFINER``; https://www.postgresql.org/docs/18/sql-createfunction.html), INSERT ... ON CONFLICT
(https://www.postgresql.org/docs/18/sql-insert.html).
"""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0010 import ddl, security
from src.db.migrations.schema_0011.summaries import BASE_STORAGE
from src.db.migrations.schema_0019g.size_counters import (
    DROP_FUNCTIONS,
    FUNCTIONS,
    ROW_SIZES,
    trigger_statements,
)


revision = '0019g_project_data_sizes'
down_revision = '0019f_media_trash'
branch_labels = None
depends_on = None

_TABLE = ddl.Table(
    'project_data_sizes',
    (
        ddl.PROJECT,
        'kind text NOT NULL',
        'slot smallint NOT NULL',
        'bytes bigint NOT NULL DEFAULT 0',
        'rows bigint NOT NULL DEFAULT 0',
    ),
    (ddl.pk('project_id', 'kind', 'slot'),),
)


def upgrade() -> None:
    op.execute(f'{_TABLE.create_sql()} {BASE_STORAGE}')
    security.create_policies((_TABLE,))
    for function in FUNCTIONS:
        op.execute(function)
    for table, row_size in ROW_SIZES.items():
        for statement in trigger_statements(table, table):
            op.execute(statement)
        op.execute(
            'INSERT INTO project_data_sizes (project_id, kind, slot, bytes, rows) '  # nosec B608  constants
            f"SELECT r.project_id, '{table}', 0, sum({row_size}), count(*) FROM {table} r "
            'GROUP BY r.project_id'
        )


def downgrade() -> None:
    for table in ROW_SIZES:
        for name in ('insert', 'update', 'delete', 'truncate'):
            op.execute(f'DROP TRIGGER size_counter_{name} ON {table}')
    op.execute('DROP TABLE project_data_sizes')
    for statement in DROP_FUNCTIONS:
        op.execute(statement)
