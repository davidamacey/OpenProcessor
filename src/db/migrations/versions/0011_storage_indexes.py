"""Indexes, summary tables and the state columns of the storage record.

Revision ID: 0011_storage_indexes
Revises: 0010b_ingest_profile_detectors

Implements 15a section 2.6 and 15b section 6.1: the list and sort indexes (X1 to X6, X8 to X21, X24,
X26 to X33), the columns ``items.sort_area``, ``items.sort_rank`` and the fold outputs of
``item_state`` (with ``detector_analyser_id`` and its partial index), the summary tables
``sum_items``, ``sum_review``, ``sum_region``, ``sum_box``, ``sum_photos``, ``photo_counts`` and the
insert-only ``sum_deltas`` with their ``_now`` views, the statistics object and the fillfactors. The
foreign-key index ``ix_item_state_project_id`` of ``0010`` goes: X1 and X2 lead with ``project_id``.

``item_state`` gets a sixth B-tree here (``ix_item_state_detector``): the owner asked for it on 17
November, beside the five of 15a section 2.6, so "objects of detector X" and the training-set choice
read one index.

Also here: the strict scope functions (``op_bound_project_strict``, and ``op_scope_project`` raising on
an empty project id) and the text-search copies of schema ``txt`` with X7 and X25 and their seven definer
functions, from the one file ``schema_0011/txt_search_v070.sql`` (``schema_0011/txt_search.py``); the role
``op_text_owner``, the schema and ``btree_gin`` are the bootstrap's (``src/db/roles.py``). Not here: the
cluster summaries (``0016``). The tables are empty when this runs, so the indexes are built inside the
migration's transaction.

Official documentation read: PostgreSQL 18 CREATE INDEX (partial, BRIN, GiST, NULLS LAST),
CREATE VIEW (``security_invoker``), CREATE STATISTICS, ALTER TABLE (ADD COLUMN, SET STATISTICS, SET
storage parameters), storage parameters of CREATE TABLE (fillfactor, autovacuum), the HOT page
(https://www.postgresql.org/docs/18/storage-hot.html), CREATE FUNCTION ("Writing SECURITY DEFINER
Functions Safely", https://www.postgresql.org/docs/18/sql-createfunction.html); Alembic ``op.execute``.
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

from src.db.migrations.schema_0010 import ddl, security
from src.db.migrations.schema_0011 import indexes, summaries, txt_search


revision = '0011_storage_indexes'
down_revision = '0010b_ingest_profile_detectors'
branch_labels = None
depends_on = None

_TABLES = tuple(table for table, _ in summaries.TABLES)


def _run(statement: str) -> None:
    # sa.text: a ``%`` in a pattern is escaped for the driver, and a statement with no ``:name`` binds nothing
    op.execute(sa.text(statement))


def upgrade() -> None:
    security.require_bootstrap()
    _run(txt_search.BOOTSTRAP_SQL)
    for statement in indexes.COLUMN_STATEMENTS:
        op.execute(statement)
    for created, storage in summaries.TABLES:
        op.execute(f'{created.create_sql()} {storage}')
    security.create_policies(_TABLES)
    for statement in summaries.view_statements():
        op.execute(statement)
    for statement in indexes.INDEXES:
        op.execute(statement)
    for name in indexes.DROPPED_INDEXES:
        op.execute(f'DROP INDEX {name}')
    for statement in indexes.STATISTICS_STATEMENTS:
        op.execute(statement)
    for table in indexes.FILLFACTOR_TABLES:
        op.execute(f'ALTER TABLE {table} SET (fillfactor = {indexes.FILLFACTOR})')
    _run(txt_search.STRICT_SCOPE_PROJECT_SQL)
    _run(txt_search.BOUND_PROJECT_STRICT_SQL)
    for statement in txt_search.GRANT_STATEMENTS:
        op.execute(statement)
    for part in txt_search.PARTS:
        for statement in txt_search.statements(part):
            _run(statement)


def downgrade() -> None:
    for statement in txt_search.DOWNGRADE_STATEMENTS:
        _run(statement)
    for table in indexes.FILLFACTOR_TABLES:
        op.execute(f'ALTER TABLE {table} RESET (fillfactor)')
    op.execute('DROP STATISTICS st_item_state_class')
    op.execute('ALTER TABLE item_state ALTER COLUMN class_id SET STATISTICS -1')
    op.execute(ddl.foreign_key_index_sql('item_state', 'project_id', partial=False))
    for statement in reversed(indexes.INDEXES):
        op.execute(f'DROP INDEX {indexes.index_name(statement)}')
    for view in reversed(summaries.VIEW_NAMES):
        op.execute(f'DROP VIEW {view}')
    for dropped in reversed(_TABLES):
        op.execute(f'DROP TABLE {dropped.name}')
    op.execute(
        'ALTER TABLE item_state DROP COLUMN detector_analyser_id, DROP COLUMN vlm_class_empty, '
        'DROP COLUMN vlm_confidence, DROP COLUMN detector_confidence, '
        'DROP COLUMN detector_class_name'
    )
    op.execute('ALTER TABLE items DROP COLUMN sort_rank, DROP COLUMN sort_area')
