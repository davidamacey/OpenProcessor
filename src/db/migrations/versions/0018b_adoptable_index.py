"""The index of the adopt census: unclassed items by the detector's label.

Revision ID: 0018b_adoptable_index
Revises: 0018a_embedding_space_columns

Lane FX-P1M2 (chapter 2 gate). *Adopt detector classes* counts the items the detector named and nobody
classed, per label (``adoptable_by_name`` in ``src/db/repos/label_op_reads.py``). At a million items half of
them match, so the planner reads the whole table (a parallel sequential scan): ``ix_item_state_class_updated``
finds the rows but not the label, and each hit costs a heap fetch.

``ix_item_state_adoptable`` holds exactly the rows of the statement (its own ``WHERE`` is the predicate, so the
planner can prove it implies the index's) keyed ``(project_id, detector_class_name)``: the census is one
index-only range read of the label column, grouped as it comes. The ids read of the same selection
(``selection_crop_ids`` with a name list) may take it too. It is a ninth B-tree on ``item_state``; the
coordinator assigned it for this lane. It changes only when an item gains or loses a class, a validation, an
exclusion or the holdout, the writes the other indexes on those columns already pay for.

``item_state`` is filled and ``db-migrate`` runs while the previous ``api`` and workers still serve, so the
index is built without blocking writes (``src/db/migrations/concurrent.py``).

Official documentation read: PostgreSQL 18 CREATE INDEX, "Building Indexes Concurrently"
(https://www.postgresql.org/docs/18/sql-createindex.html), Partial Indexes
(https://www.postgresql.org/docs/18/indexes-partial.html: the planner uses a partial index only when it can
prove the query's WHERE implies the predicate) and Index-Only Scans and Covering Indexes
(https://www.postgresql.org/docs/18/indexes-index-only-scans.html); Alembic
``MigrationContext.autocommit_block`` (https://alembic.sqlalchemy.org/en/latest/api/runtime.html).
"""

from __future__ import annotations

from src.db.migrations.concurrent import build_index, drop_index


revision = '0018b_adoptable_index'
down_revision = '0018a_embedding_space_columns'
branch_labels = None
depends_on = None

_INDEX = 'ix_item_state_adoptable'


def upgrade() -> None:
    build_index(
        _INDEX,
        f'CREATE INDEX CONCURRENTLY {_INDEX} ON item_state (project_id, detector_class_name) '
        'WHERE detector_class_name IS NOT NULL AND class_id IS NULL AND NOT class_validated '
        'AND NOT excluded AND NOT holdout',
    )


def downgrade() -> None:
    drop_index(_INDEX)
