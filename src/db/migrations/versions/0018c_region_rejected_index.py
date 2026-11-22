"""The index of the regions queue's rejected statuses: items with a rejected box still open to review.

Revision ID: 0018c_region_rejected_index
Revises: 0018b_adoptable_index

Chapter 2 gate follow-up to the region-status total fix (``review_listing``). Under a ``region_status``
the regions queue counts its own predicate (``region_status_sql`` in
``src/db/queries/item_filter/review.py``) instead of reading the summary. ``verify_rejected`` and
``has_rejected_box`` are rare, so the capped count had no index to stop at: it read the whole of
``item_state`` before it ran out of matches (a parallel sequential scan).

``ix_item_state_region_rejected`` holds exactly the rows both statuses can match (its own ``WHERE`` is
their shared conjuncts, so the planner can prove the statement implies the index's), keyed
``(project_id, item_key)``: the count is one range read of the project's few rejected items. A row enters it
only while a box is rejected and the item is open, so it is small and changes only with a verifier verdict, an
exclusion or a region validation, writes the other indexes on those columns already pay for. It is a tenth
B-tree on ``item_state``; the coordinator authorised it for this lane. The dense status (``detected``) needs
none: its capped count stops after ``TOTAL_CAP + 1`` matches.

``item_state`` is filled and ``db-migrate`` runs while the previous ``api`` and workers still serve, so the
index is built without blocking writes (``src/db/migrations/concurrent.py``).

Official documentation read: PostgreSQL 18 CREATE INDEX, "Building Indexes Concurrently"
(https://www.postgresql.org/docs/18/sql-createindex.html) and Partial Indexes
(https://www.postgresql.org/docs/18/indexes-partial.html: the planner uses a partial index only when it can
prove the query's WHERE implies the predicate); Alembic ``MigrationContext.autocommit_block``
(https://alembic.sqlalchemy.org/en/latest/api/runtime.html).
"""

from __future__ import annotations

from src.db.migrations.concurrent import build_index, drop_index


revision = '0018c_region_rejected_index'
down_revision = '0018b_adoptable_index'
branch_labels = None
depends_on = None

_INDEX = 'ix_item_state_region_rejected'


def upgrade() -> None:
    build_index(
        _INDEX,
        f'CREATE INDEX CONCURRENTLY {_INDEX} ON item_state (project_id, item_key) '
        'WHERE region_rejected_count >= 1 AND NOT excluded AND NOT region_validated',
    )


def downgrade() -> None:
    drop_index(_INDEX)
