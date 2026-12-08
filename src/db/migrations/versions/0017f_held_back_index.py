"""The index of the accept's held-back counts.

Revision ID: 0017f_held_back_index
Revises: 0017e_training_detectors

Lane FX-HB (chapter 2). The accept counts, per reason, the items its bar matches that a protection holds
back (``accept_held_back`` in ``src/db/repos/label_op_reads.py``: excluded or dismissed, then the holdout, the
audit sample, then a validated class). Those items are outside every partial index of ``item_state``
(``ix_item_state_review_confidence`` holds exactly the unprotected ones), so the statement was a parallel
sequential scan of the project.

``ix_item_state_held_back`` is the complement: a partial index whose predicate is the disjunction of the four
protections, keyed ``(project_id, class_source, class_confidence)`` (the bar's source list and score floor)
and carrying every other column the statement reads (``INCLUDE``), so the counts are one index-only range
read of the protected rows. The statement's own ``(protection OR protection ...)`` clause is the predicate, so
the planner can prove it implies the index's.

``item_state`` is filled and ``db-migrate`` runs while the previous ``api`` and workers still serve, so the
index is built with ``CREATE INDEX CONCURRENTLY`` (no lock that blocks writes) in an Alembic autocommit
block; ``env.py`` sets ``transaction_per_migration`` so only this revision is committed by the block. A
failed build leaves an INVALID index behind; the ``DROP INDEX IF EXISTS`` first removes it.
``lock_timeout`` bounds the wait for older transactions, so the upgrade fails (and can be re-run) instead of
stalling the deployment. It is an eighth B-tree on ``item_state``; the coordinator assigned it for this
lane.

Official documentation read: PostgreSQL 18 CREATE INDEX, "Building Indexes Concurrently" and ``INCLUDE``
(https://www.postgresql.org/docs/18/sql-createindex.html), Partial Indexes
(https://www.postgresql.org/docs/18/indexes-partial.html: the planner uses a partial index only when it can
prove the query's WHERE implies the predicate) and Index-Only Scans and Covering Indexes
(https://www.postgresql.org/docs/18/indexes-index-only-scans.html); Alembic
``MigrationContext.autocommit_block`` (https://alembic.sqlalchemy.org/en/latest/api/runtime.html).
"""

from __future__ import annotations

from alembic import op


revision = '0017f_held_back_index'
down_revision = '0017e_training_detectors'
branch_labels = None
depends_on = None

_LOCK_TIMEOUT = '60s'
_INDEX = 'ix_item_state_held_back'


def _drop_index() -> None:
    with op.get_context().autocommit_block():
        op.execute(f"SET lock_timeout = '{_LOCK_TIMEOUT}'")
        try:
            op.execute(f'DROP INDEX CONCURRENTLY IF EXISTS {_INDEX}')
        finally:
            op.execute('RESET lock_timeout')


def upgrade() -> None:
    with op.get_context().autocommit_block():
        op.execute(f"SET lock_timeout = '{_LOCK_TIMEOUT}'")
        try:
            op.execute(f'DROP INDEX CONCURRENTLY IF EXISTS {_INDEX}')
            op.execute(
                f'CREATE INDEX CONCURRENTLY {_INDEX} ON item_state '
                '(project_id, class_source, class_confidence) '
                'INCLUDE (class_id, excluded, review_dismissed_at, holdout, audit_sample, class_validated) '
                'WHERE excluded OR review_dismissed_at IS NOT NULL OR holdout OR audit_sample '
                'OR class_validated'
            )
        finally:
            op.execute('RESET lock_timeout')


def downgrade() -> None:
    _drop_index()
