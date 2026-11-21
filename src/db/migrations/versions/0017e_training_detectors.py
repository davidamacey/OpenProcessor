"""The training set's detector choice, and the index of the left-out list.

Revision ID: 0017e_training_detectors
Revises: 0017d_read_indexes

Lane S7c (chapter 2). ``project_settings.training_set`` holds which detectors' objects are kept
out of the training set (``{"excluded_detectors": [{"id", "name", "version"}, ...]}``); NULL is
"every detector in". A nullable column with no default is a catalog-only change: PostgreSQL does
not rewrite the table (https://www.postgresql.org/docs/18/sql-altertable.html, "Notes").

``ix_item_state_excluded_reason`` serves "Left out by you" (``excluded_reason =
'left_out_of_training'``), its list in ``updated_at DESC, crop_id DESC`` order and its capped
count: it holds only the excluded rows, one range per reason, so both read one short range. It is
a seventh B-tree on ``item_state`` (15a section 2.6 says five; the owner allowed a sixth,
``ix_item_state_detector``; the coordinator's ruling of 17 November allows this one and the owner
accepted it on 18 November).

``item_state`` is filled and ``db-migrate`` runs while the previous ``api`` and workers still
serve, so the index is built with ``CREATE INDEX CONCURRENTLY`` (no lock that blocks writes) in an
Alembic autocommit block; ``env.py`` sets ``transaction_per_migration`` so only this revision is
committed by the block. A failed build leaves an INVALID index behind; the ``DROP INDEX IF
EXISTS`` first removes it. ``lock_timeout`` bounds the wait for older transactions, so the upgrade
fails (and can be re-run) instead of stalling the deployment.

Official documentation read: PostgreSQL 18 ALTER TABLE and CREATE INDEX, "Building Indexes
Concurrently" (https://www.postgresql.org/docs/18/sql-createindex.html: not in a transaction; a
failed build leaves an INVALID index; partial indexes are supported); Alembic
``MigrationContext.autocommit_block`` (https://alembic.sqlalchemy.org/en/latest/api/runtime.html:
the transaction before the block is committed; use ``transaction_per_migration``).
"""

from __future__ import annotations

from alembic import op


revision = '0017e_training_detectors'
down_revision = '0017d_read_indexes'
branch_labels = None
depends_on = None

_LOCK_TIMEOUT = '60s'
_INDEX = 'ix_item_state_excluded_reason'


def _drop_index() -> None:
    with op.get_context().autocommit_block():
        op.execute(f"SET lock_timeout = '{_LOCK_TIMEOUT}'")
        try:
            op.execute(f'DROP INDEX CONCURRENTLY IF EXISTS {_INDEX}')
        finally:
            op.execute('RESET lock_timeout')


def upgrade() -> None:
    op.execute('ALTER TABLE project_settings ADD COLUMN training_set jsonb NULL')
    with op.get_context().autocommit_block():
        op.execute(f"SET lock_timeout = '{_LOCK_TIMEOUT}'")
        try:
            op.execute(f'DROP INDEX CONCURRENTLY IF EXISTS {_INDEX}')
            op.execute(
                f'CREATE INDEX CONCURRENTLY {_INDEX} ON item_state '
                '(project_id, excluded_reason, updated_at DESC, crop_id DESC) WHERE excluded'
            )
        finally:
            op.execute('RESET lock_timeout')


def downgrade() -> None:
    _drop_index()
    op.execute('ALTER TABLE project_settings DROP COLUMN training_set')
