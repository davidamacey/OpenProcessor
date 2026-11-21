"""Read indexes the plan tests found missing.

Revision ID: 0017d_read_indexes
Revises: 0017c_combine_carried

``ix_near_dup_groups_run`` (``run_id, purpose, member_count DESC``) ends one column short
of the group page's order (``member_count DESC, lineage_id``, ``page_groups`` in
``src/db/repos/near_dup.py``), so a run whose groups share a size was read whole and sorted for every
page. The index gains ``lineage_id`` as its last column.

``near_dup_groups`` is filled and ``db-migrate`` runs while the previous ``api`` and workers still
serve, so the new index is built with ``CREATE INDEX CONCURRENTLY``, which takes no lock that blocks
writes, and the old one is dropped with ``DROP INDEX CONCURRENTLY``. Both cannot run in a transaction:
each statement runs in an Alembic autocommit block, and ``env.py`` sets ``transaction_per_migration``
so the block commits only this revision. A build that failed earlier leaves an INVALID index behind
(CREATE INDEX, "Building Indexes Concurrently"); the ``DROP INDEX IF EXISTS`` first removes it. The
build waits for every older transaction that could use the table, so ``lock_timeout`` bounds that wait
and the upgrade fails (and can be re-run) instead of stalling the deployment.

Official documentation read: PostgreSQL 18 CREATE INDEX, "Building Indexes Concurrently"
(https://www.postgresql.org/docs/18/sql-createindex.html), DROP INDEX (CONCURRENTLY), ALTER INDEX
(RENAME) and ``lock_timeout``
(https://www.postgresql.org/docs/18/runtime-config-client.html#GUC-LOCK-TIMEOUT); Alembic
``MigrationContext.autocommit_block`` (https://alembic.sqlalchemy.org/en/latest/api/runtime.html).
"""

from __future__ import annotations

from alembic import op


revision = '0017d_read_indexes'
down_revision = '0017c_combine_carried'
branch_labels = None
depends_on = None

_LOCK_TIMEOUT = '60s'
_GROUPS_RUN = 'ix_near_dup_groups_run'
_GROUPS_RUN_NEW = 'ix_near_dup_groups_run_next'


def _replace_groups_run(columns: str) -> None:
    """Build the index with ``columns`` beside the old one, drop the old one, take its name."""
    with op.get_context().autocommit_block():
        op.execute(f"SET lock_timeout = '{_LOCK_TIMEOUT}'")
        try:
            op.execute(f'DROP INDEX CONCURRENTLY IF EXISTS {_GROUPS_RUN_NEW}')
            op.execute(
                f'CREATE INDEX CONCURRENTLY {_GROUPS_RUN_NEW} ON near_dup_groups ({columns})'
            )
            op.execute(f'DROP INDEX CONCURRENTLY IF EXISTS {_GROUPS_RUN}')
            op.execute(f'ALTER INDEX {_GROUPS_RUN_NEW} RENAME TO {_GROUPS_RUN}')
        finally:
            op.execute('RESET lock_timeout')


def upgrade() -> None:
    _replace_groups_run('run_id, purpose, member_count DESC, lineage_id')


def downgrade() -> None:
    _replace_groups_run('run_id, purpose, member_count DESC')
