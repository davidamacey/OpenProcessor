"""Build and drop an index on a filled table without blocking writes.

``db-migrate`` runs while the previous ``api`` and workers still serve, so a new index on a large live
table is built with ``CREATE INDEX CONCURRENTLY`` (PostgreSQL 18 CREATE INDEX, "Building Indexes
Concurrently": no lock that blocks writes, and not inside a transaction) in an Alembic autocommit block
(``MigrationContext.autocommit_block``); ``env.py`` sets ``transaction_per_migration`` so only the
revision that calls this is committed by the block. A failed build leaves an INVALID index behind, so the
build drops any index of that name first. ``lock_timeout`` bounds the wait for older transactions, so the
upgrade fails (and can be re-run) instead of stalling the deployment.
"""

from __future__ import annotations

from alembic import op


LOCK_TIMEOUT = '60s'


def drop_index(name: str) -> None:
    """``DROP INDEX CONCURRENTLY IF EXISTS`` in an autocommit block."""
    build_index(name, None)


def build_index(name: str, create: str | None) -> None:
    """Drop any index ``name`` (a failed build's INVALID leftover), then run ``create`` (a
    ``CREATE INDEX CONCURRENTLY`` statement; ``None`` drops only)."""
    with op.get_context().autocommit_block():
        op.execute(f"SET lock_timeout = '{LOCK_TIMEOUT}'")
        try:
            op.execute(f'DROP INDEX CONCURRENTLY IF EXISTS {name}')
            if create is not None:
                op.execute(create)
        finally:
            op.execute('RESET lock_timeout')
