"""Catch-up: bring an install that applied 0039 before three in-place edits to the schema of a fresh head.

Revision ID: 0040_installed_catchup
Revises: 0039_phone_sync

Three revisions were edited after an install had applied them, so that install stayed behind while a fresh
database got the new schema (``schema_0040/apply.py`` names them). This revision reads the catalogue and runs
the owning revision's own statements only where an object is missing or differs: on a fresh database it
changes nothing. ``0038_sharing`` stays where it is in the chain, so a fresh database still runs it in order;
here it runs again, whole, only when its first table is absent.

The downgrade is empty: the objects belong to ``0010``, ``0037`` and ``0038``, whose downgrades remove them.

From here on a revision an install has applied is never edited: ``tests/storage/test_released_revisions.py``
holds a checksum of each one and fails on any change (CONTRIBUTING.md, "Migrations").

Official documentation read: PostgreSQL 18 ALTER TABLE, ``ALTER COLUMN ... TYPE ... USING``
(https://www.postgresql.org/docs/18/sql-altertable.html), CREATE INDEX, "Building Indexes Concurrently"
(https://www.postgresql.org/docs/18/sql-createindex.html), object identifier functions ``to_regclass`` and
``to_regprocedure`` (https://www.postgresql.org/docs/18/functions-info.html); Alembic
``MigrationContext.autocommit_block`` (https://alembic.sqlalchemy.org/en/latest/api/runtime.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0040 import apply


revision = '0040_installed_catchup'
down_revision = '0039_phone_sync'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    """Nothing: each object this revision may create is removed by the downgrade of the revision that owns it."""
