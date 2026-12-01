"""Library backup: where a library is copied to, what each copy did, and the queue that runs them.

Revision ID: 0034_library_backup
Revises: 0032_understanding_indexes

Chapter 11, lane B11. Everything chapter 11 stores, in one revision so no later lane writes a migration.

Two deployment-wide tables (``schema_0034/tables.py``, no ``project_id``, no row-level-security policy, in
the pattern of ``queue_controls``; the application role reaches them through the bootstrap's grant on every
table of ``public``): ``backup_targets`` (a place, its schedule, retention and what it includes) and
``backup_runs`` (a backup, verify, prune or restore step). The indexes (``schema_0034/indexes.py``) serve the
statements R1 to R4 of the chapter's interface, section 3.

Two closed lists gain a word (``schema_0034/changes.py``): ``queue_controls.queue`` gains ``backup`` and
``library_import_items.source_kind`` gains ``apple_photos``.

The chain: this revision follows the head the branch had (``0032``). Chapter S's ``0033_probe_queue`` lives on
its own line and also widens the queue list; the coordinator re-chains this revision after it at merge and
adds ``gpu_probe`` to the frozen list.

The downgrade drops both tables, deletes the pause row of the ``backup`` queue and restores the old queue
check, and restores the old source check ``NOT VALID`` so an imported item stays.

Official documentation read: PostgreSQL 18 CREATE TABLE
(https://www.postgresql.org/docs/18/sql-createtable.html), partial indexes
(https://www.postgresql.org/docs/18/indexes-partial.html), ALTER TABLE
(https://www.postgresql.org/docs/18/sql-altertable.html); Alembic operations
(https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0034 import apply


revision = '0034_library_backup'
down_revision = '0032_understanding_indexes'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
