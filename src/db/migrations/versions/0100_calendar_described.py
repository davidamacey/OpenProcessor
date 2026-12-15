"""An index for the calendar entries that hold a description.

Revision ID: 0100_calendar_described
Revises: 0099_drop_unbuilt_research

``calendar_events (project_id) WHERE description IS NOT NULL`` serves clearing every stored description of a library
when "store descriptions" is turned off, which read the whole table. The statement and why:
``src/db/migrations/schema_0100/changes.py``. No table or column changes; the index is built without blocking writes.

Official documentation read: PostgreSQL 18 Partial Indexes (https://www.postgresql.org/docs/18/indexes-partial.html:
an index over the rows a predicate keeps, used when the query's conditions imply it), CREATE INDEX on building
concurrently (https://www.postgresql.org/docs/18/sql-createindex.html) and Row Security Policies, where only a
leakproof condition is pushed into an index scan (https://www.postgresql.org/docs/18/ddl-rowsecurity.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0100 import apply


revision = '0100_calendar_described'
down_revision = '0099_drop_unbuilt_research'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
