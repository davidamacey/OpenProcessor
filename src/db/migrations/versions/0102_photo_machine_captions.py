"""The table of the short captions a vision model writes for a library's photos.

Revision ID: 0102_photo_machine_captions
Revises: 0101_drop_registry_migrated

Plan 23 card F18a (``docs/design/v080_rust/23_feature_lane_cards.md``, owner decision of 14 Dec 2026): captions are made
in the background by the library's own vision model, only while its endpoint runs on this host. ``photo_machine_captions``
holds one row per photo with the text, the label of the model that wrote it and the time; its key is
``(project_id, photo_key)``. It is a project table with the forced row-level security of ``schema_0010`` and is its own
table, never ``photo_state.caption``, which is the person's text. The statement and why:
``src/db/migrations/schema_0102/changes.py``. The downgrade drops the table: a caption is made again by the next run.

Official documentation read: PostgreSQL 18 CREATE TABLE (https://www.postgresql.org/docs/18/sql-createtable.html), Row
Security Policies (https://www.postgresql.org/docs/18/ddl-rowsecurity.html), Constraints, primary keys and foreign keys
with ``ON DELETE CASCADE`` (https://www.postgresql.org/docs/18/ddl-constraints.html); Alembic "Operation Reference"
(https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0102 import apply


revision = '0102_photo_machine_captions'
down_revision = '0101_drop_registry_migrated'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
