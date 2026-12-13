"""The processing preset ``like_immich`` is stored as ``photo_library``.

Revision ID: 0081_photo_library_preset
Revises: 0080_privacy_and_video_reads

A data revision with no DDL. A library's stored choice (``project_settings.processing``) names a preset; the one called
``like_immich`` is now ``photo_library`` (the same stages: whole-photo vectors, faces, text, duplicates and large
previews). The old name is refused like any unknown value, so every stored one moves, and the settings revision rises so
a client holding the old document is told to read again. The downgrade moves the name back. Statements run as the
migration role, one per table, and are idempotent.

Official documentation read: PostgreSQL 18 UPDATE and JSON functions (``jsonb_set``;
https://www.postgresql.org/docs/18/sql-update.html, https://www.postgresql.org/docs/18/functions-json.html); Alembic
"Operation Reference" (``op.execute``; https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from typing import Final

import sqlalchemy as sa
from alembic import op


revision = '0081_photo_library_preset'
down_revision = '0080_privacy_and_video_reads'
branch_labels = None
depends_on = None

OLD: Final = 'like_immich'
NEW: Final = 'photo_library'
RENAME: Final = sa.text(
    "UPDATE project_settings SET processing = jsonb_set(processing, '{preset}', to_jsonb(CAST(:new AS text))), "
    "revision = revision + 1 WHERE processing ->> 'preset' = :old"
)


def upgrade() -> None:
    op.get_bind().execute(RENAME, {'old': OLD, 'new': NEW})


def downgrade() -> None:
    op.get_bind().execute(RENAME, {'old': NEW, 'new': OLD})
