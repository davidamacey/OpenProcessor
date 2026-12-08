"""A key for the OpenTranscribe link: ``deployment_settings`` accepts ``opentranscribe_link``.

Revision ID: 0070_transcript_link_key
Revises: 0069_near_folds_fence

The video transcript sweep (``op.periodic.video_transcript``) stores what it last found out about the connection to
OpenTranscribe as one ``deployment_settings`` row, ``opentranscribe_link``
(:mod:`src.services.library.video.transcript_link`). The closed list ``ck_deployment_settings_key`` never named that
key, so the database refused the row and every sweep of a configured install ended in a ``CheckViolation``. The list
grows by ``opentranscribe_link``; nothing else changes. The downgrade deletes that row (derived state) and puts the
0060 list back.

Official documentation read: PostgreSQL 18 ALTER TABLE (``ADD CONSTRAINT ... NOT VALID``, ``VALIDATE CONSTRAINT``,
https://www.postgresql.org/docs/18/sql-altertable.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0070 import apply


revision = '0070_transcript_link_key'
down_revision = '0069_near_folds_fence'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
