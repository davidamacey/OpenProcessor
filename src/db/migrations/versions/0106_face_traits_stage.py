"""``face_traits`` is a stored stage of the photo choice: every stored document gains the key, off.

Revision ID: 0106_face_traits_stage
Revises: 0102_photo_machine_captions

Plan 23 card F7a (``docs/design/v080_rust/23_feature_lane_cards.md``, plan 17 section 3.6). A stored ``processing``
document must hold every stored stage (the shape check of a stored choice is exact), so the new stage ``face_traits``
(a workspace's own opt-in to the faces its filters read) is added, off, to each object-shaped document of every project.
Off means nothing starts and nothing is stored that was not before: the stage is in no preset, and a library refuses it.
A project with no stored choice reads as ``full`` and needs no row. The settings revision rises, so a client holding the
old document is told to read again. A value that is no object is left alone: the reader refuses it, as before.

A data revision with no DDL: one ``UPDATE`` over ``project_settings`` (one row per project), idempotent (a document that
has the key is not touched). The downgrade removes the key from every document.

The statements have the shape of ``0089_expressions_stage``, which cites the pages it was written from: the PostgreSQL 18
JSON functions (https://www.postgresql.org/docs/18/functions-json.html) and UPDATE
(https://www.postgresql.org/docs/18/sql-update.html), and Alembic's "Operation Reference"
(https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from typing import Final

import sqlalchemy as sa
from alembic import op


revision = '0106_face_traits_stage'
down_revision = '0102_photo_machine_captions'
branch_labels = None
depends_on = None

#: Written out, never imported from the live code: a released revision must keep doing what it did.
ADD_KEY: Final = sa.text(
    """
UPDATE project_settings SET
    processing = jsonb_set(processing, '{stages,face_traits}', 'false'::jsonb, true),
    revision = revision + 1
WHERE jsonb_typeof(processing) = 'object'
  AND jsonb_typeof(processing -> 'stages') = 'object'
  AND NOT (processing -> 'stages' ? 'face_traits')
"""
)
DROP_KEY: Final = sa.text(
    """
UPDATE project_settings SET
    processing = jsonb_set(processing, '{stages}', (processing -> 'stages') - 'face_traits'),
    revision = revision + 1
WHERE jsonb_typeof(processing) = 'object'
  AND jsonb_typeof(processing -> 'stages') = 'object'
  AND processing -> 'stages' ? 'face_traits'
"""
)


def upgrade() -> None:
    op.get_bind().execute(ADD_KEY)


def downgrade() -> None:
    op.get_bind().execute(DROP_KEY)
