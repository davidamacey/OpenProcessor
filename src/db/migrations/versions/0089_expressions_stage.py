"""``expressions`` is a stored stage of the photo choice: every stored document gains the key.

Revision ID: 0089_expressions_stage
Revises: 0088_camera_clocks

Plan 17 card CQ7 (``docs/design/v080_rust/17_culling_and_photo_quality_plan.md`` section 3.5). A stored ``processing``
document must hold every stored stage (the shape check of a stored choice is exact), so the new stage ``expressions``
is added to each object-shaped document. A library whose stored preset is ``full`` gets it on (``full`` now includes
the stage, and its name is derived from the set); every other document, and every workspace, gets it off, so what
ran on a project's new photos before keeps running and nothing else starts. A project with no stored choice reads as
``full`` and needs no row. The settings revision rises, so a client holding the old document is told to read again.
A value that is no object is left alone: the reader refuses it, as before.

A data revision with no DDL: one ``UPDATE`` over ``project_settings`` (one row per project), idempotent (a document that
has the key is not touched). The downgrade removes the key from every document.

Official documentation read: PostgreSQL 18 JSON functions (``jsonb_set``, ``?``, ``-``, ``jsonb_typeof``;
https://www.postgresql.org/docs/18/functions-json.html) and UPDATE ... FROM
(https://www.postgresql.org/docs/18/sql-update.html); Alembic "Operation Reference" (``op.execute``;
https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from typing import Final

import sqlalchemy as sa
from alembic import op


revision = '0089_expressions_stage'
down_revision = '0088_camera_clocks'
branch_labels = None
depends_on = None

#: Written out, never imported from the live code: a released revision must keep doing what it did.
ADD_KEY: Final = sa.text(
    """
UPDATE project_settings s SET
    processing = jsonb_set(
        s.processing, '{stages,expressions}',
        to_jsonb(p.kind = 'library' AND s.processing ->> 'preset' = 'full'), true),
    revision = s.revision + 1
FROM projects p
WHERE p.id = s.project_id
  AND jsonb_typeof(s.processing) = 'object'
  AND jsonb_typeof(s.processing -> 'stages') = 'object'
  AND NOT (s.processing -> 'stages' ? 'expressions')
"""
)
DROP_KEY: Final = sa.text(
    """
UPDATE project_settings SET
    processing = jsonb_set(processing, '{stages}', (processing -> 'stages') - 'expressions'),
    revision = revision + 1
WHERE jsonb_typeof(processing) = 'object'
  AND jsonb_typeof(processing -> 'stages') = 'object'
  AND processing -> 'stages' ? 'expressions'
"""
)


def upgrade() -> None:
    op.get_bind().execute(ADD_KEY)


def downgrade() -> None:
    op.get_bind().execute(DROP_KEY)
