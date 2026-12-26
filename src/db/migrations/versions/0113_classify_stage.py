"""``classify`` is a stored stage of the photo choice: every stored document gains the key, off.

Revision ID: 0113_classify_stage
Revises: 0112_class_former_names

Plan 34 card J5 (``docs/design/v080_rust/34_engine_families_and_kernels_plan.md``). A stored ``processing`` document
must hold every stored stage (the shape check of a stored choice is exact), so the new stage ``classify`` (a classifier
names each detected object again) is added, off, to each object-shaped document of every project. Off means nothing
starts and nothing is stored that was not before: the stage is in no preset. A project with no stored choice reads as
``full`` and needs no row. The settings revision rises, so a client holding the old document is told to read again. A
value that is no object is left alone: the reader refuses it, as before.

A data revision with no DDL: one ``UPDATE`` over ``project_settings`` (one row per project), idempotent (a document that
has the key is not touched). The downgrade removes the key from every document. The statements have the shape of
``0106_face_traits_stage``, whose module names the pages they were written from.
"""

from __future__ import annotations

from typing import Final

import sqlalchemy as sa
from alembic import op


revision = '0113_classify_stage'
down_revision = '0112_class_former_names'
branch_labels = None
depends_on = None

#: Written out, never imported from the live code: a released revision must keep doing what it did.
ADD_KEY: Final = sa.text(
    """
UPDATE project_settings SET
    processing = jsonb_set(processing, '{stages,classify}', 'false'::jsonb, true),
    revision = revision + 1
WHERE jsonb_typeof(processing) = 'object'
  AND jsonb_typeof(processing -> 'stages') = 'object'
  AND NOT (processing -> 'stages' ? 'classify')
"""
)
DROP_KEY: Final = sa.text(
    """
UPDATE project_settings SET
    processing = jsonb_set(processing, '{stages}', (processing -> 'stages') - 'classify'),
    revision = revision + 1
WHERE jsonb_typeof(processing) = 'object'
  AND jsonb_typeof(processing -> 'stages') = 'object'
  AND processing -> 'stages' ? 'classify'
"""
)


def upgrade() -> None:
    op.get_bind().execute(ADD_KEY)


def downgrade() -> None:
    op.get_bind().execute(DROP_KEY)
