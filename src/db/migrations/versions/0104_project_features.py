"""Per-project curation features: the nullable ``project_settings.features`` document.

Revision ID: 0104_project_features
Revises: 0103_server_settings_key

Plan 25 card E8. The five curation feature flags and the three labelling words that were environment variables
(``OP_SCORES_ENABLED`` and its siblings) become one project's own document: ``scores`` (off, shadow or on),
``semantic_search``, ``viz_projection``, ``select_diverse``, the two term lists of the new-class proposals and the
probe's confidence floor. NULL reads as the defaults, which equal the old environment defaults, so a project that
never saved the screen behaves as before. The upgrade's import (``python -m src.services.settings_import``) writes a
0.7.0 install's environment values into every project that has no document yet.

A nullable column is a catalog-only change in PostgreSQL 18, so no table is rewritten. The downgrade drops the
column (the document is the only home of these values, and the 0.7.0 code reads the environment).

Official documentation read: PostgreSQL 18 ALTER TABLE (``ADD COLUMN``, the Notes on rewrites;
https://www.postgresql.org/docs/18/sql-altertable.html); Alembic "Operation Reference" (``add_column``,
``drop_column``; https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from alembic import op


revision = '0104_project_features'
down_revision = '0103_server_settings_key'
branch_labels = None
depends_on = None


def upgrade() -> None:
    # the installed-database catch-up replays a revision over a database already at head
    op.execute('ALTER TABLE project_settings ADD COLUMN IF NOT EXISTS features jsonb NULL')


def downgrade() -> None:
    op.drop_column('project_settings', 'features')
