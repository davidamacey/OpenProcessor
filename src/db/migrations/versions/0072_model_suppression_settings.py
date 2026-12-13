"""``model_suppression_settings``: the suppression a detector runs with when it is not the model's own.

Revision ID: 0072_model_suppression_settings
Revises: 0071_retire_detector_output

The score floor, overlap threshold, class rule and row limit of a detector are the user's choice (plan 09 T11).
The model file records the recipe it was exported with; this table records what the user changed, one row per
model name, deployment-wide (no project, no row security: the same data as ``serving_reports``). A null column
is the model's own value, so a row says only what differs, and a new export of the model keeps the user's
choices. ``PUT /models/{name}/suppression`` writes it, ingest and ``/detect`` read it.

A new table, so no existing row is rewritten; a replay of the revision leaves a table it finds as it is. The unique key on ``model_name`` is the index of both
statements (the read by name and the upsert's arbiter); the integer key is the identity every table has and
nothing outside refers to. The bounds are checks so a value no route accepts can never be stored.

Official documentation read: PostgreSQL 18 CREATE TABLE (identity columns, CHECK, UNIQUE) and INSERT ... ON
CONFLICT (https://www.postgresql.org/docs/18/sql-createtable.html,
https://www.postgresql.org/docs/18/sql-insert.html); Alembic operations
(https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

import sqlalchemy as sa
from alembic import op

from src.db.migrations.schema_0010.ddl import IDENTITY, Table, ck, pk, uq
from src.domain.suppression import MAX_DET


revision = '0072_model_suppression_settings'
down_revision = '0071_retire_detector_output'
branch_labels = None
depends_on = None

MODEL_SUPPRESSION_SETTINGS = Table(
    'model_suppression_settings',
    (
        f'id integer NOT NULL {IDENTITY}',
        'model_name text NOT NULL',
        'conf real NULL',
        'iou real NULL',
        'agnostic boolean NULL',
        'max_det integer NULL',
        'updated_at timestamptz NOT NULL DEFAULT now()',
    ),
    (
        pk('id'),
        uq('uq_model_suppression_settings_model_name', 'model_name'),
        ck('conf', 'conf IS NULL OR (conf >= 0 AND conf <= 1)'),
        ck('iou', 'iou IS NULL OR (iou >= 0 AND iou <= 1)'),
        ck('max_det', f'max_det IS NULL OR (max_det >= 1 AND max_det <= {MAX_DET})'),
    ),
)


def upgrade() -> None:
    # the installed-database catch-up replays a revision over a database that already holds it; ``CREATE TABLE`` of
    # the shared builder has no ``IF NOT EXISTS`` form, so the revision asks the catalogue first
    if op.get_context().as_sql or (
        op.get_bind()
        .execute(sa.text('SELECT to_regclass(:name)'), {'name': MODEL_SUPPRESSION_SETTINGS.name})
        .scalar()
        is None
    ):
        op.execute(MODEL_SUPPRESSION_SETTINGS.create_sql())


def downgrade() -> None:
    op.execute('DROP TABLE model_suppression_settings')
