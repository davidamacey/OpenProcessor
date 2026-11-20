"""Ingest writes the record: the renditions analyser kind, and ``image_contents`` fenced to the core API.

Revision ID: 0012_ingest_cutover
Revises: 0011_storage_indexes

Ingest stores a project's photos as ``photos`` rows from this revision on (15c S1a-ii), so the content
key of ``image_contents`` keeps only the core API's global index: the rows that name a project are
deleted and ``CHECK (project_id IS NULL)`` keeps them out. A project made before this revision has no
record and no vector tables; the owner's rule is "wipe and re-ingest", so nothing here copies them.

The closed set of ``analysers.kind`` gains ``renditions``: one analyser row names the engine's table of
renditions that a ``photo_derivatives`` row was made by (chapter 2 interface, section 10.10). A ``CHECK``
cannot be altered in place, so it is dropped and created again with the longer list.

Official documentation read: PostgreSQL 18 ALTER TABLE (ADD and DROP CONSTRAINT, DISABLE TRIGGER: "the
ability to disable triggers is restricted to the table owner"), Row Security Policies ("FORCE ROW
LEVEL SECURITY ... the table owner is subject to row security"), ``set_config`` with ``is_local``
(https://www.postgresql.org/docs/18/functions-admin.html#FUNCTIONS-ADMIN-SET); Alembic ``op.execute``.
"""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0010.ddl import closed_set
from src.db.migrations.schema_0010.record import ANALYSER_KINDS


revision = '0012_ingest_cutover'
down_revision = '0011_storage_indexes'
branch_labels = None
depends_on = None

ANALYSER_KINDS_0012 = (*ANALYSER_KINDS, 'renditions')


def _kind_check(kinds: tuple[str, ...]) -> str:
    return f'ALTER TABLE analysers ADD CONSTRAINT ck_analysers_kind CHECK ({closed_set("kind", kinds)})'


def _deployment_scope(on: bool) -> None:
    # image_contents forces row security on its owner: only the deployment scope sees every project's
    # rows. The setting is local to the migration's transaction.
    op.execute(f"SELECT set_config('op.scope', '{'deployment' if on else ''}', true)")


RUN_TAG_INDEX = (
    # ingest_summary and the run-scoped count of GET /ingest/status: the photos of one upload run
    'CREATE INDEX ix_photos_run_tag ON photos (project_id, ingest_run_tag) '
    'WHERE ingest_run_tag IS NOT NULL'
)


def upgrade() -> None:
    op.execute(RUN_TAG_INDEX)
    op.execute('ALTER TABLE analysers DROP CONSTRAINT ck_analysers_kind')
    op.execute(_kind_check(ANALYSER_KINDS_0012))
    _deployment_scope(True)
    op.execute('DELETE FROM image_contents WHERE project_id IS NOT NULL')
    _deployment_scope(False)
    # validation reads every row, whatever the policy: a row left behind fails the migration
    op.execute(
        'ALTER TABLE image_contents ADD CONSTRAINT ck_image_contents_core_only '
        'CHECK (project_id IS NULL)'
    )


def downgrade() -> None:
    op.execute('DROP INDEX ix_photos_run_tag')
    op.execute('ALTER TABLE image_contents DROP CONSTRAINT ck_image_contents_core_only')
    _deployment_scope(True)
    renditions = "SELECT analyser_id FROM analysers WHERE kind = 'renditions'"
    op.execute(f'DELETE FROM photo_derivatives WHERE analyser_id IN ({renditions})')  # nosec B608  constant
    op.execute(f'DELETE FROM analysis_ledger WHERE analyser_id IN ({renditions})')  # nosec B608  constant
    _deployment_scope(False)
    # analysers is immutable by trigger; the owner lifts it for the rows of the kind that goes
    op.execute('ALTER TABLE analysers DISABLE TRIGGER analysers_immutable')
    op.execute("DELETE FROM analysers WHERE kind = 'renditions'")
    op.execute('ALTER TABLE analysers ENABLE TRIGGER analysers_immutable')
    op.execute('ALTER TABLE analysers DROP CONSTRAINT ck_analysers_kind')
    op.execute(_kind_check(ANALYSER_KINDS))
