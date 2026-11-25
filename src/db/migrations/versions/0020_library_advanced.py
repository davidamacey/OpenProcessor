"""The advanced library features: curate, create, calendar, music, text readings and meanings.

Revision ID: 0020_library_advanced
Revises: 0019l_video_tracks_reader

Chapter 5, lane B0a. Everything chapter 5 needs, in one revision so no later lane writes a migration:
the tables of exclusion rules, events, memories, calendars, music, renders, the text policy and meanings
(``schema_0020/tables.py``, each with ``project_id`` and the forced row-level-security policy of
``schema_0010``); the text-reading columns of ``box_texts`` and ``box_state``; ``faces.sharpness``;
``project_settings.library``; ``near_dup_groups.auto_top_key``; the wider closed lists of
``config_documents.kind``, ``analysers.kind``, ``entities.kind`` and ``box_texts.reader``; the claim
kinds of the chapter.

It also removes what the vote replaces: the two group tables of ``0007_region_text`` go (a vote is
``box_texts`` rows now), the run trigger ``consensus`` becomes ``vote`` and the project-state key
``region_text_consensus_marker`` becomes ``region_text_vote_marker``, in the checks and in the stored
rows; ``photo_signals.utility_class`` and ``aesthetic`` are dropped.

Three indexes sit on tables a library already fills (on columns that exist) and are built first,
concurrently, each in its own autocommit block, so a failed build leaves nothing but a valid index and the revision can be run again.
The downgrade makes the vote tables again, empty, renames the rows back before it restores the old checks,
puts the two signal columns back empty and removes the claim-kind rows (it refuses, with the foreign-key
error, while a claim of those kinds exists: claims are never deleted). Closed lists that rows of the new
values may use come back ``NOT VALID``.

Official documentation read: PostgreSQL 18 CREATE INDEX (partial, ``NULLS NOT DISTINCT``,
``CONCURRENTLY``) and Partial Indexes (https://www.postgresql.org/docs/18/indexes-partial.html), ALTER
TABLE (``ADD COLUMN`` with a constant default needs no rewrite, ``DROP COLUMN`` drops its constraints and
indexes, ``ADD CONSTRAINT ... NOT VALID``), Row Security Policies
(https://www.postgresql.org/docs/18/ddl-rowsecurity.html: ``FORCE ROW LEVEL SECURITY``, ``CREATE
POLICY``); Alembic ``op.execute`` and ``MigrationContext.autocommit_block``
(https://alembic.sqlalchemy.org/en/latest/api/runtime.html).
"""

from __future__ import annotations

from alembic import op

from src.db.migrations.concurrent import build_index
from src.db.migrations.schema_0010 import ddl, security
from src.db.migrations.schema_0020 import changes, indexes, tables


revision = '0020_library_advanced'
down_revision = '0019l_video_tracks_reader'
branch_labels = None
depends_on = None


def upgrade() -> None:
    for statement in indexes.CONCURRENT_INDEXES:
        build_index(indexes.index_name(statement), statement)
    for statement in changes.COLUMN_STATEMENTS:
        op.execute(statement)
    for statement in changes.widen_statements():
        op.execute(statement)
    for statement in changes.vote_rename_statements():
        op.execute(statement)
    for statement in changes.DROP_VOTE_TABLES:
        op.execute(statement)
    ddl.create(tables.TABLES)
    security.create_policies(tables.TABLES)
    for statement in indexes.INDEXES:
        op.execute(statement)
    security.seed_claim_kinds()


def downgrade() -> None:
    for statement in reversed(indexes.CONCURRENT_INDEXES):
        build_index(indexes.index_name(statement), None)
    kinds = ', '.join(f"'{k}'" for k in changes.NEW_CLAIM_KINDS)
    op.execute(f'DELETE FROM claim_kinds WHERE kind IN ({kinds})')  # nosec B608  the closed list above
    for table in reversed(tables.TABLES):
        op.execute(f'DROP TABLE {table.name}')
    for statement in changes.vote_restore_statements():
        op.execute(statement)
    changes.restore_vote_tables()
    for statement in changes.narrow_statements():
        op.execute(statement)
    for statement in changes.DOWN_COLUMN_STATEMENTS:
        op.execute(statement)
