"""The library: its tables, indexes, closed lists, the project kind and the month counts.

Revision ID: 0019_library
Revises: 0018c_region_rejected_index

Chapter 4, lane G0a. Everything a library project needs, in one revision so no later lane writes a
migration: ``smart_albums``, ``library_videos``, ``media_tracks``, ``media_track_points``,
``orphan_files``, ``geo_places`` (shared reference data, no row-level security), the summary
``sum_timeline`` (delta kind 11) with its ``sum_timeline_now`` view, and ``photo_search``; the columns
``projects.kind`` and ``projects.reserved``, ``photo_capture`` (eight capture fields), ``photo_files.recipe``,
``erasure_jobs.pending_files`` and ``sum_deltas.bucket`` / ``vis``; the wider closed lists of
``analysers.kind``, ``privacy_purges.kind``, ``erasure_jobs.subject_kind`` and
``embedding_spaces.target`` (``face``); the primary key of ``entity_edges`` with ``analyser_id``; the
list and lookup indexes of the library queries, and the drop of the four single-column ``project_id``
indexes that a project-leading index makes redundant.

Four indexes sit on tables a workspace already fills and are built first, concurrently, each in its own
autocommit block, so a failed build leaves nothing but a valid index and the revision can be run again.
The downgrade restores the earlier closed lists ``NOT VALID``: rows written since (a face space) stay.

Official documentation read: PostgreSQL 18 CREATE INDEX (partial, GiST, GIN, ``CONCURRENTLY``) and
Partial Indexes (https://www.postgresql.org/docs/18/indexes-partial.html), ALTER TABLE (``ADD COLUMN``
with a constant default needs no rewrite, ``ADD CONSTRAINT ... NOT VALID``), CREATE VIEW
(``security_invoker``), the GiST page for expression indexes
(https://www.postgresql.org/docs/18/gist.html), the text-search GIN index
(https://www.postgresql.org/docs/18/textsearch-indexes.html); Alembic ``op.execute`` and
``MigrationContext.autocommit_block`` (https://alembic.sqlalchemy.org/en/latest/api/runtime.html).
"""

from __future__ import annotations

from alembic import op

from src.db.migrations.concurrent import build_index
from src.db.migrations.schema_0010 import ddl, security
from src.db.migrations.schema_0019 import changes, indexes, tables


revision = '0019_library'
down_revision = '0018c_region_rejected_index'
branch_labels = None
depends_on = None

_TABLES = tuple(table for table, _ in tables.TABLES)
_PROJECT_TABLES = tuple(t for t in _TABLES if t.name != 'geo_places')


def upgrade() -> None:
    for statement in indexes.CONCURRENT_INDEXES:
        build_index(indexes.index_name(statement), statement)
    for statement in changes.COLUMN_STATEMENTS:
        op.execute(statement)
    op.execute(changes.PROJECT_KIND_CHECK)
    for statement in changes.widen_statements():
        op.execute(statement)
    op.execute(changes.ENTITY_EDGES_KEY)
    for created, storage in tables.TABLES:
        op.execute(f'{created.create_sql()} {storage}'.strip())
    security.create_policies(_PROJECT_TABLES)
    op.execute(changes.VIEW_TIMELINE_NOW)
    for statement in indexes.INDEXES:
        op.execute(statement)
    for name, _table in indexes.DROPPED_INDEXES:
        op.execute(f'DROP INDEX {name}')
    security.seed_claim_kinds()


def downgrade() -> None:
    for statement in reversed(indexes.CONCURRENT_INDEXES):
        build_index(indexes.index_name(statement), None)
    for _name, table in reversed(indexes.DROPPED_INDEXES):
        op.execute(ddl.foreign_key_index_sql(table, 'project_id', partial=False))
    for statement in reversed(indexes.INDEXES):
        if indexes.index_table(statement) in indexes.EXISTING_TABLES:
            op.execute(f'DROP INDEX {indexes.index_name(statement)}')
    op.execute('DROP VIEW sum_timeline_now')
    for dropped in reversed(_TABLES):
        op.execute(f'DROP TABLE {dropped.name}')
    for statement in changes.ENTITY_EDGES_KEY_DOWN:
        op.execute(statement)
    for statement in changes.narrow_statements():
        op.execute(statement)
    op.execute('ALTER TABLE projects DROP CONSTRAINT ck_projects_kind')
    for statement in changes.DROP_COLUMN_STATEMENTS:
        op.execute(statement)
