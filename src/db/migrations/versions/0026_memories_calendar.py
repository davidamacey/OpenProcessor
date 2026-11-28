"""Memories and calendar albums: two claim kinds, a birth date, the surfacing log, photo views, album overrides.

Revision ID: 0026_memories_calendar
Revises: 0025_gpu_devices_by_host

Chapter 8, lane B8. Everything chapter 8 stores, in one revision so no later lane writes a migration.

New tables (``schema_0026/tables.py``, each with ``project_id`` and the forced row-level-security policy
of ``schema_0010``): ``person_details`` (a person's birth date, the fold output of ``person_birth_date_set``),
``memory_surfaced`` (the memories shown on a day), ``photo_exposure`` (when a photo was shown and opened)
and ``smart_album_overrides`` (a person's adds and removals on a calendar album).

New columns, all with a constant default or null, so PostgreSQL changes the catalogue and rewrites no
table (PostgreSQL 18 ALTER TABLE, "ADD COLUMN": https://www.postgresql.org/docs/18/sql-altertable.html;
the pattern of ``0020a_utility_by_metadata``): ``entity_state.note``; ``memory_details.stage``,
``ready_at``, ``built_at``, ``n_new_photos``, ``score_terms``; ``smart_albums.state``, ``mode``,
``calendar_event_key``; ``calendar_sources.auto_album_min_photos``, ``auto_accept_min_score``,
``trust_offer_dismissed``; ``calendar_matches.decided_by``, ``decided_at``. The closed lists of
``memory_details.kind``, ``smart_albums.kind`` and ``config_documents.kind`` gain ``rediscover`` and
``tradition``, ``calendar_album`` and ``memories_ranking``; the two claim kinds ``entity_note_set`` and
``person_birth_date_set`` are seeded into ``claim_kinds``.

The indexes (``schema_0026/indexes.py``) and the statement of the chapter's interface that needs each:
``ix_entity_state_words`` (N1, collections found by typed words: a partial GIN on the text-search
expression of name, description and note; PostgreSQL 18 "Preferred index types for text search",
https://www.postgresql.org/docs/18/textsearch-indexes.html and "Creating Indexes",
https://www.postgresql.org/docs/18/textsearch-tables.html, GIN https://www.postgresql.org/docs/18/gin.html);
``ix_person_details_birthday`` (P1, the birthdays of a day; a partial index,
https://www.postgresql.org/docs/18/indexes-partial.html); ``ix_memory_surfaced_entity`` (T3, when a memory
was last surfaced) beside the primary key ``(project_id, surfaced_on, entity_key)`` (T1 the picks of a day,
T2 the picks of the last ``shown_days``); ``photo_exposure``'s primary key (X1 the upsert by key; X2 the
rediscover anti-join, probed from ``ix_photo_state_taken``); ``uq_smart_albums_calendar_event`` (K1, the
idempotent upsert of an entry's album); ``ix_smart_albums_state`` (K2, the suggestions list and its cap);
``smart_album_overrides``' primary key (K3, an override read inside the album's list statement) with
``ix_smart_album_overrides_photo`` (erasure of a photo). Five more are foreign-key indexes no statement
reads (15a section 1): ``ix_smart_albums_calendar_event_key`` (the ``SET NULL`` of a deleted calendar entry)
and the project column of ``person_details``, ``photo_exposure`` and ``smart_album_overrides``
(``ix_person_details_project_id``, ``ix_photo_exposure_project_id``, ``ix_smart_album_overrides_project_id``).

The word index is built in the revision's transaction, not concurrently: it is on a column this revision
adds, and ``entity_state`` already sits under the lock of the ``ALTER TABLE`` that adds the column. The
text-search configuration is ``op_simple`` (``src/db/search_config.py``, made by ``0022_search_unaccent``).

The downgrade drops the tables, removes the claim-kind rows (it refuses, with the foreign-key error, while a
claim of those kinds exists: claims are never deleted), drops the columns (with their checks, indexes and
foreign key) and restores the old closed lists ``NOT VALID``, so a row of a new value stays.

Official documentation read: PostgreSQL 18 ALTER TABLE, CREATE INDEX and CREATE POLICY
(https://www.postgresql.org/docs/18/sql-createpolicy.html), Row Security Policies
(https://www.postgresql.org/docs/18/ddl-rowsecurity.html); Alembic operations
(https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from alembic import op

from src.db.migrations.schema_0010 import ddl, security
from src.db.migrations.schema_0026 import changes, indexes, tables


revision = '0026_memories_calendar'
down_revision = '0025_gpu_devices_by_host'
branch_labels = None
depends_on = None


def upgrade() -> None:
    for statement in changes.COLUMN_STATEMENTS:
        op.execute(statement)
    for statement in changes.widen_statements():
        op.execute(statement)
    ddl.create(tables.TABLES)
    security.create_policies(tables.TABLES)
    for statement in indexes.INDEXES:
        op.execute(statement)
    security.seed_claim_kinds()


def downgrade() -> None:
    kinds = ', '.join(f"'{k}'" for k in changes.NEW_CLAIM_KINDS)
    op.execute(f'DELETE FROM claim_kinds WHERE kind IN ({kinds})')  # nosec B608  the closed list above
    for table in reversed(tables.TABLES):
        op.execute(f'DROP TABLE {table.name}')
    for statement in changes.DOWN_COLUMN_STATEMENTS:
        op.execute(statement)
    for statement in changes.narrow_statements():
        op.execute(statement)
