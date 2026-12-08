"""Library completeness: folders, health, imports, rules, the tree, queues, statistics, points, pins.

Revision ID: 0031_library_completeness
Revises: 0030_collection_words

Chapter 9, lane B9. Everything chapter 9 stores, in one revision so no later lane writes a migration.

New tables (``schema_0031/tables.py``, each with ``project_id`` and the forced row-level-security policy of
``schema_0010``): ``library_health_findings``, ``library_statistics``, ``library_import_items``,
``automation_runs``, ``automation_cursors`` and ``storage_tree_links``. Two tables have no project:
``queue_controls`` (the paused queues of the deployment, in the pattern of ``gpu_devices``) and
``geo_points`` (the landmark data set of RN9a, replaced whole by each release, in the pattern of
``geo_places``; a landmark's public key is its unique ``gers_id``, Overture's stable id, and the row ordinal
``point_id`` is internal).

New columns, all null or with a constant default, so PostgreSQL changes the catalogue and rewrites no
table (PostgreSQL 18 ALTER TABLE, "ADD COLUMN": https://www.postgresql.org/docs/18/sql-altertable.html; the
pattern of ``0020a_utility_by_metadata``): ``person_details.pinned_at``; ``erased_originals.source_key``,
``quarantine_key``, ``quarantined_at``; ``photo_signals.colours``; ``photos.checked_at``;
``photos.added_xid`` and ``claims.added_xid`` (``xid8``, the transaction that wrote the row: the rules walk
photos and confirmed faces by ``(added_xid, key)`` below ``pg_snapshot_xmin(pg_current_snapshot())``, so a row
whose transaction commits late is not passed; PostgreSQL 18, 9.27.5 "Transaction ID and Snapshot Information
Functions", https://www.postgresql.org/docs/18/functions-info.html#FUNCTIONS-PG-SNAPSHOT; added with the
constant ``'1'``, then ``SET DEFAULT pg_current_xact_id()``, so no table is rewritten);
``photo_capture.projection``; ``near_dup_groups.reason`` (``purpose`` is ``dedup`` or ``leak`` and tells
nothing about how a stack was made, so the reason is a column of its own); ``photo_places.point_gers_id`` (the landmark's ``gers_id``, kept across reinstalls).
``faces.landmarks`` and ``faces.det_score`` lose NOT NULL: a face a person drew or a file named has no
detection, and a CHECK alone cannot allow a NULL. The landmark check allows NULL, and a pair check says both
are empty together. The closed lists of ``analysers.kind`` and ``config_documents.kind`` gain
``face_drawn``, ``face_region_import`` and ``library_automation``; the claim kind ``person_pinned_set`` is
seeded into ``claim_kinds``.

The indexes (``schema_0031/indexes.py``) and the statement of the chapter's interface that needs each:
``ix_photos_storage_key_c`` (F1 one level of the folder tree by a loose index scan, F2 the counts of a page
of child folders, F3 the folders of a small folder: ``storage_key COLLATE "C"`` as a collated column, not an
expression, so a count is an index-only scan; the database collation is linguistic, under which a range of
one folder can hold a sibling's keys; PostgreSQL 18, 11.10 operator classes and operator families,
https://www.postgresql.org/docs/18/indexes-opclass.html, 23.2 collation support,
https://www.postgresql.org/docs/18/collation.html, CREATE INDEX,
https://www.postgresql.org/docs/18/sql-createindex.html); ``ix_photos_checked`` (H1 the next photos to
check); ``ix_photos_uploaded`` (H4 the kept originals in key order, partial on the statement's own
predicate); ``uq_library_health_findings_target`` (H3 the idempotent upsert and the resolve),
``ix_library_health_open`` (H2 open findings) and ``ix_library_health_closed`` (H2b dismissed and
resolved), both partial (https://www.postgresql.org/docs/18/indexes-partial.html);
``ix_person_details_pinned`` (PP1 pinned people first); ``ix_face_state_review`` (the review counts of the
people screens, a partial index over the faces in review); ``ix_erased_originals_quarantine`` (Q1 the
quarantine list); ``ix_erased_originals_refused`` (R1 the files whose quarantine move was refused);
``ix_photo_signals_colours`` (C1 photos of a colour: a GIN index over the project and the
colour array, the uuid operator class from ``btree_gin``, https://www.postgresql.org/docs/18/gin.html and
https://www.postgresql.org/docs/18/btree-gin.html); ``ix_photo_signals_no_colours`` (C2 the photos whose colours are not read yet: a partial index over
the NULL rows, what ``GET colours`` counts, https://www.postgresql.org/docs/18/indexes-partial.html); ``ix_library_videos_size`` (CU3 large videos); ``ix_library_import_items_recent`` (I2 the imports page,
newest first), ``ix_library_import_items_op`` (I1 the undo of a batch, partial);
``ix_geo_points_point`` (PL1 the nearest landmark); ``ix_photo_places_point`` (PL1 the photos of a
landmark); ``ix_photos_added_xid`` (A3 the pipeline triggers' cursor walk); ``ix_claims_face_confirmed`` (A3 the
``person_confirmed`` trigger's cursor walk, partial: only confirmed faces); ``ix_claims_mark_photo`` (A1 the lock
of a favourite or archive action, partial: only the mark claims); the primary keys of ``library_import_items`` (I1), of
``automation_runs`` (A1 "acted once"), of ``automation_cursors`` (A2), of ``library_statistics`` (S1), of
``queue_controls`` (J1) and the unique ``uq_storage_tree_links_link_path`` (T1 collisions and the rebuild).
Seven more are foreign-key indexes no statement reads (15a section 1): the cascade of an erased photo
(``ix_library_health_findings_photo_key``, ``ix_library_import_items_photo_key``,
``ix_automation_runs_photo``), of an erased person (``ix_library_import_items_entity_key``), the ``SET
NULL`` of a deleted job (``ix_library_health_findings_job_id``) and the project column of the two tables
whose key is the rule (``ix_automation_runs_project_id``, ``ix_automation_cursors_project_id``).

Every index is built in the revision's transaction, not concurrently: the tables are new, or the index is on
a column this revision adds (PostgreSQL 18 CREATE INDEX).

The downgrade drops the tables, removes the claim-kind row (it refuses, with the foreign-key error, while a
claim of that kind exists: claims are never deleted), drops the columns (with their checks and indexes),
refuses while a face has no detection (``changes.FACES_WITHOUT_DETECTION_SENTENCE``) and restores the old
closed lists ``NOT VALID``, so a row of a new value stays.

Official documentation read: PostgreSQL 18 ALTER TABLE, CREATE INDEX, partial indexes, GIN and btree_gin
(linked above), CREATE POLICY (https://www.postgresql.org/docs/18/sql-createpolicy.html), Row Security
Policies (https://www.postgresql.org/docs/18/ddl-rowsecurity.html); Alembic operations
(https://alembic.sqlalchemy.org/en/latest/ops.html).
"""

from __future__ import annotations

from src.db.migrations.schema_0031 import apply


revision = '0031_library_completeness'
down_revision = '0030_collection_words'
branch_labels = None
depends_on = None


def upgrade() -> None:
    apply.upgrade_all()


def downgrade() -> None:
    apply.downgrade_all()
