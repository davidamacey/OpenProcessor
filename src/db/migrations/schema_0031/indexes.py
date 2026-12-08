"""The indexes of revision 0031, each with the statement of INTERFACE section 3 (chapter 9) that needs it.

All are built in the revision's transaction: the tables are new, or the index is on a column this revision
adds, or (``ix_photos_storage_key_c``, ``ix_library_videos_size``) on a table the upgrade of a library of the
size the product holds builds in seconds. The last block is foreign-key indexes no statement reads (15a
section 1): erasing a photo, an entity, a job or a project must not scan the child table.
"""

from __future__ import annotations


INDEXES: tuple[str, ...] = (
    # PP1 (lane L-PP): the pinned people first, WHERE project_id ORDER BY pinned_at
    (
        'CREATE INDEX ix_person_details_pinned ON person_details (project_id, pinned_at) '
        'WHERE pinned_at IS NOT NULL'
    ),
    # the review counts of the people screens (lane L-PP's "faces to review"): the faces a person has still to
    # answer, one entry per face. The count walks it by project and probes each person by key; a partial
    # index holds only the faces in review (a small share of the library's faces).
    (
        'CREATE INDEX ix_face_state_review ON face_state (project_id, person_entity_key, face_key) '
        "WHERE person_state = 'suggested'"
    ),
    # Q1 (lane L-QR): the quarantine list, newest first
    (
        'CREATE INDEX ix_erased_originals_quarantine ON erased_originals '
        '(project_id, quarantined_at DESC) WHERE quarantine_key IS NOT NULL'
    ),
    # R1 (lane L-QR): the files whose move quarantine refused (a tombstone that names where the file stayed)
    (
        'CREATE INDEX ix_erased_originals_refused ON erased_originals '
        '(project_id, erased_at DESC) WHERE source_key IS NOT NULL AND quarantine_key IS NULL'
    ),
    # C1 (lane L-COL): the photos of a colour, project_id = :p AND colours && :wanted (btree_gin gives uuid)
    'CREATE INDEX ix_photo_signals_colours ON photo_signals USING gin (project_id, colours)',
    # C2 (lane L-COL, audit F1): the photos whose colours are not read yet, the rare set the ``GET colours`` count walks
    (
        'CREATE INDEX ix_photo_signals_no_colours ON photo_signals (project_id, photo_key) '
        'WHERE colours IS NULL'
    ),
    # F1 loose index scan of one level, F2 the counts of a page of child folders, F3 the folders of a small
    # folder (lane L-FT): ``storage_key COLLATE "C"`` as a collated column, not an expression, so a count is
    # an index-only scan. PostgreSQL 18, 11.10 operator classes and 23.2 collation support; CREATE INDEX.
    (
        'CREATE INDEX ix_photos_storage_key_c ON photos '
        '(project_id, storage_key COLLATE "C", photo_key)'
    ),
    # H1 (lane L-HR): the next photos to check, never-checked first
    ('CREATE INDEX ix_photos_checked ON photos (project_id, checked_at NULLS FIRST, photo_key)'),
    # H4 (lane L-HR): the photos whose original the product kept, ``WHERE project_id = :p AND photo_key > :after AND
    # starts_with(storage_key, 'store/') ORDER BY photo_key LIMIT :n``. Partial on the statement's own predicate and
    # in its own order: the page is a range of this index whatever share of the library was imported by copy (the
    # statistics of ``storage_key`` are built in the column's collation, so no estimate of the prefix can be
    # trusted to choose between this walk and a sort), and the index holds only the kept originals.
    # https://www.postgresql.org/docs/18/indexes-partial.html
    (
        'CREATE INDEX ix_photos_uploaded ON photos (project_id, photo_key) '
        "WHERE starts_with(storage_key, 'store/')"
    ),
    # H3 (lane L-HR): the idempotent upsert and the resolve; ON CONFLICT names these four expressions
    (
        'CREATE UNIQUE INDEX uq_library_health_findings_target ON library_health_findings '
        "(project_id, kind, coalesce(photo_key, 0), coalesce(path, ''))"
    ),
    # H2 (lane L-HR): the open findings, newest first
    (
        'CREATE INDEX ix_library_health_open ON library_health_findings (project_id, finding_key DESC) '
        'WHERE dismissed_at IS NULL AND resolved_at IS NULL'
    ),
    # H2b (lane L-HR): the dismissed and resolved findings, newest first ("show again")
    (
        'CREATE INDEX ix_library_health_closed ON library_health_findings (project_id, finding_key DESC) '
        'WHERE dismissed_at IS NOT NULL OR resolved_at IS NOT NULL'
    ),
    # A3 (lane L-RU): the pipeline triggers' cursor walk, photos after an ``(added_xid, photo_key)`` cursor
    'CREATE INDEX ix_photos_added_xid ON photos (project_id, added_xid, photo_key)',
    # A3 (lane L-RU): the ``person_confirmed`` trigger's cursor walk, claims after an ``(added_xid, claim_id)``
    # cursor; partial, so only the confirmed faces pay for it
    (
        'CREATE INDEX ix_claims_face_confirmed ON claims (project_id, added_xid, claim_id) '
        "WHERE kind = 'face_confirmed'"
    ),
    # A1 (lane L-RU): the lock of a favourite or archive action, ``EXISTS (SELECT 1 FROM claims WHERE photo_key =
    # s.photo_key AND kind = 'favourite_set' ...)`` (``automation_runs._live_claim``, the preview and the
    # candidates of a rule); partial, so only the mark claims pay for it. Without it the planner hashes the
    # subquery and reads the whole of ``claims`` once per preview, a cost that grows with every claim
    (
        'CREATE INDEX ix_claims_mark_photo ON claims (photo_key, claim_id) '
        "WHERE kind IN ('favourite_set', 'archived_set')"
    ),
    # CU3 (lane L-CU): large videos, biggest first
    (
        'CREATE INDEX ix_library_videos_size ON library_videos (project_id, size_bytes DESC) '
        'WHERE trashed_at IS NULL'
    ),
    # A1 (lane L-RU): the erasure of a photo (the primary key is the lookup of "acted once")
    'CREATE INDEX ix_automation_runs_photo ON automation_runs (photo_key)',
    # PL1 (lane L-PL): the nearest landmark of a position, ORDER BY point(lon, lat) <-> :position
    'CREATE INDEX ix_geo_points_point ON geo_points USING gist (point(lon, lat))',
    # I2 (lane L-IM): the imports page, newest first (scanned backward), keyset on the four key columns
    (
        'CREATE INDEX ix_library_import_items_recent ON library_import_items '
        '(project_id, imported_at, source_kind, subject_kind, source_ref)'
    ),
    # I1 (lane L-IM): the undo of a batch forgets the items whose last operation it is
    (
        'CREATE INDEX ix_library_import_items_op ON library_import_items (project_id, op_id) '
        'WHERE op_id IS NOT NULL'
    ),
    # PL1 (lane L-PL): the ``point`` place filter and the landmark list, photos by their landmark
    (
        'CREATE INDEX ix_photo_places_point ON photo_places (project_id, point_gers_id) '
        'WHERE point_gers_id IS NOT NULL'
    ),
    # I1 (lane L-IM) reads by the primary key; these two serve the erasure of a photo and of a person
    (
        'CREATE INDEX ix_library_import_items_photo_key ON library_import_items (photo_key) '
        'WHERE photo_key IS NOT NULL'
    ),
    (
        'CREATE INDEX ix_library_import_items_entity_key ON library_import_items (entity_key) '
        'WHERE entity_key IS NOT NULL'
    ),
    # foreign keys that no key leads with (15a section 1, "Indexes"): the cascade of an erased photo, the
    # SET NULL of a deleted job, and the project column of two tables whose primary key is the rule
    (
        'CREATE INDEX ix_library_health_findings_photo_key ON library_health_findings (photo_key) '
        'WHERE photo_key IS NOT NULL'
    ),
    (
        'CREATE INDEX ix_library_health_findings_job_id ON library_health_findings (job_id) '
        'WHERE job_id IS NOT NULL'
    ),
    'CREATE INDEX ix_automation_runs_project_id ON automation_runs (project_id)',
    'CREATE INDEX ix_automation_cursors_project_id ON automation_cursors (project_id)',
)
