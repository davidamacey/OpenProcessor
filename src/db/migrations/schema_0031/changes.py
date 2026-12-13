"""What revision 0031 changes in tables that exist: columns, their checks, the faces' detection, the wider lists.

The config kinds and the stack reasons are the lists v0.7.0 shipped, frozen here (a released revision never reads a
list later code widens; later revisions widen them); the pause reasons and the photo projections are in ``values.py``, frozen the same way; the ``*_0020``
and ``*_0026`` lists are what the revisions before left, for the downgrade. Every added column with a
default has a constant default, so PostgreSQL changes the catalogue and rewrites no table (PostgreSQL 18
ALTER TABLE, "ADD COLUMN"). ``added_xid`` (the rules' cursor walk, PostgreSQL 18, 9.27.5 "Transaction ID and
Snapshot Information Functions") is added the same way with the constant ``'1'``, which every existing row reads
(their transactions ended long ago, so a rule walks them first); the volatile ``pg_current_xact_id()`` is set as
the default afterwards, which changes the catalogue only and applies to rows inserted from then on.
"""

from __future__ import annotations

from src.db.migrations.schema_0010.ddl import closed_set
from src.db.migrations.schema_0020.changes import ANALYSER_KINDS_0020, swap_check
from src.db.migrations.schema_0026.changes import CONFIG_KINDS_0026
from src.db.migrations.schema_0031.values import PAUSE_REASONS, PHOTO_PROJECTIONS


# the list 0031 itself sets; 0037 widens the model's with the video kinds, so it is not the model's
ANALYSER_KINDS_0031 = (*ANALYSER_KINDS_0020, 'face_drawn', 'face_region_import')
# the list v0.7.0 shipped, frozen here: a released revision never reads a list later code widens
CONFIG_KINDS_0031 = (
    'prompt_pack', 'region_profile', 'open_vocab_set', 'ingest_profile', 'vlm_endpoint',
    'serving_profile', 'cluster_profile', 'assist_loop_preset', 'near_dup_profile', 'culling_profile',
    'memories_profile', 'meaning_set', 'memories_ranking', 'library_automation',
)  # fmt: skip
# the list v0.7.0 shipped, frozen here: a released revision never reads a list later code widens
STACK_REASONS_0031 = ('near_copy', 'edited_copy')
# the claim kinds 0031 adds; the downgrade removes their catalogue rows
NEW_CLAIM_KINDS = ('person_pinned_set',)

COLUMN_STATEMENTS: tuple[str, ...] = (
    'ALTER TABLE person_details ADD COLUMN pinned_at timestamptz NULL',
    (
        'ALTER TABLE erased_originals ADD COLUMN source_key text NULL, '
        'ADD COLUMN quarantine_key text NULL, ADD COLUMN quarantined_at timestamptz NULL'
    ),
    'ALTER TABLE photo_signals ADD COLUMN colours smallint[] NULL',
    'ALTER TABLE photos ADD COLUMN checked_at timestamptz NULL',
    "ALTER TABLE photos ADD COLUMN added_xid xid8 NOT NULL DEFAULT '1'",
    'ALTER TABLE photos ALTER COLUMN added_xid SET DEFAULT pg_current_xact_id()',
    "ALTER TABLE claims ADD COLUMN added_xid xid8 NOT NULL DEFAULT '1'",
    'ALTER TABLE claims ALTER COLUMN added_xid SET DEFAULT pg_current_xact_id()',
    'ALTER TABLE photo_capture ADD COLUMN projection text NULL',
    (
        'ALTER TABLE photo_capture ADD CONSTRAINT ck_photo_capture_projection '
        f'CHECK (projection IS NULL OR {closed_set("projection", PHOTO_PROJECTIONS)})'
    ),
    "ALTER TABLE near_dup_groups ADD COLUMN reason text NOT NULL DEFAULT 'near_copy'",
    (
        'ALTER TABLE near_dup_groups ADD CONSTRAINT ck_near_dup_groups_reason '
        f'CHECK ({closed_set("reason", STACK_REASONS_0031)})'
    ),
    'ALTER TABLE photo_places ADD COLUMN point_gers_id uuid NULL',
)

# A face a person drew or a file named has no detection: both columns may be empty, together. A NULL passes
# a CHECK, so the checks alone would not allow it: the NOT NULL goes.
FACE_STATEMENTS: tuple[str, ...] = (
    'ALTER TABLE faces ALTER COLUMN landmarks DROP NOT NULL, ALTER COLUMN det_score DROP NOT NULL',
    'ALTER TABLE faces DROP CONSTRAINT ck_faces_landmarks',
    (
        'ALTER TABLE faces ADD CONSTRAINT ck_faces_landmarks '
        'CHECK (landmarks IS NULL OR cardinality(landmarks) = 10)'
    ),
    (
        'ALTER TABLE faces ADD CONSTRAINT ck_faces_detection_pair '
        'CHECK ((landmarks IS NULL) = (det_score IS NULL))'
    ),
)

FACES_WITHOUT_DETECTION_SENTENCE = (
    'cannot downgrade 0031_library_completeness: faces drawn or imported without a detection exist; '
    'remove them (erase the photos or delete the faces) first'
)
_FACES_GUARD = f"""
DO $$
BEGIN
  IF EXISTS (SELECT 1 FROM faces WHERE landmarks IS NULL OR det_score IS NULL) THEN
    RAISE EXCEPTION '{FACES_WITHOUT_DETECTION_SENTENCE}' USING ERRCODE = 'check_violation';
  END IF;
END $$
"""  # nosec B608  fixed module constant

DOWN_FACE_STATEMENTS: tuple[str, ...] = (
    _FACES_GUARD,
    'ALTER TABLE faces DROP CONSTRAINT ck_faces_detection_pair',
    'ALTER TABLE faces DROP CONSTRAINT ck_faces_landmarks',
    'ALTER TABLE faces ADD CONSTRAINT ck_faces_landmarks CHECK (cardinality(landmarks) = 10)',
    'ALTER TABLE faces ALTER COLUMN landmarks SET NOT NULL, ALTER COLUMN det_score SET NOT NULL',
)

# a column drops its checks and its indexes with it; an index on other columns is dropped by name
DOWN_COLUMN_STATEMENTS: tuple[str, ...] = (
    'DROP INDEX ix_face_state_review',
    'DROP INDEX ix_photos_storage_key_c',
    'DROP INDEX ix_photos_uploaded',
    'DROP INDEX ix_library_videos_size',
    'DROP INDEX ix_claims_face_confirmed',
    'DROP INDEX ix_claims_mark_photo',
    'DROP INDEX ix_photo_places_point',
    'ALTER TABLE photo_places DROP COLUMN point_gers_id',
    'ALTER TABLE near_dup_groups DROP COLUMN reason',
    'ALTER TABLE photo_capture DROP COLUMN projection',
    'ALTER TABLE claims DROP COLUMN added_xid',
    'ALTER TABLE photos DROP COLUMN checked_at, DROP COLUMN added_xid',
    'ALTER TABLE photo_signals DROP COLUMN colours',
    (
        'ALTER TABLE erased_originals DROP COLUMN source_key, DROP COLUMN quarantine_key, '
        'DROP COLUMN quarantined_at'
    ),
    'ALTER TABLE person_details DROP COLUMN pinned_at',
)

# the pause reasons 0001 left; ``queue_paused`` is the reason a held queue gives a running job it paused
PAUSE_REASONS_0001 = ('user', 'audit', 'budget', 'project_paused', 'vlm_unavailable')

# (table, constraint name, column, the new list, the previous list)
CLOSED_LISTS: tuple[tuple[str, str, str, tuple[str, ...], tuple[str, ...]], ...] = (
    ('analysers', 'kind', 'kind', ANALYSER_KINDS_0031, ANALYSER_KINDS_0020),
    ('config_documents', 'kind', 'kind', CONFIG_KINDS_0031, CONFIG_KINDS_0026),
    ('jobs', 'pause_reason', 'pause_reason', PAUSE_REASONS, PAUSE_REASONS_0001),
)


def widen_statements() -> tuple[str, ...]:
    return tuple(s for t, n, c, new, _ in CLOSED_LISTS for s in swap_check(t, n, c, new))


def narrow_statements() -> tuple[str, ...]:
    """The old lists come back ``NOT VALID``: an analyser or an automation document of a new value is not
    deleted by a downgrade (analysers are immutable), and a job a held queue paused keeps its reason; the check holds for every row written since
    (PostgreSQL 18, ALTER TABLE, ``ADD CONSTRAINT ... NOT VALID``)."""
    return tuple(
        s for t, n, c, _, old in CLOSED_LISTS for s in swap_check(t, n, c, old, ' NOT VALID')
    )
