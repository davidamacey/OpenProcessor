"""What revision 0037b drops once nothing reads it: a video's own id and trash, a claim's video subject.

A video is a ``photos`` row (revision ``0037_library_video``), so its wire id is the photo's ``image_id`` and its
trash is ``photo_state.trashed_at``; a claim about a video is a claim about its photo. The statements run in one
transaction (the table locks of ``DROP COLUMN`` and ``DROP INDEX`` are held to the commit), so no claim is
written while ``uq_claims_op_subject``, which the idempotency of every claim write rests on, is missing.

PostgreSQL drops an index that names a dropped column (PostgreSQL 18, ALTER TABLE, "DROP COLUMN"), so the unique
index is dropped by name first and made again without the column; ``ix_library_videos_size`` loses its predicate
for the same reason, and trash is read from ``photo_state``. The downgrade adds the columns back empty: every
video comes back untrashed with a new ``video_id``, and a claim with a video subject is never restored (there
was none: the upgrade refuses while one exists).
"""

from __future__ import annotations


REFUSAL = (
    'cannot upgrade to 0037b_library_video_cutover: % claims name a video (claims.subject_video_key); a claim '
    'is never deleted. Look at them before going on'
)
"""The preflight's refusal; the ``%`` is the number of claims found (a ``RAISE`` format)."""

# a claim is append-only: a row found stops the revision, it is never deleted
PREFLIGHT = f"""
DO $$
DECLARE
  n bigint;
BEGIN
  SELECT count(*) INTO n FROM claims WHERE subject_video_key IS NOT NULL;
  IF n > 0 THEN
    RAISE EXCEPTION '{REFUSAL}', n USING ERRCODE = 'check_violation';
  END IF;
END $$
"""  # nosec B608  fixed module constant

OP_SUBJECT_COLUMNS = (
    'op_id, kind, photo_key, subject_crop_id, subject_box_id, subject_face_id, subject_pair_id, '
    'subject_entity_key'
)
"""The columns of ``uq_claims_op_subject`` after the cut-over: the same list without ``subject_video_key``."""
OP_SUBJECT_TAIL = "NULLS NOT DISTINCT WHERE op_id IS NOT NULL AND kind <> 'withdraw'"

UP: tuple[str, ...] = (
    PREFLIGHT,
    'ALTER TABLE claims DROP CONSTRAINT ck_claims_media_subject',
    'DROP INDEX uq_claims_op_subject',
    'ALTER TABLE claims DROP COLUMN subject_video_key',
    (
        'ALTER TABLE claims ADD CONSTRAINT ck_claims_media_subject '
        "CHECK (subject_kind <> 'media' OR photo_key IS NOT NULL)"
    ),
    f'CREATE UNIQUE INDEX uq_claims_op_subject ON claims ({OP_SUBJECT_COLUMNS}) {OP_SUBJECT_TAIL}',
    'DROP INDEX ix_library_videos_size',
    'DROP INDEX ix_library_videos_trashed',
    'ALTER TABLE library_videos DROP CONSTRAINT uq_library_videos_video_id',
    'ALTER TABLE library_videos DROP COLUMN video_id, DROP COLUMN trashed_at',
    # CU3 (chapter 9) and V13 (chapter 14): large videos, biggest first; a video's trash is its photo's
    'CREATE INDEX ix_library_videos_size ON library_videos (project_id, size_bytes DESC)',
)

DOWN: tuple[str, ...] = (
    'DROP INDEX ix_library_videos_size',
    (
        'ALTER TABLE library_videos ADD COLUMN video_id uuid NOT NULL DEFAULT uuidv7(), '
        'ADD COLUMN trashed_at timestamptz NULL'
    ),
    'ALTER TABLE library_videos ADD CONSTRAINT uq_library_videos_video_id UNIQUE (project_id, video_id)',
    (
        'CREATE INDEX ix_library_videos_trashed ON library_videos '
        '(project_id, trashed_at DESC, video_key DESC) WHERE trashed_at IS NOT NULL'
    ),
    (
        'CREATE INDEX ix_library_videos_size ON library_videos (project_id, size_bytes DESC) '
        'WHERE trashed_at IS NULL'
    ),
    'ALTER TABLE claims DROP CONSTRAINT ck_claims_media_subject',
    'DROP INDEX uq_claims_op_subject',
    'ALTER TABLE claims ADD COLUMN subject_video_key bigint NULL',
    (
        'ALTER TABLE claims ADD CONSTRAINT ck_claims_media_subject CHECK '
        "(subject_kind <> 'media' OR (photo_key IS NULL) <> (subject_video_key IS NULL))"
    ),
    (
        'CREATE UNIQUE INDEX uq_claims_op_subject ON claims (op_id, kind, photo_key, subject_crop_id, '
        'subject_box_id, subject_face_id, subject_pair_id, subject_video_key, subject_entity_key) '
        f'{OP_SUBJECT_TAIL}'
    ),
)
