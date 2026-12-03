"""What revision 0037 changes in tables that exist: the data step, columns, their checks, the wider lists.

The new closed lists are read from the model constants, so a check and its model cannot differ; the ``*_0019``,
``*_0031`` and ``*_0034`` lists are what the revisions before left, for the downgrade. Every added column with
a default has a constant default, so PostgreSQL changes the catalogue and rewrites no table (PostgreSQL 18
ALTER TABLE, "ADD COLUMN"). The revision only adds: the columns, index, check and claims column the chapter removes are dropped by
``0037b_library_video_cutover``.
"""

from __future__ import annotations

from src.db.migrations.schema_0010.ddl import closed_set
from src.db.migrations.schema_0019.changes import SPACE_TARGETS_0019
from src.db.migrations.schema_0019.tables import FILE_ROLES_0019, PLAYABLE_MODES_0019
from src.db.migrations.schema_0020.changes import swap_check
from src.db.migrations.schema_0031.changes import ANALYSER_KINDS_0031
from src.db.migrations.schema_0034.changes import QUEUE_NAMES_0034
from src.db.models.analysis import ANALYSER_KINDS
from src.db.models.embeddings import SPACE_TARGETS
from src.db.models.gallery import FILE_ROLES
from src.db.models.library import PLAYABLE_MODES
from src.db.models.photos import MEDIA_KINDS


# the claim kinds 0037 adds; the downgrade removes their catalogue rows
NEW_CLAIM_KINDS = ('video_trim',)

CLAIMS_WITH_VIDEO_SUBJECT_SENTENCE = (
    'cannot upgrade to 0037_library_video: % claims name a video (claims.subject_video_key); nothing '
    'writes one, and a claim is never deleted. Look at them before going on'
)
"""The preflight's refusal; the ``%`` is the number of claims found (a ``RAISE`` format)."""

# claims are append-only: a row found stops the revision, it is never deleted
PREFLIGHT = f"""
DO $$
DECLARE
  n bigint;
BEGIN
  SELECT count(*) INTO n FROM claims WHERE subject_video_key IS NOT NULL;
  IF n > 0 THEN
    RAISE EXCEPTION '{CLAIMS_WITH_VIDEO_SUBJECT_SENTENCE}', n USING ERRCODE = 'check_violation';
  END IF;
END $$
"""  # nosec B608  fixed module constant

COUNT_VIDEOS = 'SELECT count(*), count(trashed_at) FROM library_videos'
"""The rows the data step is about to delete and those of them in the trash (read for the log line)."""

# the scan registers every video again as a library item (the first scan after the revision reads a file no
# stored row holds); the cascade empties ``video_playables`` and the embedded ``media_tracks`` and their points
DELETE_VIDEOS = 'DELETE FROM library_videos'

COLUMN_STATEMENTS: tuple[str, ...] = (
    "ALTER TABLE photos ADD COLUMN media_kind text NOT NULL DEFAULT 'photo'",
    (
        'ALTER TABLE photos ADD CONSTRAINT ck_photos_media_kind '
        f'CHECK ({closed_set("media_kind", MEDIA_KINDS)})'
    ),
    (
        "ALTER TABLE photo_state ADD COLUMN media_kind text NOT NULL DEFAULT 'photo', "
        'ADD COLUMN trim jsonb NULL'
    ),
    (
        'ALTER TABLE photo_state ADD CONSTRAINT ck_photo_state_media_kind '
        f'CHECK ({closed_set("media_kind", MEDIA_KINDS)})'
    ),
    # the table was emptied by the data step, so a NOT NULL column with no default is added
    (
        'ALTER TABLE library_videos ADD COLUMN photo_key bigint NOT NULL '
        'CONSTRAINT fk_library_videos_photo_key_photos REFERENCES photos(photo_key) ON DELETE CASCADE, '
        'ADD COLUMN analysed_at timestamptz NULL, ADD COLUMN analysis_version text NULL, '
        'ADD COLUMN poster_t_s real NULL, ADD COLUMN storyboard jsonb NULL, '
        'ADD COLUMN analysed_to_s real NULL'
    ),
    # V2: a photo's video facts by its key
    'ALTER TABLE library_videos ADD CONSTRAINT uq_library_videos_photo UNIQUE (photo_key)',
    'ALTER TABLE photo_capture ADD COLUMN content_identifier text NULL',
)

# these reference ``video_frames``, so they run after the tables are made
FRAME_COLUMN_STATEMENTS: tuple[str, ...] = (
    (
        'ALTER TABLE faces ADD COLUMN video_frame_key bigint NULL '
        'CONSTRAINT fk_faces_video_frame_key_video_frames REFERENCES '
        'video_frames(video_frame_key) ON DELETE CASCADE, '
        'ADD COLUMN track_no integer NULL'
    ),
    # a face is stored before the tracks job runs, so the track number may be empty; once set it needs a frame
    (
        'ALTER TABLE faces ADD CONSTRAINT ck_faces_track_needs_frame '
        'CHECK (track_no IS NULL OR video_frame_key IS NOT NULL)'
    ),
    (
        'ALTER TABLE text_lines ADD COLUMN video_frame_key bigint NULL '
        'CONSTRAINT fk_text_lines_video_frame_key_video_frames REFERENCES '
        'video_frames(video_frame_key) ON DELETE CASCADE'
    ),
)

# a column drops its checks and its indexes with it; an index on other columns is dropped by name
DOWN_FRAME_COLUMN_STATEMENTS: tuple[str, ...] = (
    'ALTER TABLE text_lines DROP COLUMN video_frame_key',
    'ALTER TABLE faces DROP COLUMN video_frame_key, DROP COLUMN track_no',
)
DOWN_COLUMN_STATEMENTS: tuple[str, ...] = (
    'ALTER TABLE photo_capture DROP COLUMN content_identifier',
    (
        'ALTER TABLE library_videos DROP COLUMN photo_key, DROP COLUMN analysed_at, '
        'DROP COLUMN analysis_version, DROP COLUMN poster_t_s, DROP COLUMN storyboard, '
        'DROP COLUMN analysed_to_s'
    ),
    'DROP INDEX ix_photo_state_videos',
    'ALTER TABLE photo_state DROP COLUMN media_kind, DROP COLUMN trim',
    'ALTER TABLE photos DROP COLUMN media_kind',
)

# A prepared copy belongs to a photo: a video's, or a Live still's clip (``motion_clips``). The table is empty
# here (the data step's cascade emptied it), so the new column is ``NOT NULL`` with no default. Dropping
# ``video_key`` drops its unique key and its index with it (PostgreSQL 18 ALTER TABLE, ``DROP COLUMN``).
PLAYABLE_REKEY: tuple[str, ...] = (
    'ALTER TABLE video_playables DROP COLUMN video_key',
    (
        'ALTER TABLE video_playables ADD COLUMN photo_key bigint NOT NULL '
        'CONSTRAINT fk_video_playables_photo_key_photos REFERENCES photos(photo_key) ON DELETE CASCADE'
    ),
    'ALTER TABLE video_playables ADD CONSTRAINT uq_video_playables_photo_mode UNIQUE (photo_key, mode)',
)

# a deleted project removes its rows by the project column: the unique key of the copies no longer leads with it
# and the primary key of the clips' facts is the still's
LIVE_CLIP_INDEXES: tuple[str, ...] = (
    'CREATE INDEX ix_video_playables_project_id ON video_playables (project_id)',
    'CREATE INDEX ix_motion_clips_project_id ON motion_clips (project_id)',
)

# the copies go first (a copy of a Live clip has no ``video_key`` to go back to); the old key is as 0019 made it
DOWN_PLAYABLE_REKEY: tuple[str, ...] = (
    'DELETE FROM video_playables',
    'DROP INDEX ix_video_playables_project_id',
    'ALTER TABLE video_playables DROP COLUMN photo_key',
    (
        'ALTER TABLE video_playables ADD COLUMN video_key bigint NOT NULL '
        'CONSTRAINT fk_video_playables_video_key_library_videos REFERENCES '
        'library_videos(video_key) ON DELETE CASCADE'
    ),
    (
        'ALTER TABLE video_playables ADD CONSTRAINT uq_video_playables_video_mode '
        'UNIQUE (project_id, video_key, mode)'
    ),
    'CREATE INDEX ix_video_playables_video_key ON video_playables (video_key)',
)

QUEUE_NAMES_0037 = (*QUEUE_NAMES_0034, 'media_analyse')
"""``TaskQueues.ALL`` as 0037 saw it (``tests/storage/test_video_schema_offline.py`` compares them)."""

# (table, constraint name, column, the new list, the previous list)
CLOSED_LISTS: tuple[tuple[str, str, str, tuple[str, ...], tuple[str, ...]], ...] = (
    ('analysers', 'kind', 'kind', ANALYSER_KINDS, ANALYSER_KINDS_0031),
    ('embedding_spaces', 'target', 'target', SPACE_TARGETS, SPACE_TARGETS_0019),
    ('video_playables', 'mode', 'mode', PLAYABLE_MODES, PLAYABLE_MODES_0019),
    ('photo_files', 'role', 'role', FILE_ROLES, FILE_ROLES_0019),
    ('orphan_files', 'role', 'role', FILE_ROLES, FILE_ROLES_0019),
    ('queue_controls', 'queue', 'queue', QUEUE_NAMES_0037, QUEUE_NAMES_0034),
)


def widen_statements() -> tuple[str, ...]:
    return tuple(s for t, n, c, new, _ in CLOSED_LISTS for s in swap_check(t, n, c, new))


def narrow_statements() -> tuple[str, ...]:
    """The old lists come back ``NOT VALID``: an analyser (immutable), a vector space, a prepared video version
    or a file of a new value is not deleted by a downgrade; the check holds for every row written since
    (PostgreSQL 18, ALTER TABLE, ``ADD CONSTRAINT ... NOT VALID``)."""
    return tuple(
        s for t, n, c, _, old in CLOSED_LISTS for s in swap_check(t, n, c, old, ' NOT VALID')
    )
