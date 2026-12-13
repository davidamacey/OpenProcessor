"""The frozen literals and statements of revision 0080 (the revision file only calls :mod:`apply`).

The names are written out here and never imported from the live code, whose values may change again: a released
revision must keep doing what it did. What is added (plan 14, ``docs/design/v080_rust/14_tracker_reid_plan.md``
section 4.8):

* ``video_object_tracks.track_key``: the integer key of one object track of one video. A vector table is keyed by one
  ``bigint`` ``subject_key`` (``src/db/vector_ddl.py``), and a track is named by ``(photo_key, track_no)``; the key
  lets a track's vector live in the one table shape every space has, and lets a search hit name its track.
  ``GENERATED ALWAYS AS IDENTITY`` so no writer sets it, and a track written again (``ON CONFLICT DO UPDATE``) keeps it;
* ``uq_video_object_tracks_key``: the unique index a vector row is joined to its track by;
* the ``video_track`` target of the embedding registry (``embedding_spaces.target``'s closed list).
"""

from __future__ import annotations

from typing import Final

from src.db.migrations.schema_0051.changes import swap_check


#: ``embedding_spaces.target`` as 0037 left it, and with the video-track target.
SPACE_TARGETS_BEFORE: Final = ('item', 'box', 'frame', 'item_text', 'face', 'video_frame')
SPACE_TARGETS_AFTER: Final = (*SPACE_TARGETS_BEFORE, 'video_track')

#: A ``GENERATED ... AS IDENTITY`` column is a volatile default, so PostgreSQL 18 rewrites the table once to fill it
#: (https://www.postgresql.org/docs/18/sql-altertable.html, "Notes"). The table holds one row per object track of the
#: library's videos, not one per frame, and ``lock_timeout`` bounds the wait for its lock.
ADD_COLUMN: Final = 'ALTER TABLE video_object_tracks ADD COLUMN IF NOT EXISTS track_key bigint GENERATED ALWAYS AS IDENTITY'
CREATE_INDEX: Final = 'CREATE UNIQUE INDEX IF NOT EXISTS uq_video_object_tracks_key ON video_object_tracks (track_key)'
DROP_INDEX: Final = 'DROP INDEX IF EXISTS uq_video_object_tracks_key'
DROP_COLUMN: Final = 'ALTER TABLE video_object_tracks DROP COLUMN IF EXISTS track_key'

#: The new list is added ``NOT VALID`` and validated (it holds for every row at once).
WIDEN_TARGETS: Final = swap_check('embedding_spaces', 'target', 'target', SPACE_TARGETS_AFTER)
#: A vector space of the new target is not deleted by a downgrade (its table holds the vectors): the old list comes
#: back ``NOT VALID``, which holds for every row written since.
NARROW_TARGETS: Final = swap_check(
    'embedding_spaces', 'target', 'target', SPACE_TARGETS_BEFORE, validate=False
)
LOCK_TIMEOUT: Final = '60s'
"""The longest the revision waits for a lock: ``db-migrate`` runs while the previous API and workers still serve."""
