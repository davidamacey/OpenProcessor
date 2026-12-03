"""What revision 0041 changes in ``video_playables``: a prepared copy belongs to a photo, not to a ``library_videos`` row.

A copy is of a video (its photo) or of a Live still's clip (``motion_clips``, which has no ``library_videos`` row),
so the key is ``photo_key``. An install holds copies keyed by ``video_key``; each is mapped through
``library_videos`` to its photo (``library_videos.photo_key`` is ``NOT NULL`` and unique since 0037, so the
mapping is one to one and the new unique key cannot collide). The steps follow PostgreSQL 18 ALTER TABLE: the
column is added nullable, filled, then made ``NOT NULL``; ``DROP COLUMN`` drops the indexes and table constraints
that involve the column (the old unique key, the foreign key and ``ix_video_playables_video_key``).
"""

from __future__ import annotations


PLAYABLE_REKEY: tuple[str, ...] = (
    'ALTER TABLE video_playables ADD COLUMN photo_key bigint',
    (
        'UPDATE video_playables p SET photo_key = v.photo_key '
        'FROM library_videos v WHERE v.video_key = p.video_key'
    ),
    'ALTER TABLE video_playables ALTER COLUMN photo_key SET NOT NULL',
    (
        'ALTER TABLE video_playables ADD CONSTRAINT fk_video_playables_photo_key_photos '
        'FOREIGN KEY (photo_key) REFERENCES photos(photo_key) ON DELETE CASCADE'
    ),
    'ALTER TABLE video_playables ADD CONSTRAINT uq_video_playables_photo_mode UNIQUE (photo_key, mode)',
    'ALTER TABLE video_playables DROP COLUMN video_key',
)

# a deleted project removes its rows by the project column: the unique key of the copies no longer leads with it
# and the primary key of the clips' facts is the still's
FOREIGN_KEY_INDEXES: tuple[str, ...] = (
    'CREATE INDEX ix_video_playables_project_id ON video_playables (project_id)',
    'CREATE INDEX ix_motion_clips_project_id ON motion_clips (project_id)',
)

# the copies of a Live clip have no video row to go back to and go first; the old keys are as 0019 made them
DOWN_PLAYABLE_REKEY: tuple[str, ...] = (
    (
        'DELETE FROM video_playables p WHERE NOT EXISTS '
        '(SELECT 1 FROM library_videos v WHERE v.photo_key = p.photo_key)'
    ),
    'DROP INDEX ix_video_playables_project_id',
    'ALTER TABLE video_playables ADD COLUMN video_key bigint',
    (
        'UPDATE video_playables p SET video_key = v.video_key '
        'FROM library_videos v WHERE v.photo_key = p.photo_key'
    ),
    'ALTER TABLE video_playables ALTER COLUMN video_key SET NOT NULL',
    (
        'ALTER TABLE video_playables ADD CONSTRAINT fk_video_playables_video_key_library_videos '
        'FOREIGN KEY (video_key) REFERENCES library_videos(video_key) ON DELETE CASCADE'
    ),
    (
        'ALTER TABLE video_playables ADD CONSTRAINT uq_video_playables_video_mode '
        'UNIQUE (project_id, video_key, mode)'
    ),
    'CREATE INDEX ix_video_playables_video_key ON video_playables (video_key)',
    'ALTER TABLE video_playables DROP COLUMN photo_key',
)
