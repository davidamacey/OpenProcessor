"""The objects of revision 0041_motion_clips (lane F2a), written by hand from D-F2-1.

Written out, not read from the models or the migration, so a model and a migration that drift together still
fail. ``tests/storage/test_motion_clips_schema_offline.py`` compares the models and the rendered revision with
these sets; ``test_schema_matches_plan.py`` and ``test_storage_schema_matches_plan.py`` merge them into the
whole-schema comparisons and compare the migrated database.
"""

from __future__ import annotations


TABLES = {'motion_clips'}

# a Live clip's stream facts, by its still's key; the twelve fact columns are library_videos' own
COLUMNS = {
    'motion_clips': (
        'project_id', 'photo_key', 'storage_key', 'tracks_reader', 'size_bytes', 'duration_s', 'codec',
        'width', 'height', 'container', 'codec_string', 'audio_codec', 'bit_depth', 'transfer',
        'frame_rate', 'rotation_deg',
    ),
}  # fmt: skip

# the prepared copy is keyed by the photo (a video's or a Live still's), not by ``library_videos``: the new
# column is the table's last, the old key is dropped
ADDED_COLUMNS = {'video_playables': ('photo_key',)}
DROPPED_COLUMNS = {'video_playables': ('video_key',)}

# what the re-key replaces, written out for the whole-schema merges to subtract
REPLACED_BY_REKEY = {
    'unique': {'uq_video_playables_video_mode'},
    'plain_indexes': {'ix_video_playables_video_key'},
    'foreign_keys': {('video_playables', 'video_key', 'library_videos', 'c')},
}

UNIQUE_CONSTRAINTS = {'uq_video_playables_photo_mode'}

# a deleted project removes its rows by the project column: the unique key of the copies no longer leads with it
PLAIN_INDEXES = {'ix_motion_clips_project_id', 'ix_video_playables_project_id'}

NAMED_CHECKS = {'ck_motion_clips_transfer', 'ck_motion_clips_rotation_deg'}

POLICIES = {('motion_clips', 'p_motion_clips_project')}

# (table, column, referenced table, ON DELETE) as PostgreSQL stores it: c cascade
FOREIGN_KEYS = {
    ('motion_clips', 'project_id', 'projects', 'c'),
    ('motion_clips', 'photo_key', 'photos', 'c'),
    ('video_playables', 'photo_key', 'photos', 'c'),
}
