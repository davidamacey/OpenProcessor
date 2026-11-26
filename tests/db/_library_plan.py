"""The objects of revision 0019_library (chapter 4, lane G0a), written by hand from the lane card.

Written out from the card, not read from the models or the migration, so a model and a migration that
drift together still fail. ``test_library_schema_offline.py`` compares the models and the rendered
revision with these sets; ``test_schema_matches_plan.py`` and ``test_storage_schema_matches_plan.py``
merge them into the whole-schema comparisons and compare the migrated database.
"""

from __future__ import annotations


TABLES = {
    'smart_albums', 'library_videos', 'media_tracks', 'media_track_points', 'orphan_files',
    'geo_places', 'sum_timeline', 'photo_search', 'video_playables',
}  # fmt: skip

# shared reference data: no project column, no row-level security
UNPROTECTED = {'geo_places'}

COLUMNS = {
    'smart_albums': (
        'smart_album_key',
        'project_id',
        'smart_album_id',
        'title',
        'kind',
        'rule',
        'rule_version',
        'pinned',
        'revision',
        'created_at',
        'updated_at',
    ),
    'library_videos': (
        'video_key',
        'project_id',
        'video_id',
        'content_key',
        'path',
        'size_bytes',
        'duration_s',
        'codec',
        'width',
        'height',
        'capture',
        'has_track',
        'source_state',
        'scanned_at',
        'start_utc',
        'end_utc',
        'container',
        'codec_string',
        'audio_codec',
        'bit_depth',
        'transfer',
        'frame_rate',
        'rotation_deg',
    ),
    'media_tracks': (
        'track_key',
        'project_id',
        'track_id',
        'source_kind',
        'video_key',
        'file_name',
        'device',
        'start_utc',
        'end_utc',
        'n_points',
        'min_lat',
        'min_lon',
        'max_lat',
        'max_lon',
        'simplified',
        'policy_applied',
        'created_at',
    ),
    'media_track_points': (
        'track_key',
        'project_id',
        'seq',
        't_utc',
        'lat',
        'lon',
        'alt_m',
        'speed_mps',
        'heading_deg',
        't_media_s',
    ),
    'video_playables': (
        'playable_key',
        'project_id',
        'video_key',
        'mode',
        'state',
        'job_id',
        'ready_s',
        'bytes',
        'failure',
        'created_at',
        'updated_at',
        'last_played_at',
    ),
    'orphan_files': (
        'orphan_key',
        'project_id',
        'role',
        'storage_key',
        'size_bytes',
        'source_state',
        'found_at',
    ),
    'geo_places': (
        'geonames_id',
        'name',
        'ascii_name',
        'country_code',
        'admin1_code',
        'admin1_name',
        'admin2_name',
        'lat',
        'lon',
        'population',
        'dataset_version',
    ),
    'sum_timeline': ('project_id', 'bucket', 'vis', 'n'),
    'photo_search': ('photo_key', 'project_id', 'doc'),
}

# columns the revision appends to tables that exist, in the order it adds them
ADDED_COLUMNS = {
    'projects': ('kind', 'reserved'),
    'photo_files': ('recipe',),
    'erasure_jobs': ('pending_files',),
    'photo_capture': (
        'camera_serial', 'software', 'title', 'caption', 'keywords_read', 'gps_speed_mps',
        'gps_direction_ref', 'gps_datum',
    ),
    'sum_deltas': ('bucket', 'vis'),
}  # fmt: skip

VIEWS = {'sum_timeline_now'}

# bigint identity keys that always generate
IDENTITY_KEYS = {
    'smart_albums': 'smart_album_key', 'library_videos': 'video_key', 'media_tracks': 'track_key',
    'orphan_files': 'orphan_key', 'video_playables': 'playable_key',
}  # fmt: skip

UNIQUE_CONSTRAINTS = {
    'uq_smart_albums_smart_album_id', 'uq_library_videos_video_id', 'uq_library_videos_content_key',
    'uq_media_tracks_track_id', 'uq_orphan_files_storage_key', 'uq_video_playables_video_mode',
}  # fmt: skip

# indexes with a WHERE (the query each serves is in schema_0019/indexes.py)
PARTIAL_INDEXES = {
    'ix_photo_state_favourite', 'ix_photo_state_hidden_archived', 'ix_photo_state_trashed',
    'ix_photo_state_location', 'ix_photo_capture_serial', 'ix_claims_entity_fields',
    'ix_photo_provenance_origin', 'ix_photo_files_sha256', 'ix_library_videos_time',
    'ix_video_playables_lru',
}  # fmt: skip
PLAIN_INDEXES = {
    'ix_photo_state_taken', 'ix_photo_state_added', 'ix_geo_places_point', 'ix_photo_places_filter',
    'ix_membership_state_subject', 'ix_entity_edges_subject', 'ix_entity_state_list',
    'ix_label_operations_recent', 'ix_media_tracks_start', 'ix_media_track_points_time',
    'ix_library_videos_recent', 'ix_photo_search_doc', 'ix_media_track_points_project_id',
    'ix_photo_search_project_id', 'ix_media_tracks_video', 'ix_video_playables_video_key',
}  # fmt: skip
# revision 0019c (lane L-A2): the track covering a moment
INDEXES_0019C = {'ix_media_tracks_span'}
# revision 0019d (lane L-A5): an album's photos in the person's order (partial: photo members)
INDEXES_0019D = {'ix_membership_state_position'}
# revision 0019e (lane FX-G5): the Activity count by library kind
INDEXES_0019E = {'ix_label_operations_project_kind'}
# revision 0019f (lane L-V4): the trash lists of videos and tracks (partial: only trashed rows)
INDEXES_0019F = {'ix_library_videos_trashed', 'ix_media_tracks_trashed'}
# revision 0019f: columns appended to existing tables, and the tombstone table it creates
COLUMNS_0019F = {
    'library_videos': ('trashed_at',),
    'media_tracks': ('trashed_at', 'source_sha256'),
}
TABLES_0019F = {'erased_originals'}
# revision 0019l: the track reader that made a video's stored track (a newer reader reads it again)
COLUMNS_0019L = {'library_videos': ('tracks_reader',)}


def later_columns(table: str) -> tuple[str, ...]:
    """The columns later library revisions append to ``table``, in revision order."""
    return (*COLUMNS_0019F.get(table, ()), *COLUMNS_0019L.get(table, ()))


COLUMNS_ERASED_ORIGINALS = {
    'erased_originals': ('project_id', 'content_sha256', 'size_bytes', 'erased_at'),
}
POLICIES_0019F = {('erased_originals', 'p_erased_originals_project')}
FOREIGN_KEYS_0019F = {('erased_originals', 'project_id', 'projects', 'c')}
# the first four are built CONCURRENTLY in their own autocommit blocks, before the revision's transaction
CONCURRENT_INDEXES = (
    'ix_claims_entity_fields',
    'ix_photo_provenance_origin',
    'ix_photo_files_sha256',
    'ix_label_operations_recent',
)
# a project-leading index above makes the single-column foreign-key index of the same table redundant
DROPPED_INDEXES = {
    'ix_photo_state_project_id', 'ix_entity_edges_project_id', 'ix_membership_state_project_id',
    'ix_entity_state_project_id',
}  # fmt: skip

POLICIES = {(t, f'p_{t}_project') for t in TABLES - UNPROTECTED}
FOREIGN_KEYS = {(t, 'project_id', 'projects', 'c') for t in TABLES - UNPROTECTED} | {
    ('media_tracks', 'video_key', 'library_videos', 'c'),
    ('media_track_points', 'track_key', 'media_tracks', 'c'),
    ('video_playables', 'video_key', 'library_videos', 'c'),
    ('photo_search', 'photo_key', 'photos', 'c'),
}
NAMED_CHECKS = {
    'ck_projects_kind', 'ck_smart_albums_kind', 'ck_library_videos_source_state',
    'ck_media_tracks_source_kind', 'ck_media_tracks_policy_applied', 'ck_orphan_files_role',
    'ck_orphan_files_source_state', 'ck_library_videos_transfer', 'ck_library_videos_rotation_deg',
    'ck_video_playables_mode', 'ck_video_playables_state', 'ck_video_playables_failure',
}  # fmt: skip

# (table, check name, the whole closed list after 0019), written out: the models' constants must equal it
CLOSED_LISTS = {
    ('analysers', 'ck_analysers_kind'): (
        'detector', 'open_vocab', 'region_stage', 'text_reader', 'vlm', 'classifier', 'probe',
        'score', 'projection', 'capture_parser', 'encoder', 'face_detector', 'assist',
        'raw_label_clustering', 'import', 'renditions', 'face_grouping', 'geocoder',
    ),
    ('privacy_purges', 'ck_privacy_purges_kind'): (
        'faces', 'ocr', 'photos', 'person', 'project', 'identity_text',
    ),
    ('erasure_jobs', 'ck_erasure_jobs_subject_kind'): (
        'photo', 'person', 'project', 'identity_text',
    ),
    ('embedding_spaces', 'ck_embedding_spaces_target'): (
        'item', 'box', 'frame', 'item_text', 'face',
    ),
    ('projects', 'ck_projects_kind'): ('workspace', 'library'),
}  # fmt: skip

# closed lists written inside a CREATE TABLE (owner request of 22 November: the video objects), written out:
# (table, check name) -> the values; the models' constants must equal them
TABLE_CHECKS = {
    ('library_videos', 'ck_library_videos_transfer'): ('sdr', 'hlg', 'pq'),
    ('library_videos', 'ck_library_videos_rotation_deg'): (0, 90, 180, 270),
    ('video_playables', 'ck_video_playables_mode'): ('remux', 'transcode'),
    ('video_playables', 'ck_video_playables_state'): ('preparing', 'ready', 'failed'),
    ('video_playables', 'ck_video_playables_failure'): (
        'source_unreadable', 'unsupported_input', 'out_of_space', 'timeout', 'encoder_unavailable',
        'cancelled', 'job_lost', 'store_unavailable',
    ),
}  # fmt: skip
