"""The objects of revisions 0081_plate_lookalike_keys and 0082_privacy_and_video_reads (plan 15), written by hand.

Written out, not read from the models or the migrations, so a model and a migration that drift together still fail.
``tests/storage/test_privacy_reads_offline.py`` compares the revisions and the models with these sets;
``_storage_plan.py`` and the whole-schema tests merge them into the comparisons of the migrated database (pending the
wave run).
"""

from __future__ import annotations


TABLES = {
    'still_box_texts',
    'following_alerts',
    'following_alert_sightings',
    'following_known',
    'outbound_copies',
}
UNPROTECTED: set[str] = set()

# the table 0082 renames (its name before, and at the head) and the column it renames in place
RENAMED_TABLE = ('plate_text_policies', 'privacy_policies')
RENAMED_COLUMN = ('privacy_policies', 'mode', 'plate_mode')
ACTION_COLUMNS = (
    'face_in_app', 'face_shares', 'face_exports', 'plate_in_app', 'plate_shares', 'plate_exports',
)  # fmt: skip

COLUMNS = {
    'still_box_texts': (
        'still_box_key', 'reader', 'project_id', 'analyser_id', 'text', 'text_raw', 'confidence',
        'conf_char_min', 'tier', 'read_at',
    ),
    'following_alerts': (
        'alert_key', 'alert_id', 'project_id', 'identity_kind', 'cover_still_box_key', 'first_utc',
        'last_utc', 'span_s', 'path_m', 'n_sightings', 'n_episodes', 'n_places', 'n_turns',
        'rule_digest', 'state', 'reviewed_at', 'reviewed_by_user_key', 'detected_at', 'updated_at',
    ),
    'following_alert_sightings': ('alert_key', 'photo_key', 'track_no', 'project_id'),
    'following_known': ('project_id', 'text_fold', 'added_at', 'added_by_user_key'),
    'outbound_copies': (
        'copy_key', 'copy_id', 'project_id', 'photo_key', 'part', 'privacy_revision', 'styles',
        'box_digest', 'recipe', 'ledger_stamp', 'state', 'reason', 'method', 'fallback', 'bytes',
        'job_id', 'made_at', 'used_at', 'created_at',
    ),
}  # fmt: skip

# appended after 0079 (video_still_boxes, video_object_tracks) and renamed in place (privacy_policies)
ADDED_COLUMNS = {
    'video_still_boxes': (
        'parent_still_box_key', 'text', 'text_fold', 'text_tier', 'text_choice', 'text_disagreement',
        'text_reader', 'text_conf_char_min', 'text_key', 'text_del_keys',
    ),
    'video_object_tracks': (
        'start_utc', 'end_utc', 'start_lat', 'start_lon', 'end_lat', 'end_lon', 'best_lat',
        'best_lon', 'path_m', 'sample_boxes', 'best_still_box_key',
    ),
    'privacy_policies': ACTION_COLUMNS,
}  # fmt: skip

UNIQUE_CONSTRAINTS = {
    'uq_following_alerts_alert_id',
    'uq_following_alert_sightings_track',
    'uq_outbound_copies_copy_id',
    'uq_outbound_copies_key',
}
PARTIAL_INDEXES = {
    'ix_box_state_text_key',
    'ix_video_still_boxes_parent',
    'ix_video_still_boxes_text',
    'ix_video_still_boxes_key',
    'ix_video_still_boxes_key_trgm',
    'ix_video_still_boxes_del_keys',
    'ix_video_object_tracks_seen',
    'ix_video_object_tracks_place',
    'ix_video_object_tracks_best',
    'ix_analysis_ledger_video_done',
    'ix_following_alerts_open',
    'ix_following_alerts_text',
    'ix_following_alerts_cover_still_box_key',
}
PLAIN_INDEXES = {
    'ix_still_box_texts_project_id',
    'ix_still_box_texts_read',
    'ix_following_alerts_recent',
    'ix_following_alert_sightings_track',
    'ix_outbound_copies_revision',
    'ix_outbound_copies_used',
    'ix_outbound_copies_photo_key',
}
POLICIES = {
    ('still_box_texts', 'p_still_box_texts_project'),
    ('following_alerts', 'p_following_alerts_project'),
    ('following_alert_sightings', 'p_following_alert_sightings_project'),
    ('following_known', 'p_following_known_project'),
    ('outbound_copies', 'p_outbound_copies_project'),
}

# (table, column, referenced table, ON DELETE) as PostgreSQL stores it: c cascade, n set null, a no action
FOREIGN_KEYS = {
    ('still_box_texts', 'still_box_key', 'video_still_boxes', 'c'),
    ('still_box_texts', 'project_id', 'projects', 'c'),
    ('still_box_texts', 'analyser_id', 'analysers', 'a'),
    ('video_still_boxes', 'parent_still_box_key', 'video_still_boxes', 'c'),
    ('video_object_tracks', 'best_still_box_key', 'video_still_boxes', 'n'),
    ('following_alerts', 'project_id', 'projects', 'c'),
    ('following_alerts', 'cover_still_box_key', 'video_still_boxes', 'n'),
    ('following_alerts', 'reviewed_by_user_key', 'users', 'a'),
    ('following_alert_sightings', 'alert_key', 'following_alerts', 'c'),
    ('following_alert_sightings', 'project_id', 'projects', 'c'),
    ('following_alert_sightings', 'photo_key', 'video_object_tracks', 'c'),
    ('following_known', 'project_id', 'projects', 'c'),
    ('following_known', 'added_by_user_key', 'users', 'a'),
    ('outbound_copies', 'project_id', 'projects', 'c'),
    ('outbound_copies', 'photo_key', 'photos', 'c'),
}

NAMED_CHECKS = {
    'ck_video_still_boxes_source',
    'ck_video_still_boxes_parent',
    'ck_video_still_boxes_text_owner',
    'ck_video_still_boxes_text_pair',
    'ck_video_still_boxes_text_tier',
    'ck_video_object_tracks_start_position',
    'ck_video_object_tracks_end_position',
    'ck_video_object_tracks_best_position',
    'ck_video_object_tracks_path_m',
    'ck_video_object_tracks_sample_boxes',
    'ck_privacy_policies_plate_mode',
    *(f'ck_privacy_policies_{c}' for c in ACTION_COLUMNS),
    'ck_still_box_texts_reader',
    'ck_still_box_texts_tier',
    'ck_following_alerts_identity_kind',
    'ck_following_alerts_state',
    'ck_following_alerts_span',
    'ck_following_alerts_counts',
    'ck_outbound_copies_part',
    'ck_outbound_copies_state',
    'ck_outbound_copies_method',
    'ck_outbound_copies_fallback',
    'ck_outbound_copies_styles',
    'ck_outbound_copies_box_digest',
    'ck_outbound_copies_ledger_stamp',
    'ck_outbound_copies_reason',
}

SOURCES = ('object', 'pose', 'open_vocab', 'region')
READERS = ('ocr', 'line_reader')
IDENTITY_KINDS = ('text', 'look')
ALERT_STATES = ('open', 'dismissed')
COPY_PARTS = ('pictures', 'video')
COPY_STATES = ('pending', 'ready', 'failed')
COPY_METHODS = ('picture', 'copy', 'segments', 'full')
BURN_FALLBACKS = (
    'codec_not_h264', 'profile_unsupported', 'interlaced', 'variable_frame_rate', 'rotated',
    'edit_list', 'parameter_change', 'open_gop', 'dirty_majority', 'join_check_failed',
)  # fmt: skip
COPY_STYLES = (
    'face=show;plate=show', 'face=show;plate=blur', 'face=show;plate=hide',
    'face=blur;plate=show', 'face=blur;plate=blur', 'face=blur;plate=hide',
    'face=hide;plate=show', 'face=hide;plate=blur', 'face=hide;plate=hide',
)  # fmt: skip
NEW_ANALYSER_KINDS = ('video_track_places', 'video_object_reads')
