"""The objects of revision 0037_library_video (chapter 14, lane B14), written by hand from INTERFACE section 4.

Written out from the interface file, not read from the models or the migration, so a model and a
migration that drift together still fail. ``tests/storage/test_video_schema_offline.py`` compares the models and
the rendered revision with these sets; ``test_schema_matches_plan.py`` and ``test_storage_schema_matches_plan.py``
merge them into the whole-schema comparisons and compare the migrated database.
"""

from __future__ import annotations


TABLES = {
    'video_frames', 'video_object_tracks', 'video_face_tracks', 'video_captions',
    'video_caption_text', 'video_highlights', 'motion_clips',
}  # fmt: skip

# every table is project scoped; none is shared reference data
UNPROTECTED: set[str] = set()

# in the order the migration creates them
CREATION_ORDER = (
    'video_frames', 'video_object_tracks', 'video_face_tracks', 'video_captions',
    'video_caption_text', 'video_highlights', 'motion_clips',
)  # fmt: skip

COLUMNS = {
    'video_frames': (
        'video_frame_key', 'project_id', 'photo_key', 't_s', 'segment_no', 'quality', 'motion',
        'faces', 'has_text', 'still_key',
    ),
    'video_object_tracks': (
        'project_id', 'photo_key', 'track_no', 'class_name', 'start_s', 'end_s', 'best_t_s',
        'best_box', 'score', 'n_frames',
    ),
    'video_face_tracks': (
        'project_id', 'photo_key', 'track_no', 'start_s', 'end_s', 'exemplar_face_key', 'n_faces',
    ),
    'video_captions': (
        'caption_key', 'project_id', 'photo_key', 'source', 'language', 'label', 'vtt_key',
        'cue_count', 'created_at', 'external_ref',
    ),
    'video_caption_text': (
        'caption_key', 'project_id', 'seq', 'start_s', 'end_s', 'text', 'text_fold', 'speaker',
    ),
    'video_highlights': (
        'project_id', 'photo_key', 'start_s', 'end_s', 'score', 'reasons', 'method', 'computed_at',
    ),
    # a Live clip's stream facts, by its still's key (D-F2-1); the twelve fact columns are library_videos' own
    'motion_clips': (
        'project_id', 'photo_key', 'storage_key', 'tracks_reader', 'size_bytes', 'duration_s', 'codec',
        'width', 'height', 'container', 'codec_string', 'audio_codec', 'bit_depth', 'transfer',
        'frame_rate', 'rotation_deg',
    ),
}  # fmt: skip

# columns the revision appends to tables that exist, in the order it adds them
ADDED_COLUMNS = {
    'photos': ('media_kind',),
    'photo_state': ('media_kind', 'trim'),
    'library_videos': (
        'photo_key', 'analysed_at', 'analysis_version', 'poster_t_s', 'storyboard', 'analysed_to_s',
    ),
    'photo_capture': ('content_identifier',),
    'faces': ('video_frame_key', 'track_no'),
    'text_lines': ('video_frame_key',),
    # the prepared copy is keyed by the photo (a video's or a Live still's), not by ``library_videos``
    'video_playables': ('photo_key',),
}  # fmt: skip

# columns revision 0037b (L-VI1b's cut-over) drops again: a video's own id and trash live on its photo, and a claim
# names its media subject by ``photo_key`` alone
DROPPED_COLUMNS_0037B = {
    'library_videos': ('video_id', 'trashed_at'),
    'claims': ('subject_video_key',),
    # 0037 itself re-keys the prepared copies (an unreleased revision edited in place): the old key goes
    'video_playables': ('video_key',),
}  # fmt: skip

# tables whose model lists the columns in another order than the database: ``VideoFactColumns`` is a mixin, and
# SQLAlchemy places a mixin's columns after the class's own (the database keeps the order the revisions made)
MODEL_COLUMN_ORDER_FREE = {'library_videos'}

# what the re-key of ``video_playables`` replaces, written out for the whole-schema merges to subtract
REPLACED_BY_REKEY = {
    'unique': {'uq_video_playables_video_mode'},
    'plain_indexes': {'ix_video_playables_video_key'},
    'foreign_keys': {('video_playables', 'video_key', 'library_videos', 'c')},
}

UNIQUE_CONSTRAINTS = {
    'uq_video_frames_time', 'uq_library_videos_photo', 'uq_video_playables_photo_mode',
}  # fmt: skip
NULLS_NOT_DISTINCT = {'uq_video_captions_track'}

# indexes with a WHERE (the statement each serves is in schema_0037/indexes.py)
PARTIAL_INDEXES = {
    'ix_photo_state_videos', 'ix_faces_video_track', 'ix_text_lines_video_frame_key',
    'ix_faces_video_frame_key', 'ix_text_lines_video_words',
}  # fmt: skip
PLAIN_INDEXES = {
    'ix_video_object_tracks_class', 'ix_video_face_tracks_exemplar', 'uq_video_captions_track',
    'ix_video_highlights_score', 'ix_video_caption_text_words',
    # foreign keys that no key leads with: the project column of the tables keyed by the video
    'ix_video_frames_project_id', 'ix_video_face_tracks_project_id', 'ix_video_captions_project_id',
    'ix_video_caption_text_project_id',
    # the project column of the Live clips' facts and, after the re-key, of the prepared copies
    'ix_motion_clips_project_id', 'ix_video_playables_project_id',
}  # fmt: skip

POLICIES = {(t, f'p_{t}_project') for t in TABLES - UNPROTECTED}

# (table, column, referenced table, ON DELETE) as PostgreSQL stores it: c cascade
FOREIGN_KEYS = {(t, 'project_id', 'projects', 'c') for t in TABLES - UNPROTECTED} | {
    ('video_frames', 'photo_key', 'photos', 'c'),
    ('video_object_tracks', 'photo_key', 'photos', 'c'),
    ('video_face_tracks', 'photo_key', 'photos', 'c'),
    ('video_face_tracks', 'exemplar_face_key', 'faces', 'c'),
    ('video_captions', 'photo_key', 'photos', 'c'),
    ('video_caption_text', 'caption_key', 'video_captions', 'c'),
    ('video_highlights', 'photo_key', 'photos', 'c'),
    ('library_videos', 'photo_key', 'photos', 'c'),
    ('motion_clips', 'photo_key', 'photos', 'c'),
    ('video_playables', 'photo_key', 'photos', 'c'),
    ('faces', 'video_frame_key', 'video_frames', 'c'),
    ('text_lines', 'video_frame_key', 'video_frames', 'c'),
}  # fmt: skip

NAMED_CHECKS = {
    'ck_photos_media_kind', 'ck_photo_state_media_kind', 'ck_faces_track_needs_frame',
    'ck_video_captions_source', 'ck_video_object_tracks_best_box',
    # the closed lists the revision swaps (a later revision alters them again)
    'ck_analysers_kind', 'ck_embedding_spaces_target', 'ck_video_playables_mode',
    'ck_photo_files_role', 'ck_orphan_files_role', 'ck_queue_controls_queue',
    'ck_motion_clips_transfer', 'ck_motion_clips_rotation_deg',
}  # fmt: skip

# (table, check name) -> the whole closed list after 0037, written out: the models' constants must equal it
CLOSED_LISTS = {
    ('analysers', 'ck_analysers_kind'): (
        'detector', 'open_vocab', 'region_stage', 'text_reader', 'vlm', 'classifier', 'probe',
        'score', 'projection', 'capture_parser', 'encoder', 'face_detector', 'assist',
        'raw_label_clustering', 'import', 'renditions', 'face_grouping', 'geocoder', 'events',
        'memories', 'exclusion_sweep', 'text_vote', 'meanings', 'signals', 'face_drawn',
        'face_region_import', 'video_analysis', 'video_tracks', 'video_captions',
        'video_highlight', 'video_objects', 'video_transcript',
    ),
    ('embedding_spaces', 'ck_embedding_spaces_target'): (
        'item', 'box', 'frame', 'item_text', 'face', 'video_frame',
    ),
    ('video_playables', 'ck_video_playables_mode'): (
        'remux', 'transcode', 'preview', 'clip', 'analysis',
    ),
    ('photo_files', 'ck_photo_files_role'): (
        'motion', 'edited', 'recipe', 'raw', 'sidecar', 'subtitle',
    ),
    ('orphan_files', 'ck_orphan_files_role'): (
        'motion', 'edited', 'recipe', 'raw', 'sidecar', 'subtitle',
    ),
    ('queue_controls', 'ck_queue_controls_queue'): (
        'jobs', 'interactive', 'periodic', 'arbiter', 'open_vocab', 'autolabel', 'assist_loop',
        'gpu_train', 'gpu_export', 'gpu_eval', 'cluster', 'library', 'media_remux',
        'media_transcode', 'media_render', 'gpu_probe', 'backup', 'media_analyse',
    ),
}  # fmt: skip

# the closed lists as 0031 and the revisions before it left them (the downgrade restores them)
PREVIOUS_LISTS = {
    ('analysers', 'ck_analysers_kind'): CLOSED_LISTS['analysers', 'ck_analysers_kind'][:-6],
    ('embedding_spaces', 'ck_embedding_spaces_target'): CLOSED_LISTS[
        'embedding_spaces', 'ck_embedding_spaces_target'
    ][:-1],
    ('video_playables', 'ck_video_playables_mode'): ('remux', 'transcode'),
    ('photo_files', 'ck_photo_files_role'): CLOSED_LISTS['photo_files', 'ck_photo_files_role'][:-1],
    ('orphan_files', 'ck_orphan_files_role'): CLOSED_LISTS['orphan_files', 'ck_orphan_files_role'][
        :-1
    ],
    ('queue_controls', 'ck_queue_controls_queue'): CLOSED_LISTS[
        'queue_controls', 'ck_queue_controls_queue'
    ][:-1],
}

# closed lists written beside a new column or inside a new table: (table, check name) -> the values
COLUMN_CHECKS = {
    ('photos', 'ck_photos_media_kind'): ('photo', 'video'),
    ('photo_state', 'ck_photo_state_media_kind'): ('photo', 'video'),
}
TABLE_CHECKS = {('video_captions', 'ck_video_captions_source'): ('embedded', 'sidecar', 'speech')}
# a box is four numbers; checked by its cardinality, not by a list of words
BOX_CHECKS = {
    ('video_object_tracks', 'ck_video_object_tracks_best_box'): 'cardinality(best_box) = 4'
}

# the claim kinds the revision adds to the catalogue
CLAIM_KINDS = ('video_trim',)
