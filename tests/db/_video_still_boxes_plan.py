"""The objects of revision 0079_video_still_boxes (plan 13, card VC7), written by hand.

Written out, not read from the models or the migration, so a model and a migration that drift together still fail.
``tests/storage/test_video_still_boxes_offline.py`` compares the revision and the models with these sets;
``_storage_plan.py`` and the whole-schema tests merge them into the comparisons of the migrated database (pending the
wave).
"""

from __future__ import annotations


TABLES = {'video_still_boxes'}
UNPROTECTED: set[str] = set()

COLUMNS = {
    'video_still_boxes': (
        'still_box_key', 'project_id', 'photo_key', 'video_frame_key', 'source', 'ordinal',
        'track_no', 'class_name', 'analyser_id', 'box', 'score', 'keypoints', 'mask_polygon',
    ),
}  # fmt: skip

# a still's hash, a still box's track and a copy's still time, appended after 0078
ADDED_COLUMNS = {
    'video_frames': ('still_sha256',),
    'detections': ('track_no',),
    'photo_provenance': ('origin_t_s',),
}

UNIQUE_CONSTRAINTS = {'uq_video_still_boxes_frame_source'}
PLAIN_INDEXES = {'ix_video_still_boxes_photo_frame', 'ix_video_still_boxes_project_id'}
POLICIES = {('video_still_boxes', 'p_video_still_boxes_project')}

# (table, column, referenced table, ON DELETE) as PostgreSQL stores it: c cascade, a no action
FOREIGN_KEYS = {
    ('video_still_boxes', 'project_id', 'projects', 'c'),
    ('video_still_boxes', 'photo_key', 'photos', 'c'),
    ('video_still_boxes', 'video_frame_key', 'video_frames', 'c'),
    ('video_still_boxes', 'analyser_id', 'analysers', 'a'),
}

NAMED_CHECKS = {
    'ck_video_still_boxes_source',
    'ck_video_still_boxes_box',
    'ck_video_still_boxes_keypoints',
    'ck_video_still_boxes_mask_polygon',
}
SOURCES = ('object', 'pose', 'open_vocab')
