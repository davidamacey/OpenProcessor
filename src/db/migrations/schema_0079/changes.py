"""The frozen literals and statements of revision 0079 (the revision file only calls :mod:`apply`).

The names are written out here and never imported from the live code, whose values may change again: a released
revision must keep doing what it did. What is added (plan 13, ``docs/design/v080_rust/13_video_stage_choice_plan.md``
sections 4.10 and 4.13):

* ``video_still_boxes``: one row per box found in a kept still of a video, by the source that found it (the object
  detector, the pose model, the SAM 3 prompt pass), with the class by name, the track the box belongs to, key points
  and a mask outline where the source has them;
* ``video_frames.still_sha256``: the SHA-256 (lower-case hex) of the kept still's bytes, which the landing of a still
  in a labeling project checks the file against;
* ``detections.track_no``: the track number of a still's box, so an item made from it joins ``video_object_tracks``;
* ``photo_provenance.origin_t_s``: the time of the still in the video, shown with the origin of a copied photo.
"""

from __future__ import annotations

from typing import Final

from src.db.migrations.schema_0010.ddl import PROJECT, Table, ck, closed_set, pk, uq


STILL_BOX_SOURCES: Final = ('object', 'pose', 'open_vocab')

VIDEO_STILL_BOXES: Final = Table(
    'video_still_boxes',
    (
        'still_box_key bigint GENERATED ALWAYS AS IDENTITY',
        PROJECT,
        'photo_key bigint NOT NULL -> photos(photo_key) CASCADE',
        'video_frame_key bigint NOT NULL -> video_frames(video_frame_key) CASCADE',
        'source text NOT NULL',
        'ordinal smallint NOT NULL',
        'track_no integer NULL',
        'class_name text NOT NULL',
        'analyser_id integer NOT NULL -> analysers(analyser_id)',
        'box real[] NOT NULL',
        'score real NOT NULL',
        'keypoints real[] NULL',
        'mask_polygon real[] NULL',
    ),
    (
        pk('still_box_key'),
        uq('uq_video_still_boxes_frame_source', 'video_frame_key', 'source', 'ordinal'),
        ck('source', closed_set('source', STILL_BOX_SOURCES)),
        ck('box', 'cardinality(box) = 4'),
        ck('keypoints', 'keypoints IS NULL OR cardinality(keypoints) % 3 = 0'),
        ck('mask_polygon', 'mask_polygon IS NULL OR cardinality(mask_polygon) % 2 = 0'),
    ),
)

#: The box's video, then its frame: the cascade of a deleted photo and the page read of a send (the stills of a
#: video in frame order). The project column's index is the foreign-key index of every project table.
INDEXES: Final = (
    (
        'CREATE INDEX IF NOT EXISTS ix_video_still_boxes_photo_frame ON video_still_boxes '
        '(photo_key, video_frame_key)'
    ),
    'CREATE INDEX IF NOT EXISTS ix_video_still_boxes_project_id ON video_still_boxes (project_id)',
)

#: Nullable columns without a default: catalog-only changes in PostgreSQL 18, no table is rewritten.
ADD_COLUMNS: Final = (
    'ALTER TABLE video_frames ADD COLUMN IF NOT EXISTS still_sha256 text NULL',
    'ALTER TABLE detections ADD COLUMN IF NOT EXISTS track_no integer NULL',
    'ALTER TABLE photo_provenance ADD COLUMN IF NOT EXISTS origin_t_s real NULL',
)
DROP_COLUMNS: Final = (
    'ALTER TABLE photo_provenance DROP COLUMN IF EXISTS origin_t_s',
    'ALTER TABLE detections DROP COLUMN IF EXISTS track_no',
    'ALTER TABLE video_frames DROP COLUMN IF EXISTS still_sha256',
)
DROP_TABLE: Final = 'DROP TABLE IF EXISTS video_still_boxes'
LOCK_TIMEOUT: Final = '60s'
"""The longest the revision waits for a lock: ``db-migrate`` runs while the previous API and workers still serve."""
