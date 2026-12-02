"""The indexes of revision 0037, each with the statement of INTERFACE section 4 (chapter 14) that needs it.

All are built in the revision's transaction: the tables are new, or the index is on a column this revision adds
(PostgreSQL 18 CREATE INDEX). The last block is foreign-key indexes no statement of the chapter reads (15a
section 1): erasing a photo, a face or a project must not scan the child table.
"""

from __future__ import annotations


INDEXES: tuple[str, ...] = (
    # V1: the Videos view and the media-type filter, the timeline order over the videos only
    (
        'CREATE INDEX ix_photo_state_videos ON photo_state '
        '(project_id, taken_local DESC NULLS LAST, photo_key DESC) '
        "WHERE media_kind = 'video'"
    ),
    # V4: the faces of a video's track, WHERE photo_key = :p AND track_no = :n
    ('CREATE INDEX ix_faces_video_track ON faces (photo_key, track_no) WHERE track_no IS NOT NULL'),
    # V7: from a person's face to its video span, WHERE exemplar_face_key = ANY(:faces)
    'CREATE INDEX ix_video_face_tracks_exemplar ON video_face_tracks (exemplar_face_key)',
    # V8: a video's caption tracks and the idempotent upsert; a track with no language is one too
    (
        'CREATE UNIQUE INDEX uq_video_captions_track ON video_captions '
        '(photo_key, source, language) NULLS NOT DISTINCT'
    ),
    # V9: words said or shown in captions, project_id = :p AND text_fold @@ :query (btree_gin gives uuid)
    (
        'CREATE INDEX ix_video_caption_text_words ON video_caption_text '
        'USING gin (project_id, text_fold)'
    ),
    # V18: the videos with a class, ``WHERE project_id = :p AND class_name = :c`` ordered by ``photo_key DESC``
    (
        'CREATE INDEX ix_video_object_tracks_class ON video_object_tracks '
        '(project_id, class_name, photo_key DESC)'
    ),
    # V11: the best clips of a period, ORDER BY score DESC, photo_key DESC under the project
    (
        'CREATE INDEX ix_video_highlights_score ON video_highlights '
        '(project_id, score DESC, photo_key DESC)'
    ),
    # V5: the lines of a video moment, and the cascade of a deleted video frame
    (
        'CREATE INDEX ix_text_lines_video_frame_key ON text_lines (video_frame_key) '
        'WHERE video_frame_key IS NOT NULL'
    ),
    # foreign keys that no key leads with: the cascade of a deleted video frame, and the project column of
    # the tables whose key is the video (a deleted project removes its rows by this column)
    (
        'CREATE INDEX ix_faces_video_frame_key ON faces (video_frame_key) '
        'WHERE video_frame_key IS NOT NULL'
    ),
    'CREATE INDEX ix_video_frames_project_id ON video_frames (project_id)',
    'CREATE INDEX ix_video_face_tracks_project_id ON video_face_tracks (project_id)',
    'CREATE INDEX ix_video_captions_project_id ON video_captions (project_id)',
    'CREATE INDEX ix_video_caption_text_project_id ON video_caption_text (project_id)',
)
