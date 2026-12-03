"""The tables of revision 0037: a video's sampled frames, face tracks, caption tracks, their cues, the highlight
and the stream facts of a Live photo's clip.

Every table has ``project_id`` and the row-level-security policy of ``schema_0010``, and goes with its photo
(``ON DELETE CASCADE``). A table is listed after the tables it references (``faces`` and ``photos`` exist).
The closed list of caption sources is frozen here: a source added later widens the check in its own revision.
"""

from __future__ import annotations

from src.db.migrations.schema_0010.ddl import IDENTITY, PROJECT, Table, ck, closed_set, pk, uq
from src.db.models.library import VIDEO_ROTATIONS, VIDEO_TRANSFERS


CAPTION_SOURCES_0037 = ('embedded', 'sidecar', 'speech')
SEARCH_CONFIG_0037 = 'public.op_simple'
"""The text search configuration of ``0022_search_unaccent``, named with its schema so the generated column
does not depend on a ``search_path``."""

_PHOTO = 'photo_key bigint NOT NULL -> photos(photo_key) CASCADE'

VIDEO_FRAMES = Table(
    'video_frames',
    (
        f'video_frame_key bigint {IDENTITY}',
        PROJECT,
        _PHOTO,
        't_s real NOT NULL',
        'segment_no integer NOT NULL',
        'quality real NULL',
        'motion real NULL',
        'faces smallint NOT NULL DEFAULT 0',
        'has_text boolean NOT NULL DEFAULT false',
        'still_key text NULL',
    ),
    (pk('video_frame_key'), uq('uq_video_frames_time', 'photo_key', 't_s')),
)

VIDEO_OBJECT_TRACKS = Table(
    'video_object_tracks',
    (
        PROJECT,
        _PHOTO,
        'track_no integer NOT NULL',
        'class_name text NOT NULL',
        'start_s real NOT NULL',
        'end_s real NOT NULL',
        'best_t_s real NOT NULL',
        'best_box real[] NOT NULL',
        'score real NOT NULL',
        'n_frames integer NOT NULL',
    ),
    (pk('photo_key', 'track_no'), ck('best_box', 'cardinality(best_box) = 4')),
)

VIDEO_FACE_TRACKS = Table(
    'video_face_tracks',
    (
        PROJECT,
        _PHOTO,
        'track_no integer NOT NULL',
        'start_s real NOT NULL',
        'end_s real NOT NULL',
        'exemplar_face_key bigint NOT NULL -> faces(face_key) CASCADE',
        'n_faces integer NOT NULL',
    ),
    (pk('photo_key', 'track_no'),),
)

VIDEO_CAPTIONS = Table(
    'video_captions',
    (
        f'caption_key bigint {IDENTITY}',
        PROJECT,
        _PHOTO,
        'source text NOT NULL',
        'language text NULL',
        'label text NOT NULL',
        'vtt_key text NOT NULL',
        'cue_count integer NOT NULL',
        'created_at timestamptz NOT NULL DEFAULT now()',
        'external_ref text NULL',
    ),
    (pk('caption_key'), ck('source', closed_set('source', CAPTION_SOURCES_0037))),
)

VIDEO_CAPTION_TEXT = Table(
    'video_caption_text',
    (
        'caption_key bigint NOT NULL -> video_captions(caption_key) CASCADE',
        PROJECT,
        'seq integer NOT NULL',
        'start_s real NOT NULL',
        'end_s real NOT NULL',
        'text text NOT NULL',
        f"text_fold tsvector GENERATED ALWAYS AS (to_tsvector('{SEARCH_CONFIG_0037}', text)) STORED",
        'speaker text NULL',
    ),
    (pk('caption_key', 'seq'),),
)

VIDEO_HIGHLIGHTS = Table(
    'video_highlights',
    (
        PROJECT,
        _PHOTO,
        'start_s real NOT NULL',
        'end_s real NOT NULL',
        'score real NOT NULL',
        'reasons text[] NOT NULL',
        'method text NOT NULL',
        'computed_at timestamptz NOT NULL DEFAULT now()',
    ),
    (pk('photo_key'),),
)

MOTION_CLIPS = Table(
    'motion_clips',
    (
        PROJECT,
        _PHOTO,
        'storage_key text NOT NULL',
        'tracks_reader text NOT NULL',
        'size_bytes bigint NOT NULL',
        'duration_s real NULL',
        'codec text NULL',
        'width integer NULL',
        'height integer NULL',
        'container text NULL',
        'codec_string text NULL',
        'audio_codec text NULL',
        'bit_depth smallint NULL',
        'transfer text NULL',
        'frame_rate real NULL',
        'rotation_deg smallint NULL',
    ),
    (
        pk('photo_key'),
        ck('transfer', 'transfer IS NULL OR ' + closed_set('transfer', VIDEO_TRANSFERS)),
        ck(
            'rotation_deg',
            'rotation_deg IS NULL OR rotation_deg IN ('
            + ', '.join(map(str, VIDEO_ROTATIONS))
            + ')',
        ),
    ),
)

TABLES: tuple[Table, ...] = (
    VIDEO_FRAMES,
    VIDEO_OBJECT_TRACKS,
    VIDEO_FACE_TRACKS,
    VIDEO_CAPTIONS,
    VIDEO_CAPTION_TEXT,
    VIDEO_HIGHLIGHTS,
    MOTION_CLIPS,
)
