"""The table of revision 0041: the stream facts of a Live photo's motion clip.

It has ``project_id`` and the row-level-security policy of ``schema_0010`` and goes with its still
(``ON DELETE CASCADE``). The closed lists are frozen here (a released revision never reads a model constant that
may change); ``tests/storage/test_video_schema_offline.py`` compares them with the models'.
"""

from __future__ import annotations

from src.db.migrations.schema_0010.ddl import PROJECT, Table, ck, closed_set, pk


VIDEO_TRANSFERS_0041 = ('sdr', 'hlg', 'pq')
VIDEO_ROTATIONS_0041 = (0, 90, 180, 270)

MOTION_CLIPS = Table(
    'motion_clips',
    (
        PROJECT,
        'photo_key bigint NOT NULL -> photos(photo_key) CASCADE',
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
        ck('transfer', 'transfer IS NULL OR ' + closed_set('transfer', VIDEO_TRANSFERS_0041)),
        ck(
            'rotation_deg',
            'rotation_deg IS NULL OR rotation_deg IN ('
            + ', '.join(map(str, VIDEO_ROTATIONS_0041))
            + ')',
        ),
    ),
)

TABLES: tuple[Table, ...] = (MOTION_CLIPS,)
