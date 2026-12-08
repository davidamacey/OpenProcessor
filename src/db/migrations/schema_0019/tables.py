"""The tables of revision 0019: smart albums, videos, tracks, orphan files, places, month counts, word search.

Every table has ``project_id`` and the row-level-security policy of ``schema_0010`` except ``geo_places``,
shared reference data. A table is listed after the tables it references.
"""

from __future__ import annotations

from src.db.migrations.schema_0010.ddl import IDENTITY, PROJECT, Table, ck, closed_set, pk, uq
from src.db.migrations.schema_0011.summaries import BASE_STORAGE
from src.db.models.library import (
    PLAYABLE_FAILURES,
    PLAYABLE_STATES,
    TRACK_POLICIES,
    TRACK_SOURCE_KINDS,
    VIDEO_ROTATIONS,
    VIDEO_TRANSFERS,
)
from src.db.models.photos import SOURCE_STATES


# the closed lists as 0019 made them; ``0037`` widens the model's (the model's lists grow with the chapters)
FILE_ROLES_0019 = ('motion', 'edited', 'recipe', 'raw', 'sidecar')
PLAYABLE_MODES_0019 = ('remux', 'transcode')

# the closed list as 0019 made it; ``0026`` widens it (the model's list grows with the chapters)
SMART_ALBUM_KINDS_0019 = ('smart_album', 'saved_search')

SMART_ALBUMS = Table(
    'smart_albums',
    (
        f'smart_album_key bigint {IDENTITY}',
        PROJECT,
        'smart_album_id uuid NOT NULL DEFAULT uuidv7()',
        'title text NOT NULL',
        'kind text NOT NULL',
        'rule jsonb NOT NULL',
        'rule_version integer NOT NULL',
        'pinned boolean NOT NULL DEFAULT false',
        'revision bigint NOT NULL',
        'created_at timestamptz NOT NULL DEFAULT now()',
        'updated_at timestamptz NOT NULL DEFAULT now()',
    ),
    (
        pk('smart_album_key'),
        uq('uq_smart_albums_smart_album_id', 'project_id', 'smart_album_id'),
        ck('kind', closed_set('kind', SMART_ALBUM_KINDS_0019)),
    ),
)

LIBRARY_VIDEOS = Table(
    'library_videos',
    (
        f'video_key bigint {IDENTITY}',
        PROJECT,
        'video_id uuid NOT NULL DEFAULT uuidv7()',
        'content_key text NOT NULL',
        'path text NOT NULL',
        'size_bytes bigint NOT NULL',
        'duration_s real NULL',
        'codec text NULL',
        'width integer NULL',
        'height integer NULL',
        'capture jsonb NULL',
        'has_track boolean NOT NULL DEFAULT false',
        "source_state text NOT NULL DEFAULT 'present'",
        'scanned_at timestamptz NOT NULL DEFAULT now()',
        'start_utc timestamptz NULL',
        'end_utc timestamptz NULL',
        'container text NULL',
        'codec_string text NULL',
        'audio_codec text NULL',
        'bit_depth smallint NULL',
        'transfer text NULL',
        'frame_rate real NULL',
        'rotation_deg smallint NULL',
    ),
    (
        pk('video_key'),
        uq('uq_library_videos_video_id', 'project_id', 'video_id'),
        uq('uq_library_videos_content_key', 'project_id', 'content_key'),
        ck('source_state', closed_set('source_state', SOURCE_STATES)),
        ck('transfer', 'transfer IS NULL OR ' + closed_set('transfer', VIDEO_TRANSFERS)),
        ck(
            'rotation_deg',
            'rotation_deg IS NULL OR rotation_deg IN ('
            + ', '.join(map(str, VIDEO_ROTATIONS))
            + ')',
        ),
    ),
)

MEDIA_TRACKS = Table(
    'media_tracks',
    (
        f'track_key bigint {IDENTITY}',
        PROJECT,
        'track_id uuid NOT NULL DEFAULT uuidv7()',
        'source_kind text NOT NULL',
        'video_key bigint NULL -> library_videos(video_key) CASCADE',
        'file_name text NOT NULL',
        'device text NULL',
        'start_utc timestamptz NOT NULL',
        'end_utc timestamptz NOT NULL',
        'n_points integer NOT NULL',
        'min_lat real NOT NULL',
        'min_lon real NOT NULL',
        'max_lat real NOT NULL',
        'max_lon real NOT NULL',
        'simplified jsonb NOT NULL',
        'policy_applied text NOT NULL',
        'created_at timestamptz NOT NULL DEFAULT now()',
    ),
    (
        pk('track_key'),
        uq('uq_media_tracks_track_id', 'project_id', 'track_id'),
        ck('source_kind', closed_set('source_kind', TRACK_SOURCE_KINDS)),
        ck('policy_applied', closed_set('policy_applied', TRACK_POLICIES)),
    ),
)

MEDIA_TRACK_POINTS = Table(
    'media_track_points',
    (
        'track_key bigint NOT NULL -> media_tracks(track_key) CASCADE',
        PROJECT,
        'seq integer NOT NULL',
        't_utc timestamptz NOT NULL',
        'lat double precision NOT NULL',
        'lon double precision NOT NULL',
        'alt_m real NULL',
        'speed_mps real NULL',
        'heading_deg real NULL',
        't_media_s real NULL',
    ),
    (pk('track_key', 'seq'),),
)

VIDEO_PLAYABLES = Table(
    'video_playables',
    (
        f'playable_key bigint {IDENTITY}',
        PROJECT,
        'video_key bigint NOT NULL -> library_videos(video_key) CASCADE',
        'mode text NOT NULL',
        'state text NOT NULL',
        'job_id uuid NULL',
        'ready_s real NULL',
        'bytes bigint NOT NULL DEFAULT 0',
        'failure text NULL',
        'created_at timestamptz NOT NULL DEFAULT now()',
        'updated_at timestamptz NOT NULL DEFAULT now()',
        'last_played_at timestamptz NOT NULL DEFAULT now()',
    ),
    (
        pk('playable_key'),
        uq('uq_video_playables_video_mode', 'project_id', 'video_key', 'mode'),
        ck('mode', closed_set('mode', PLAYABLE_MODES_0019)),
        ck('state', closed_set('state', PLAYABLE_STATES)),
        ck('failure', 'failure IS NULL OR ' + closed_set('failure', PLAYABLE_FAILURES)),
    ),
)

ORPHAN_FILES = Table(
    'orphan_files',
    (
        f'orphan_key bigint {IDENTITY}',
        PROJECT,
        'role text NOT NULL',
        'storage_key text NOT NULL',
        'size_bytes bigint NOT NULL',
        "source_state text NOT NULL DEFAULT 'present'",
        'found_at timestamptz NOT NULL DEFAULT now()',
    ),
    (
        pk('orphan_key'),
        uq('uq_orphan_files_storage_key', 'project_id', 'storage_key'),
        ck('role', closed_set('role', FILE_ROLES_0019)),
        ck('source_state', closed_set('source_state', SOURCE_STATES)),
    ),
)

# double precision: the GiST expression point(lon, lat) and the nearest-place query then match with no cast
GEO_PLACES = Table(
    'geo_places',
    (
        'geonames_id integer NOT NULL',
        'name text NOT NULL',
        'ascii_name text NOT NULL',
        'country_code char(2) NOT NULL',
        'admin1_code text NULL',
        'admin1_name text NULL',
        'admin2_name text NULL',
        'lat double precision NOT NULL',
        'lon double precision NOT NULL',
        'population integer NULL',
        'dataset_version text NOT NULL',
    ),
    (pk('geonames_id'),),
)

SUM_TIMELINE = Table(
    'sum_timeline',
    (
        PROJECT,
        'bucket date NOT NULL',
        'vis smallint NOT NULL',
        'n bigint NOT NULL',
    ),
    (pk('project_id', 'bucket', 'vis'),),
)

PHOTO_SEARCH = Table(
    'photo_search',
    (
        'photo_key bigint NOT NULL -> photos(photo_key) CASCADE',
        PROJECT,
        'doc tsvector NOT NULL',
    ),
    (pk('photo_key'),),
)

# (table, storage clause); an empty clause is no storage parameter
TABLES: tuple[tuple[Table, str], ...] = (
    (SMART_ALBUMS, ''),
    (LIBRARY_VIDEOS, ''),
    (MEDIA_TRACKS, ''),
    (MEDIA_TRACK_POINTS, ''),
    (VIDEO_PLAYABLES, ''),
    (ORPHAN_FILES, ''),
    (GEO_PLACES, ''),
    (SUM_TIMELINE, BASE_STORAGE),
    (PHOTO_SEARCH, ''),
)
