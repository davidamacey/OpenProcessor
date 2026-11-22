"""The tables of revision 0019: smart albums, videos, tracks, orphan files, places, month counts, word search.

Every table has ``project_id`` and the row-level-security policy of ``schema_0010`` except ``geo_places``,
shared reference data. A table is listed after the tables it references.
"""

from __future__ import annotations

from src.db.migrations.schema_0010.ddl import IDENTITY, PROJECT, Table, ck, closed_set, pk, uq
from src.db.migrations.schema_0011.summaries import BASE_STORAGE
from src.db.models.gallery import FILE_ROLES
from src.db.models.library import SMART_ALBUM_KINDS, TRACK_POLICIES, TRACK_SOURCE_KINDS
from src.db.models.photos import SOURCE_STATES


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
        ck('kind', closed_set('kind', SMART_ALBUM_KINDS)),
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
    ),
    (
        pk('video_key'),
        uq('uq_library_videos_video_id', 'project_id', 'video_id'),
        uq('uq_library_videos_content_key', 'project_id', 'content_key'),
        ck('source_state', closed_set('source_state', SOURCE_STATES)),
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
    ),
    (pk('track_key', 'seq'),),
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
        ck('role', closed_set('role', FILE_ROLES)),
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
    (ORPHAN_FILES, ''),
    (GEO_PLACES, ''),
    (SUM_TIMELINE, BASE_STORAGE),
    (PHOTO_SEARCH, ''),
)
