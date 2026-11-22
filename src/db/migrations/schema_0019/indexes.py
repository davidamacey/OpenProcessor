"""The indexes of revision 0019, each with the query that needs it (the card's table "The indexes").

Four are built first, each in its own autocommit block, because they sit on tables a workspace already
fills (``claims``, ``photo_provenance``, ``photo_files``, ``label_operations``): ``CREATE INDEX
CONCURRENTLY`` does not block writes (``src/db/migrations/concurrent.py``). The rest are on tables that are
new, empty until a library is filled, or whose column is new here, and are built in the revision's
transaction.
"""

from __future__ import annotations

import re


CONCURRENT_INDEXES: tuple[str, ...] = (
    # lane GF's entity loader: the field claims of an entity without its member claims
    # (ix_claims_photo serves the member loader)
    (
        'CREATE INDEX CONCURRENTLY ix_claims_entity_fields ON claims (subject_entity_key, claim_id) '
        "WHERE subject_kind = 'entity' AND kind NOT IN ('member_added', 'member_removed')"
    ),
    # ER-b: the copies of an erased library photo in other projects, by (slug, image id)
    (
        'CREATE INDEX CONCURRENTLY ix_photo_provenance_origin ON photo_provenance '
        '(origin_project_slug, origin_image_id) WHERE origin_image_id IS NOT NULL'
    ),
    # ER-a: the shared-original count before a kept original is removed
    (
        'CREATE INDEX CONCURRENTLY ix_photo_files_sha256 ON photo_files (project_id, content_sha256) '
        'WHERE content_sha256 IS NOT NULL'
    ),
    # L-A1: GET {L}/operations, newest first
    (
        'CREATE INDEX CONCURRENTLY ix_label_operations_recent ON label_operations '
        '(project_id, created_at DESC, id DESC)'
    ),
)

_TAKEN = '(project_id, taken_local DESC NULLS LAST, photo_key DESC)'
INDEXES: tuple[str, ...] = (
    # L-A3: the timeline, locate, neighbours and every default-ordered list (the effective value;
    # ix_photo_capture_taken orders the file's own)
    f'CREATE INDEX ix_photo_state_taken ON photo_state {_TAKEN}',
    # L-A1, L-A2, L-A5: the Favourites album and its count
    f'CREATE INDEX ix_photo_state_favourite ON photo_state {_TAKEN} WHERE favourite',
    # L-A3, L-F2: the Hidden and Archived lists
    f'CREATE INDEX ix_photo_state_hidden_archived ON photo_state {_TAKEN} WHERE hidden OR archived',
    # L-A1: the trash list, newest trashed first, and the daily expiry
    (
        'CREATE INDEX ix_photo_state_trashed ON photo_state (project_id, trashed_at DESC, photo_key DESC) '
        'WHERE trashed_at IS NOT NULL'
    ),
    # L-A3: the order "added"
    'CREATE INDEX ix_photo_state_added ON photo_state (project_id, photo_key DESC)',
    # L-A6: the library map cells and the photos along a track
    (
        'CREATE INDEX ix_photo_state_location ON photo_state USING gist (point(lon, lat)) '
        'WHERE lat IS NOT NULL'
    ),
    # L-A6: the nearest place, ORDER BY point(lon, lat) <-> point(:lon, :lat) LIMIT 1
    'CREATE INDEX ix_geo_places_point ON geo_places USING gist (point(lon, lat))',
    # L-M2: batch time shift by camera
    (
        'CREATE INDEX ix_photo_capture_serial ON photo_capture (project_id, camera_serial) '
        'WHERE camera_serial IS NOT NULL'
    ),
    # L-A6: the place filter and the place lists with counts
    'CREATE INDEX ix_photo_places_filter ON photo_places (project_id, country_code, admin1, geonames_id)',
    # L-A2, L-A3, ER-a: a photo's albums and keywords, the keyword facet, the erasure delete by subject
    'CREATE INDEX ix_membership_state_subject ON membership_state (project_id, subject_kind, subject_key)',
    # L-P1, ER-a: the edges of one face or photo, the erasure delete
    'CREATE INDEX ix_entity_edges_subject ON entity_edges (project_id, subject_kind, subject_key)',
    # L-A5, L-P2: the people, album and keyword lists
    'CREATE INDEX ix_entity_state_list ON entity_state (project_id, kind, member_count DESC, entity_key)',
    # L-M1b, L-M2: the track list and the track that covers a time
    'CREATE INDEX ix_media_tracks_start ON media_tracks (project_id, start_utc DESC, track_key DESC)',
    # L-M2: the two fixes around a time, the geotag
    'CREATE INDEX ix_media_track_points_time ON media_track_points (track_key, t_utc)',
    # L-M1b: GET {L}/videos
    'CREATE INDEX ix_library_videos_recent ON library_videos (project_id, video_key DESC)',
    # L-A6: word search
    'CREATE INDEX ix_photo_search_doc ON photo_search USING gin (doc)',
    # L-V1: GET {L}/tracks/{track_id}/videos, the videos inside a track's time range
    (
        'CREATE INDEX ix_library_videos_time ON library_videos (project_id, start_utc, video_key) '
        'WHERE start_utc IS NOT NULL'
    ),
    # L-V1, L-M1b: a video's embedded tracks; also the foreign-key index of the cascade from library_videos
    'CREATE INDEX ix_media_tracks_video ON media_tracks (video_key)',
    # L-V3a-2: the cache eviction, least recently played first, across projects (a deployment-wide read)
    (
        'CREATE INDEX ix_video_playables_lru ON video_playables (last_played_at, playable_key) '
        "WHERE state = 'ready'"
    ),
    # the foreign keys of the new tables that no key leads with (15a section 1, "Indexes")
    'CREATE INDEX ix_video_playables_video_key ON video_playables (video_key)',
    'CREATE INDEX ix_media_track_points_project_id ON media_track_points (project_id)',
    'CREATE INDEX ix_photo_search_project_id ON photo_search (project_id)',
)

# project-leading indexes above make these single-column ones redundant (tests/db/_storage_plan.py)
DROPPED_INDEXES: tuple[tuple[str, str], ...] = (
    ('ix_photo_state_project_id', 'photo_state'),
    ('ix_entity_edges_project_id', 'entity_edges'),
    ('ix_membership_state_project_id', 'membership_state'),
    ('ix_entity_state_project_id', 'entity_state'),
)

# tables that exist before 0019: their indexes are dropped by the downgrade, the new tables take theirs with them
EXISTING_TABLES = (
    'photo_state',
    'photo_capture',
    'photo_places',
    'membership_state',
    'entity_edges',
    'entity_state',
)

_NAME = re.compile(r'CREATE INDEX (?:CONCURRENTLY )?(\w+) ON (\w+) ')


def index_name(statement: str) -> str:
    match = _NAME.match(statement)
    if match is None:
        raise ValueError(f'not a CREATE INDEX statement: {statement}')
    return match[1]


def index_table(statement: str) -> str:
    match = _NAME.match(statement)
    if match is None:
        raise ValueError(f'not a CREATE INDEX statement: {statement}')
    return match[2]
