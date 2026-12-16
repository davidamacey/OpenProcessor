"""A photo library at the size the library index plans read it at (lane G0a, chapter 4).

Builds on :mod:`_plan_seed` (``library`` writes the photos, items and ``item_state``; ``neighbour`` is
another project so this one is a minority of every table) and adds the tables only a library fills.
Nothing here sets a planner option: one ``INSERT ... SELECT`` over ``generate_series`` per table, rows in
time order, then ``ANALYZE``. Other lanes add their own ``_library_<lane>_seed.py`` importing this one.
"""

from __future__ import annotations

import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from typing import Any

from _plan_seed import NEIGHBOUR_PHOTOS, ROWS, analyse, library, neighbour, photos_only
from _storage_seed import analyser
from fixtures.seed_cache import Seed


__all__ = [
    'LIBRARY_SEED',
    'NEIGHBOUR_PHOTOS',
    'ROWS',
    'geo_country_shapes',
    'geo_places',
    'library_state',
    'neighbour',
    'seed_library',
    'unchecked_loading',
    'vacuum',
]

KEYWORDS = 300
ALBUMS = 50
LABEL_OPERATIONS = 5_000
VIDEOS = 2_000
PLAYABLES = 300
PLAYABLE_READY = 200
TRACKS = 500
TRACK_POINTS = 200_000
GEO_PLACES = 200_000
GEO_SHAPES = 30_000
MINUTES_IN_SEVEN_YEARS = 7 * 365 * 24 * 60

# the photos of the project numbered 1..total in key order: every statement below reads this
_NUMBERED = (
    'SELECT photo_key, project_id, row_number() OVER (ORDER BY photo_key) AS n, '
    'count(*) OVER () AS total FROM photos WHERE project_id = %s'
)

_TABLES = (
    'photo_state', 'photo_capture', 'photo_places', 'entities', 'entity_state', 'membership_state',
    'entity_edges', 'photo_files', 'photo_provenance', 'label_operations', 'library_videos',
    'media_tracks', 'media_track_points', 'video_playables', 'photo_search',
)  # fmt: skip


@contextmanager
def unchecked_loading(conn: Any) -> Iterator[None]:
    """Load generated rows without the foreign-key and guard triggers: the rows are consistent, so
    they have nothing to check, and a superuser session in replica mode seeded 2.5 times faster."""
    conn.execute('SET session_replication_role = replica')
    try:
        yield
    finally:
        conn.execute('RESET session_replication_role')


def vacuum(conn: Any, *tables: str) -> None:
    """``VACUUM ANALYZE``: a plan that needs an index-only scan needs the visibility map too, and
    autovacuum sets it on its own schedule, so a fast seed would otherwise race it."""
    for table in tables:
        conn.execute(f'VACUUM ANALYZE {table}')


def library_state(conn: Any, project: uuid.UUID, rows: int = ROWS) -> None:
    """The library tables of ``project``, whose photos :func:`library` wrote.

    ``photo_state`` for every photo (``taken_local`` over seven years, about 3 percent favourite,
    5 percent hidden or archived, 2 percent trashed, 60 percent located); ``photo_capture`` with a
    camera serial on 20 percent and a camera model on 90; ``photo_places`` for the located photos; keyword
    and album entities with their state, each photo in one to three of them; one face edge per photo; a file per photo with
    a SHA-256 on 10 percent; an origin in another project on 5 percent; label operations; videos;
    tracks with their points; the word-search copy of every photo.

    The statements below join ``photos`` and ``photo_state`` to this project's slice of them, so both
    are analysed once the project's rows are in: with the project unknown to the statistics the planner
    expects one row, picks a nested loop that re-runs the numbering for every row, and the seed
    stalls for minutes whenever autovacuum's own analyse happens not to have run yet."""
    det = analyser(conn)
    analyse(conn, 'photos')
    conn.execute(
        'INSERT INTO photo_state (photo_key, project_id, taken_local, taken_utc, time_source, lat, '
        'lon, location_source, favourite, hidden, archived, trashed_at, revision, updated_at) '
        "SELECT photo_key, project_id, TIMESTAMP '2019-01-01' + n * %s::float / total * "
        "interval '1 minute', NULL, 'exif', "
        'CASE WHEN n %% 5 < 3 THEN 30 + (n %% 3000) / 100.0 END, '
        'CASE WHEN n %% 5 < 3 THEN -10 + (n %% 4000) / 100.0 END, '
        "CASE WHEN n %% 5 < 3 THEN 'exif' END, n %% 33 = 0, n %% 40 = 1, n %% 40 = 2, "
        "CASE WHEN n %% 50 = 3 THEN now() - (n %% 30) * interval '1 day' END, 1, now() "
        f'FROM ({_NUMBERED}) p ORDER BY photo_key',
        (MINUTES_IN_SEVEN_YEARS, project),
    )
    analyse(conn, 'photo_state')
    conn.execute(
        'INSERT INTO photo_capture (photo_key, project_id, analyser_id, taken_local, exif_status, '
        'has_location, lat, lon, camera_serial, camera_make, camera_model) '
        "SELECT s.photo_key, s.project_id, %s, s.taken_local, 'ok', s.lat IS NOT NULL, s.lat, s.lon, "
        "CASE WHEN p.n %% 5 = 0 THEN 'SN' || (p.n %% 50) END, 'Make' || (p.n %% 4), "
        "CASE WHEN p.n %% 10 <> 0 THEN 'Model' || (p.n %% 12) END "
        f'FROM photo_state s JOIN ({_NUMBERED}) p ON p.photo_key = s.photo_key '
        'WHERE s.project_id = %s ORDER BY s.photo_key',
        (det, project, project),
    )
    conn.execute(
        'INSERT INTO photo_places (photo_key, project_id, analyser_id, geonames_id, country_code, '
        'admin1) SELECT s.photo_key, s.project_id, %s, 1000 + p.n %% 500, '
        "(ARRAY['DE', 'FR', 'IT', 'US', 'JP'])[p.n %% 5 + 1], 'A' || (p.n %% 20) "
        f'FROM photo_state s JOIN ({_NUMBERED}) p ON p.photo_key = s.photo_key '
        'WHERE s.project_id = %s AND s.lat IS NOT NULL ORDER BY s.photo_key',
        (det, project, project),
    )
    conn.execute(
        'INSERT INTO entities (project_id, kind) SELECT %s, CASE WHEN g <= %s THEN %s ELSE %s END '
        'FROM generate_series(1, %s) AS g ORDER BY g',
        (project, KEYWORDS, 'keyword', 'album', KEYWORDS + ALBUMS),
    )
    conn.execute(
        'INSERT INTO entity_state (entity_key, project_id, kind, name, name_key, state, member_count, '
        "revision, updated_at) SELECT entity_key, project_id, kind, 'name-' || entity_key, "
        "'name-' || entity_key, 'active', (entity_key %% 1000)::int, 1, now() FROM entities "
        'WHERE project_id = %s ORDER BY entity_key',
        (project,),
    )
    keys = '(SELECT array_agg(entity_key ORDER BY entity_key) FROM entities WHERE project_id = %s)'
    conn.execute(
        'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, source) '
        f"SELECT (k.keys)[1 + (p.n * 7 + g * 13) %% {KEYWORDS + ALBUMS}], p.project_id, 'photo', "
        "p.photo_key, 'human' "
        f'FROM ({_NUMBERED}) p CROSS JOIN LATERAL generate_series(0, p.n %% 3) AS g '
        f'CROSS JOIN (SELECT {keys} AS keys) k ORDER BY p.photo_key, g',
        (project, project),
    )
    conn.execute(
        'INSERT INTO entity_edges (entity_key, project_id, subject_kind, subject_key, analyser_id) '
        f"SELECT (k.keys)[1 + p.n %% {KEYWORDS + ALBUMS}], p.project_id, 'face', p.photo_key, %s "
        f'FROM ({_NUMBERED}) p CROSS JOIN (SELECT {keys} AS keys) k ORDER BY p.photo_key',
        (det, project, project),
    )
    conn.execute(
        'INSERT INTO photo_files (photo_key, project_id, role, storage_key, size_bytes, content_sha256) '
        "SELECT photo_key, project_id, 'sidecar', 'side/' || n, 10, "
        "CASE WHEN n %% 10 = 0 THEN sha256(convert_to('s' || n, 'UTF8')) END "
        f'FROM ({_NUMBERED}) p ORDER BY photo_key',
        (project,),
    )
    conn.execute(
        'INSERT INTO photo_provenance (photo_key, project_id, kind, origin_project_slug, origin_image_id) '
        "SELECT photo_key, project_id, 'combine', 'src-' || (n %% 20), gen_random_uuid() "
        f'FROM ({_NUMBERED}) p WHERE n %% 20 = 0 ORDER BY photo_key',
        (project,),
    )
    conn.execute(
        'INSERT INTO label_operations (project_id, kind, status, params, created_by, created_at) '
        "SELECT %s, 'trash', 'written', '{}', 'test', now() - (%s - g) * interval '1 minute' "
        'FROM generate_series(1, %s) AS g ORDER BY g',
        (project, LABEL_OPERATIONS, LABEL_OPERATIONS),
    )
    conn.execute(
        'INSERT INTO library_videos (project_id, content_key, path, size_bytes, source_state, '
        'start_utc, end_utc, container, frame_rate, rotation_deg, photo_key) '
        "SELECT %s, 'ck-' || g, 'videos/' || g || '.mov', 1000, 'present', "
        "CASE WHEN g %% 5 < 4 THEN TIMESTAMPTZ '2019-01-01' + g * %s::float / %s * interval '1 minute' END, "
        "CASE WHEN g %% 5 < 4 THEN TIMESTAMPTZ '2019-01-01' + g * %s::float / %s * interval '1 minute' "
        "+ interval '1 minute' END, 'mov', CASE WHEN g %% 2 = 0 THEN 30 ELSE 60 END, "
        'CASE WHEN g %% 5 = 4 THEN 90 ELSE 0 END, p.photo_key '
        f'FROM generate_series(1, %s) AS g JOIN ({_NUMBERED}) p ON p.n = g ORDER BY g',
        (project, MINUTES_IN_SEVEN_YEARS, VIDEOS, MINUTES_IN_SEVEN_YEARS, VIDEOS, VIDEOS, project),
    )
    conn.execute(
        'INSERT INTO video_playables (project_id, photo_key, mode, state, bytes, last_played_at) '
        "SELECT project_id, photo_key, CASE WHEN rn %% 2 = 0 THEN 'remux' ELSE 'transcode' END, "
        "CASE WHEN rn <= %s THEN 'ready' ELSE 'preparing' END, 1000000, "
        "now() - (rn %% 30) * interval '1 day' - (rn %% 1440) * interval '1 minute' "
        'FROM (SELECT project_id, photo_key, video_key, row_number() OVER (ORDER BY video_key) AS rn '
        'FROM library_videos WHERE project_id = %s) v WHERE rn <= %s ORDER BY video_key',
        (PLAYABLE_READY, project, PLAYABLES),
    )
    conn.execute(
        'INSERT INTO media_tracks (project_id, source_kind, video_key, file_name, start_utc, end_utc, '
        'n_points, min_lat, min_lon, max_lat, max_lon, simplified, policy_applied) '
        "SELECT %s, CASE WHEN g %% 5 = 0 THEN 'video_embedded' ELSE 'gpx_file' END, "
        'CASE WHEN g %% 5 = 0 THEN (SELECT min(video_key) FROM library_videos WHERE project_id = %s) '
        "+ g END, 'track-' || g || '.gpx', TIMESTAMPTZ '2019-01-01' + g * interval '6 hours', "
        "TIMESTAMPTZ '2019-01-01' + g * interval '6 hours' + interval '1 hour', %s, 40, 10, 41, 11, "
        "'[]', 'store' FROM generate_series(1, %s) AS g ORDER BY g",
        (project, project, TRACK_POINTS // TRACKS, TRACKS),
    )
    conn.execute(
        'INSERT INTO media_track_points (track_key, project_id, seq, t_utc, lat, lon, t_media_s) '
        "SELECT t.track_key, t.project_id, s, t.start_utc + s * interval '9 seconds', "
        '40 + s / 1000.0, 10 + s / 1000.0, CASE WHEN t.video_key IS NOT NULL THEN s * 9.0 END '
        'FROM media_tracks t CROSS JOIN LATERAL generate_series(1, t.n_points) AS s '
        'WHERE t.project_id = %s ORDER BY t.track_key, s',
        (project,),
    )
    conn.execute(
        'INSERT INTO photo_search (photo_key, project_id, doc) SELECT photo_key, project_id, '
        "to_tsvector('simple', 'word' || (n %% 5000) || ' photo' || n) "
        f'FROM ({_NUMBERED}) p ORDER BY photo_key',
        (project,),
    )
    analyse(conn, *_TABLES)


def geo_places(conn: Any) -> None:
    """About 200,000 places on a world grid (shared reference data: no project, so a second library seeded in
    the same database finds them there and adds none)."""
    conn.execute(
        'INSERT INTO geo_places (geonames_id, name, ascii_name, country_code, lat, lon, population, '
        "dataset_version) SELECT g, 'place-' || g, 'place-' || g, 'DE', -85 + (g %% 425) * 0.4, "
        "-179.8 + ((g / 425) %% 900) * 0.4, 1000 + g %% 5000, '1' "
        'FROM generate_series(1, %s) AS g ORDER BY g ON CONFLICT DO NOTHING',
        (GEO_PLACES,),
    )
    analyse(conn, 'geo_places')


def geo_country_shapes(conn: Any) -> None:
    """About 30,000 rings on a world grid, the size of GeoNames' ``shapes_all_low``: 250 countries,
    each of many polygons, every ring a small square (shared reference data: no project)."""
    conn.execute(
        'INSERT INTO geo_country_shapes (country_geonames_id, country_code, part, ring, outline, '
        "dataset_version) SELECT g %% 250 + 1, 'DE', g / 250, 0, "
        "polygon(box(point(x, y), point(x + 0.2, y + 0.2))), '1' "
        'FROM (SELECT g, -179.8 + (g %% 1800) * 0.2 AS x, -85 + (g / 1800) * 5 AS y '
        'FROM generate_series(0, %s) AS g) p ORDER BY g ON CONFLICT DO NOTHING',
        (GEO_SHAPES - 1,),
    )
    analyse(conn, 'geo_country_shapes')


def seed_library(conn: Any) -> uuid.UUID:
    """A library of :data:`ROWS` photos beside a neighbour that holds more rows of every table.

    The neighbour has its own photos, library tables and a place table shared by both; returns the id
    of the library under test."""
    from _research_seed import make_project

    with unchecked_loading(conn):
        project = make_project(conn, f'lib-{uuid.uuid4().hex[:8]}')
        library(conn, project)
        library_state(conn, project)
        other = neighbour(conn)
        photos_only(conn, other, NEIGHBOUR_PHOTOS)
        library_state(conn, other, 40_000)
        geo_places(conn)
        geo_country_shapes(conn)
    vacuum(conn, 'photos', 'items', 'item_state', 'geo_places', *_TABLES)
    return project


def library_recipe(conn: Any) -> dict[str, str]:
    """The recipe body of :data:`LIBRARY_SEED`: the handle is the project id."""
    return {'project': str(seed_library(conn))}


LIBRARY_SEED = Seed(
    library_recipe,
    defer_foreign_keys=(
        'photos', 'items', 'item_state', 'photo_state', 'entities', 'entity_state', 'membership_state',
    ),
)  # fmt: skip
"""The root of the library worlds: the cache keys a seed by its recipe, so the worlds built on
``seed_library`` (``LIBRARY_QUERY_SEED``, ``LIBRARY_PHOTOS_SEED``, ``LIBRARY_ORGANISE_SEED``) declare
``on=LIBRARY_SEED`` and the 100,000 photos are built once; a module that adds rows of its own declares
``Seed(_extras, on=<the world>)``."""
