"""The tables lane L-A2's reads touch, at library size, on top of the shared library seed (``_library_seed``).

Adds to the library and to the neighbour's rows: a ledger row of the three kinds the summary and the
detail read (1 percent of the library's rows open), the summaries (``sum_timeline``, ``sum_photos``),
the photo scores, one whole-photo text line per photo and a face with its state on every fourth photo.
No planner option is set; the tables are vacuumed and analysed at the end.
"""

from __future__ import annotations

import uuid
from collections.abc import Mapping
from typing import Any

import _library_seed as seed
from _plan_seed import ledger
from _storage_seed import analyser
from fixtures.seed_cache import Seed


__all__ = ['LIBRARY_PHOTOS_SEED']

OPEN_EVERY = 100
"""One ledger row in this many is open (``failed``): a backfill that has almost finished."""
KINDS = ('face_detector', 'face_grouping', 'text_reader')
TRACKS = 50_000
"""Tracks added to each library: a sequential scan of the table is a real cost, so the planner's choice means something."""
BIG = 1_000
"""A project with more photos than this is a library of the seed (a test database may hold small ones)."""


def _extras(conn: Any, project: uuid.UUID, det: int) -> None:
    for kind in KINDS:
        ledger(conn, project, det, kind, OPEN_EVERY)
    conn.execute(
        'INSERT INTO sum_timeline (project_id, bucket, vis, n) '
        "SELECT project_id, COALESCE(date_trunc('month', taken_local)::date, DATE '0001-01-01'), "
        'CASE WHEN trashed_at IS NOT NULL THEN 3 WHEN hidden THEN 2 WHEN archived THEN 1 ELSE 0 END, '
        'count(*) FROM photo_state WHERE project_id = %s GROUP BY 1, 2, 3',
        (project,),
    )
    conn.execute(
        'INSERT INTO sum_photos (project_id, source, located, n) '
        'SELECT p.project_id, p.source, s.lat IS NOT NULL, count(*) FROM photos p '
        'JOIN photo_state s ON s.photo_key = p.photo_key WHERE p.project_id = %s GROUP BY 1, 2, 3',
        (project,),
    )
    conn.execute(
        'INSERT INTO photo_signals (photo_key, project_id, analyser_id, sharpness, exposure) '
        'SELECT photo_key, project_id, %s, (photo_key %% 100) / 100.0, 0.5 FROM photos '
        'WHERE project_id = %s AND photo_key %% 2 = 0 ORDER BY photo_key',
        (det, project),
    )
    conn.execute(
        'INSERT INTO text_lines (project_id, photo_key, analyser_id, seq, text, box_norm) '
        "SELECT project_id, photo_key, %s, 0, 'line ' || photo_key, '{0,0,1,1}'::real[] "
        'FROM photos WHERE project_id = %s ORDER BY photo_key',
        (det, project),
    )
    conn.execute(
        'INSERT INTO faces (project_id, photo_key, face_id, analyser_id, bbox, landmarks, det_score) '
        "SELECT project_id, photo_key, gen_random_uuid(), %s, '{0.1,0.1,0.3,0.3}'::real[], "
        "'{0.2,0.2,0.3,0.2,0.25,0.25,0.2,0.3,0.3,0.3}'::real[], 0.9 FROM photos "
        'WHERE project_id = %s AND photo_key %% 4 = 0 ORDER BY photo_key',
        (det, project),
    )
    conn.execute(
        'INSERT INTO media_tracks (project_id, source_kind, file_name, start_utc, end_utc, n_points, '
        'min_lat, min_lon, max_lat, max_lon, simplified, policy_applied) '
        "SELECT %s, 'gpx_file', 'span-' || g || '.gpx', TIMESTAMPTZ '2020-01-01' + g * interval '6 hours', "
        "TIMESTAMPTZ '2020-01-01' + g * interval '6 hours' + interval '1 hour', 1, 40, 10, 41, 11, "
        "'[]', 'store' FROM generate_series(1, %s) AS g ORDER BY g",
        (project, TRACKS),
    )
    conn.execute(
        'INSERT INTO face_state (face_key, project_id, person_entity_key, person_state) '
        'SELECT f.face_key, f.project_id, (SELECT min(entity_key) FROM entities WHERE project_id = %s '
        "AND kind = 'keyword'), 'assigned' FROM faces f WHERE f.project_id = %s ORDER BY f.face_key",
        (project, project),
    )


def library_photos_recipe(conn: Any, handle: Mapping[str, Any]) -> dict[str, Any]:
    """The library of the parent seed and its neighbour with this lane's tables added; the handle is the
    parent's (the library's id)."""
    det = analyser(conn)
    projects = [
        r[0]
        for r in conn.execute(
            'SELECT project_id FROM photos GROUP BY project_id HAVING count(*) > %s', (BIG,)
        )
    ]
    with seed.unchecked_loading(conn):
        for each in projects:
            _extras(conn, each, det)
    seed.vacuum(
        conn, 'analysis_ledger', 'sum_timeline', 'sum_photos', 'photo_signals', 'text_lines',
        'faces', 'face_state', 'media_tracks',
    )  # fmt: skip
    return dict(handle)


LIBRARY_PHOTOS_SEED = Seed(library_photos_recipe, on=seed.LIBRARY_SEED)
"""The library with the tables of lane L-A2 added, on :data:`_library_seed.LIBRARY_SEED`: the modules that
read them declare ``Seed(_extras, on=LIBRARY_PHOTOS_SEED)``."""
