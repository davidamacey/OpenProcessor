"""The world of the analyst plan tests and the isolation tests: two libraries of one shape beside each other.

Each has photos with one plate box each, a word-search copy that holds look-alike keys, and videos with three vehicle
tracks that each read a plate. The plates of photos and videos draw on one set of folds, so one plate is seen in both,
and one in seventeen has a look-alike twin. Synthetic data only."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

from _library_seed import library_state
from _plan_seed import library, neighbour, photos_only
from _research_seed import make_project
from _storage_seed import analyser
from fixtures.seed_cache import Seed


if TYPE_CHECKING:
    import psycopg


ROWS = 30_000
VIDEOS = 3_000
TRACKS = 3
FOLDS = 3_000
SMALL = 300
"""Rows a keyed read may touch: a plate is seen in ten to a hundred pictures here, and a page is fifty."""
WHERE = ['s.project_id = :flt0']
LOOK = 'AB0007'
"""A fold with a look-alike twin (``ABOOO7``): ``item_key % 17 = 0`` writes the twin."""


def _fold(expr: str) -> str:
    return f"'AB' || lpad(({expr} %% {FOLDS})::text, 4, '0')"


def _fill(conn: psycopg.Connection[Any], project: uuid.UUID, rows: int, videos: int) -> None:
    library(conn, project, rows)
    library_state(conn, project, rows)
    det_boxes = analyser(conn, 'detector', f'plans.plates.{project.hex[:6]}', '1')
    conn.execute(
        'INSERT INTO region_boxes (project_id, item_key, box_id, analyser_id, region_seq, bbox, state) '
        "SELECT project_id, item_key, 'b0', %s, 1, '{0.1,0.1,0.2,0.2}'::real[], 'accepted' FROM items "
        'WHERE project_id = %s',
        (det_boxes, project),
    )
    conn.execute(
        'INSERT INTO box_state (project_id, item_key, box_key, box_id, bbox, state, detector, text, text_fold, '
        "text_tier, ordinal) SELECT i.project_id, i.item_key, r.box_key, 'b0', '{0.1,0.1,0.2,0.2}'::real[], "
        "'accepted', 'det', f.t, f.t, 'confident', 0 FROM items i JOIN region_boxes r ON r.item_key = i.item_key "
        'CROSS JOIN LATERAL (SELECT CASE WHEN i.item_key %% 17 = 0 THEN '
        f"translate({_fold('i.item_key')}, '0', 'O') ELSE {_fold('i.item_key')} END AS t) f WHERE i.project_id = %s",
        (project,),
    )
    conn.execute(
        'INSERT INTO txt.item_box_text (item_key, project_id, folds, del_keys) SELECT item_key, project_id, '
        'txt.lookalike_key(text_fold), txt.deletion_keys(txt.lookalike_key(text_fold), 2) FROM box_state '
        'WHERE project_id = %s AND text_fold IS NOT NULL',
        (project,),
    )
    photos_only(conn, project, videos)
    conn.execute(
        'INSERT INTO photo_state (photo_key, project_id, taken_local, taken_utc, time_source, lat, lon, revision, '
        "updated_at, media_kind) SELECT p.photo_key, p.project_id, TIMESTAMP '2021-01-01' + n * interval '1 hour', "
        "TIMESTAMP '2021-01-01' + n * interval '1 hour', 'exif', 38.7 + (n %% 500) / 10000.0, -9.1 - (n %% 500) / 10000.0, "
        "1, now(), 'video' FROM (SELECT photo_key, project_id, row_number() OVER (ORDER BY photo_key) AS n FROM photos "
        'p WHERE project_id = %s AND NOT EXISTS (SELECT 1 FROM items i WHERE i.photo_key = p.photo_key)) p',
        (project,),
    )
    det = analyser(conn, 'video_objects', f'plans.objects.{project.hex[:6]}', '1')
    conn.execute(
        'INSERT INTO video_frames (project_id, photo_key, t_s, segment_no, still_key) SELECT s.project_id, s.photo_key, '
        "g * 2.0, 0, 'k/' || s.photo_key || '/' || g FROM photo_state s CROSS JOIN generate_series(1, %s) g "
        "WHERE s.project_id = %s AND s.media_kind = 'video'",
        (TRACKS, project),
    )
    conn.execute(
        'INSERT INTO video_still_boxes (project_id, photo_key, video_frame_key, source, ordinal, track_no, class_name, '
        "analyser_id, box, score) SELECT f.project_id, f.photo_key, f.video_frame_key, 'object', 0, (f.t_s / 2)::int, "
        "'car', %s, '{0.1,0.1,0.5,0.6}', 0.9 FROM video_frames f WHERE f.project_id = %s",
        (det, project),
    )
    conn.execute(
        'INSERT INTO video_still_boxes (project_id, photo_key, video_frame_key, source, ordinal, track_no, class_name, '
        'analyser_id, box, score, parent_still_box_key, text, text_fold, text_tier) SELECT o.project_id, o.photo_key, '
        "o.video_frame_key, 'region', 0, o.track_no, 'plate', %s, '{0.2,0.2,0.3,0.25}', 0.8, o.still_box_key, f.t, f.t, "
        f"'confident' FROM video_still_boxes o CROSS JOIN LATERAL (SELECT {_fold('(o.photo_key * 3 + o.track_no)')} AS t) f "
        "WHERE o.project_id = %s AND o.source = 'object'",
        (det, project),
    )
    conn.execute(
        'INSERT INTO video_object_tracks (project_id, photo_key, track_no, class_name, start_s, end_s, best_t_s, '
        'best_box, score, n_frames, start_utc, end_utc, best_lat, best_lon, best_still_box_key) SELECT o.project_id, '
        "o.photo_key, o.track_no, 'car', o.track_no * 2.0 - 1, o.track_no * 2.0 + 1, o.track_no * 2.0, o.box, 0.9, 5, "
        "s.taken_utc AT TIME ZONE 'UTC' + o.track_no * interval '2 seconds', "
        "s.taken_utc AT TIME ZONE 'UTC' + o.track_no * interval '4 seconds', s.lat, s.lon, o.still_box_key "
        'FROM video_still_boxes o JOIN photo_state s ON s.photo_key = o.photo_key WHERE o.project_id = %s '
        "AND o.source = 'object'",
        (project,),
    )


def _seed(conn: psycopg.Connection[Any]) -> dict[str, str]:
    conn.execute('SET jit = off')
    first = make_project(conn, f'vehan-{uuid.uuid4().hex[:8]}')
    _fill(conn, first, ROWS, VIDEOS)
    second = make_project(conn, f'vehan-{uuid.uuid4().hex[:8]}')
    _fill(conn, second, ROWS // 10, VIDEOS // 10)
    neighbour(conn, ROWS // 10)
    for table in (
        'photos',
        'photo_state',
        'items',
        'box_state',
        'video_frames',
        'video_still_boxes',
        'video_object_tracks',
    ):
        conn.execute(f'ANALYZE {table}')
    conn.execute('ANALYZE txt.item_box_text')
    row = conn.execute(
        'SELECT photo_key FROM photo_state WHERE project_id = %s AND media_kind = $$video$$ ORDER BY photo_key LIMIT 1',
        (first,),
    ).fetchone()
    if row is None:
        msg = 'the world has no video'
        raise RuntimeError(msg)
    video = row[0]
    return {'project': str(first), 'other': str(second), 'video': str(video)}


PG_SEED = Seed(
    _seed,
    defer_foreign_keys=(
        'photos',
        'items',
        'item_state',
        'photo_state',
        'box_state',
        'video_frames',
        'video_still_boxes',
        'video_object_tracks',
        'txt.item_box_text',
    ),
)
