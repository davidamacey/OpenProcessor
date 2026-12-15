"""Plans of the redaction reads Q11 (a page of photos) and Q13 (one video), as the application role (pending the wave
run: needs PostgreSQL 18).

Two projects of the same size (``ROWS`` photos, one item, one face and one plate box each) side by side, so a project
filter is selective; the first ``VIDEOS`` photos of each also hold a ``library_videos`` row with a poster time, and the
first of them is one long video: ``FRAMES`` sampled frames with ``FACES_PER_FRAME`` faces each, ``TRACKS`` vehicle
tracks with their per-sample boxes and best stills, and a plate box inside each best still. Every statement is the one
the code sends (``src.db.repos.redact_box_reads``), explained with ``EXPLAIN (ANALYZE, FORMAT JSON)`` as the application
role bound to the first project. Pass rule: the plan names the index plan 15 names and the rows it reads stay a small
multiple of the rows it returns (a page is ``PAGE`` photos).
"""

from __future__ import annotations

import json
import re
import uuid
from typing import TYPE_CHECKING, Any

import _storage_seed as seed
import psycopg
import pytest
from _app_plan import rows_read
from _item_read_support import new_project, seed_items
from _site_plan import plan_tree

from src.config.library_plates import VEHICLE_CLASSES
from src.db.repos import outbound_copies as copies, redact_box_reads as reads


if TYPE_CHECKING:
    from collections.abc import Iterator

pytestmark = pytest.mark.db

ROWS = 20_000
PAGE = 200
VIDEOS = 200
FRAMES = 900
FACES_PER_FRAME = 3
TRACKS = 300
OTHER_FRAMES = 30
OTHER_TRACKS = 3
SMALL = 40 * PAGE
"""Rows a page read may touch: a few per photo."""
TRACK_INDEXES = 'video_object_tracks_pkey|pk_video_object_tracks|ix_video_object_tracks_class'
"""The primary key, or the class index read as a skip scan over its class column (PostgreSQL 18 B-tree skip scan:
the project and the photo keys are its index condition); the ``rows_read`` bound of each test is what separates
either from a read of the project's tracks."""


class World:
    def __init__(
        self, a: uuid.UUID, clip: int, videos: list[int], photos: list[int], still: int
    ) -> None:
        self.a, self.clip, self.videos, self.photos, self.still = a, clip, videos, photos, still


def _seed(conn: psycopg.Connection[Any], project: uuid.UUID) -> dict[str, Any]:
    seed_items(conn, project, ROWS)
    conn.execute(
        "UPDATE item_state SET detector_class_name = 'car' WHERE project_id = %s", (project,)
    )
    conn.execute(
        'INSERT INTO box_state (project_id, item_key, box_id, bbox, state, score, detector, ordinal) '
        "SELECT project_id, item_key, 'b0', '{0.1,0.7,0.2,0.75}', 'accepted', 0.9, 'plate_detector', 0 "
        'FROM items WHERE project_id = %s',
        (project,),
    )
    face_analyser = seed.analyser(conn, 'face_detector', 'plans.faces', '1')
    object_analyser = seed.analyser(conn, 'video_objects', 'plans.objects', '1')
    conn.execute(
        'INSERT INTO faces (project_id, photo_key, face_id, analyser_id, bbox) '
        "SELECT project_id, photo_key, gen_random_uuid(), %s, '{0.4,0.4,0.6,0.6}' FROM photos WHERE project_id = %s",
        (face_analyser, project),
    )
    keys = [
        r[0]
        for r in conn.execute(
            'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key', (project,)
        )
    ]
    videos = keys[:VIDEOS]
    conn.execute(
        'INSERT INTO library_videos (project_id, photo_key, content_key, path, size_bytes, poster_t_s) '
        "SELECT project_id, photo_key, 'ck-' || photo_key, 'clip.mov', 1000, 2 FROM photos "
        'WHERE project_id = %s AND photo_key = ANY(%s)',
        (project, videos),
    )
    clip = videos[0]
    conn.execute(
        'INSERT INTO video_frames (project_id, photo_key, t_s, segment_no) '
        'SELECT %s, %s, g * 2.0, 0 FROM generate_series(0, %s) g',
        (project, clip, FRAMES - 1),
    )
    conn.execute(
        'INSERT INTO faces (project_id, photo_key, face_id, analyser_id, bbox, video_frame_key, track_no) '
        "SELECT %s, %s, gen_random_uuid(), %s, '{0.4,0.4,0.6,0.6}', f.video_frame_key, n "
        'FROM video_frames f, generate_series(1, %s) n WHERE f.photo_key = %s',
        (project, clip, face_analyser, FACES_PER_FRAME, clip),
    )
    still_frame = seed.scalar(
        conn,
        'SELECT video_frame_key FROM video_frames WHERE photo_key = %s ORDER BY t_s LIMIT 1',
        (clip,),
    )
    parent = seed.scalar(
        conn,
        'INSERT INTO video_still_boxes (project_id, photo_key, video_frame_key, source, ordinal, track_no, '
        "class_name, analyser_id, box, score) VALUES (%s, %s, %s, 'object', 0, 1, 'car', %s, "
        "'{0.1,0.1,0.5,0.6}', 0.9) RETURNING still_box_key",
        (project, clip, still_frame, object_analyser),
    )
    conn.execute(
        'INSERT INTO video_still_boxes (project_id, photo_key, video_frame_key, source, ordinal, track_no, '
        "class_name, analyser_id, box, score, parent_still_box_key) VALUES (%s, %s, %s, 'region', 0, 1, "
        "'plate', %s, '{0.2,0.5,0.3,0.55}', 0.8, %s)",
        (project, clip, still_frame, object_analyser, parent),
    )
    conn.execute(
        'INSERT INTO video_object_tracks (project_id, photo_key, track_no, class_name, start_s, end_s, best_t_s, '
        "best_box, score, n_frames, sample_boxes, best_still_box_key) SELECT %s, p.photo_key, n, 'car', 0, 1800, "
        "2, '{0.1,0.1,0.5,0.6}', 0.9, 3, '{0,0.1,0.1,0.5,0.6,2,0.1,0.1,0.5,0.6}'::real[], %s "
        'FROM photos p, generate_series(1, %s) n WHERE p.photo_key = %s',
        (project, parent, TRACKS, clip),
    )
    # The other videos hold a few frames, an object box on each and a few tracks of many classes: without them a
    # table of a few rows is read whole by any plan, and no plan test of it names an index.
    conn.execute(
        'INSERT INTO video_frames (project_id, photo_key, t_s, segment_no) '
        'SELECT %s, k, g * 2.0, 0 FROM unnest(%s::bigint[]) k, generate_series(0, %s) g',
        (project, videos[1:], OTHER_FRAMES - 1),
    )
    conn.execute(
        'INSERT INTO video_still_boxes (project_id, photo_key, video_frame_key, source, ordinal, track_no, '
        "class_name, analyser_id, box, score) SELECT %s, photo_key, video_frame_key, 'object', 0, 1, 'car', %s, "
        "'{0.1,0.1,0.5,0.6}', 0.9 FROM video_frames WHERE project_id = %s AND photo_key <> %s",
        (project, object_analyser, project, clip),
    )
    conn.execute(
        'INSERT INTO video_object_tracks (project_id, photo_key, track_no, class_name, start_s, end_s, best_t_s, '
        "best_box, score, n_frames) SELECT %s, k, n, 'class' || (k + n) %% 25, 0, 60, 2, '{0.1,0.1,0.5,0.6}', 0.9, 3 "
        'FROM unnest(%s::bigint[]) k, generate_series(1, %s) n',
        (project, videos[1:], OTHER_TRACKS),
    )
    conn.execute(
        'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
        "SELECT photo_key, project_id, k, %s, 'done' FROM photos, unnest(%s::text[]) k WHERE project_id = %s",
        (face_analyser, ['face_detector', 'plate_boxes', 'plate_read'], project),
    )
    return {'clip': clip, 'videos': videos, 'photos': keys[VIDEOS : VIDEOS + PAGE], 'still': parent}


@pytest.fixture(scope='module')
def world(pg: Any) -> Iterator[tuple[psycopg.Connection[Any], World]]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        a, b = new_project(conn), new_project(conn)
        found = _seed(conn, a)
        _seed(conn, b)
        for table in (
            'photos',
            'items',
            'item_state',
            'box_state',
            'faces',
            'library_videos',
            'video_frames',
            'video_still_boxes',
            'video_object_tracks',
            'analysis_ledger',
        ):
            conn.execute(f'VACUUM ANALYZE {table}')  # nosec B608  fixed names
        yield conn, World(a, found['clip'], found['videos'], found['photos'], found['still'])


def _psycopg(statement: Any) -> str:
    return re.sub(r'(?<!:):(\w+)', r'%(\1)s', str(statement))


def _nodes(node: dict[str, Any]) -> Iterator[dict[str, Any]]:
    yield node
    for child in node.get('Plans', []):
        yield from _nodes(child)


def _uses(plan: dict[str, Any], index: str, table: str) -> None:
    names = {n['Index Name'] for n in _nodes(plan) if 'Index Name' in n}
    assert any(re.search(index, name) for name in names), json.dumps(plan)[:700]
    scans = [
        n for n in _nodes(plan) if n['Node Type'] == 'Seq Scan' and n.get('Relation Name') == table
    ]
    assert not scans, f'a sequential scan of {table}: {json.dumps(plan)[:700]}'


def test_the_ledger_rows_of_a_page_are_read_by_the_primary_key(world: Any) -> None:
    conn, w = world
    plan = plan_tree(
        conn,
        _psycopg(reads.LEDGER_SQL),
        {'project': w.a, 'keys': w.photos, 'kinds': ['face_detector', 'plate_boxes', 'plate_read']},
        project=w.a,
    )
    _uses(plan, 'analysis_ledger_pkey|pk_analysis_ledger', 'analysis_ledger')
    assert rows_read(plan, 'analysis_ledger') <= SMALL


def test_q18_a_videos_ledger_stamp_reads_its_rows_by_the_primary_key(world: Any) -> None:
    """Q18 (plan 15 section 4.10): one video's ledger rows, the stamp a video copy is checked against."""
    conn, w = world
    plan = plan_tree(
        conn, _psycopg(copies.LEDGER_SQL), {'project': w.a, 'photo': w.photos[0]}, project=w.a
    )
    _uses(plan, 'analysis_ledger_pkey|pk_analysis_ledger', 'analysis_ledger')
    assert rows_read(plan, 'analysis_ledger') <= 10


def test_the_videos_among_a_page_are_read_by_their_photo_key(world: Any) -> None:
    conn, w = world
    plan = plan_tree(
        conn,
        _psycopg(reads.VIDEOS_SQL),
        {'project': w.a, 'keys': w.photos + w.videos[:20], 'default_step': 2.0},
        project=w.a,
    )
    _uses(plan, 'uq_library_videos_photo', 'library_videos')
    assert rows_read(plan, 'library_videos') <= SMALL


def test_a_pages_faces_are_read_by_the_photo_key_index(world: Any) -> None:
    conn, w = world
    plan = plan_tree(
        conn, _psycopg(reads.PHOTO_FACES_SQL), {'project': w.a, 'keys': w.photos}, project=w.a
    )
    _uses(plan, 'ix_faces_photo_key', 'faces')
    assert rows_read(plan, 'faces') <= SMALL


def test_a_pages_plate_boxes_are_read_by_the_items_of_its_photos(world: Any) -> None:
    conn, w = world
    plan = plan_tree(
        conn,
        _psycopg(reads.PHOTO_PLATES_SQL),
        {'project': w.a, 'keys': w.photos, 'classes': list(VEHICLE_CLASSES)},
        project=w.a,
    )
    _uses(plan, 'ix_item_state_photo_rank', 'item_state')
    _uses(plan, 'uq_box_state_item_box', 'box_state')
    assert rows_read(plan, 'box_state') <= SMALL


def test_the_poster_faces_of_a_page_of_videos_are_read_by_frame(world: Any) -> None:
    conn, w = world
    plan = plan_tree(
        conn,
        _psycopg(reads.POSTER_FACES_SQL),
        {'project': w.a, 'keys': w.videos[:PAGE]},
        project=w.a,
    )
    _uses(plan, 'uq_video_frames_time', 'video_frames')
    assert rows_read(plan, 'faces') <= SMALL


def test_the_tracks_over_a_posters_time_are_read_by_the_primary_key(world: Any) -> None:
    conn, w = world
    plan = plan_tree(
        conn,
        _psycopg(reads.POSTER_TRACKS_SQL),
        {'project': w.a, 'keys': w.videos[:PAGE], 'classes': list(VEHICLE_CLASSES), 'tol': 0.001},
        project=w.a,
    )
    _uses(plan, TRACK_INDEXES, 'video_object_tracks')
    assert rows_read(plan, 'video_object_tracks') <= 2 * TRACKS + SMALL


def test_the_best_stills_and_their_plate_boxes_are_read_by_key_and_the_parent_index(
    world: Any,
) -> None:
    conn, w = world
    plan = plan_tree(
        conn, _psycopg(reads.BEST_STILLS_SQL), {'project': w.a, 'keys': [w.still]}, project=w.a
    )
    _uses(
        plan,
        'video_still_boxes_pkey|pk_video_still_boxes|ix_video_still_boxes_parent',
        'video_still_boxes',
    )
    assert rows_read(plan, 'video_still_boxes') <= SMALL


def test_a_videos_frames_from_a_time_are_read_in_order_by_the_unique_time_index(world: Any) -> None:
    conn, w = world
    plan = plan_tree(
        conn,
        _psycopg(reads.FRAMES_SQL),
        {'project': w.a, 'key': w.clip, 'from_s': 600.0, 'cap': reads.FRAMES_PER_PAGE + 1},
        project=w.a,
    )
    _uses(plan, 'uq_video_frames_time', 'video_frames')
    assert rows_read(plan, 'video_frames') <= reads.FRAMES_PER_PAGE + 1


def test_the_faces_of_a_range_of_frames_are_read_through_the_frame_key(world: Any) -> None:
    conn, w = world
    plan = plan_tree(
        conn,
        _psycopg(reads.FRAME_FACES_SQL),
        {
            'project': w.a,
            'key': w.clip,
            'from_s': 0.0,
            'to_s': 1798.0,
            'cap': reads.FACE_ROWS_CAP + 1,
        },
        project=w.a,
    )
    _uses(plan, 'uq_video_frames_time', 'video_frames')
    assert rows_read(plan, 'faces') <= FRAMES * FACES_PER_FRAME + SMALL


def test_the_tracks_that_overlap_a_page_are_the_videos_own_rows(world: Any) -> None:
    conn, w = world
    plan = plan_tree(
        conn,
        _psycopg(reads.VIDEO_TRACKS_SQL),
        {
            'project': w.a,
            'key': w.clip,
            'classes': list(VEHICLE_CLASSES),
            'from_s': 0.0,
            'to_s': 1798.0,
        },
        project=w.a,
    )
    _uses(plan, TRACK_INDEXES, 'video_object_tracks')
    assert rows_read(plan, 'video_object_tracks') <= TRACKS + 10


# --- Q11f: the faces and tracks of a page of video frames named by (photo key, time) (pending the wave run) ------


def _frames(w: World) -> tuple[list[int], list[float]]:
    """Three frames of the long video and the first frame of forty other videos: the kept stills of a page."""
    pairs = [(w.clip, 0.0), (w.clip, 600.0), (w.clip, 1200.0), *[(k, 2.0) for k in w.videos[1:41]]]
    return [k for k, _ in pairs], [t for _, t in pairs]


def _frame_params(w: World, keys: list[int], times: list[float]) -> dict[str, Any]:
    return {
        'project': w.a,
        'keys': keys,
        'times': times,
        'lows': [t - 0.001 for t in times],
        'highs': [t + 0.001 for t in times],
    }


def test_q11f_the_faces_of_a_page_of_frames_are_read_per_frame_by_the_unique_time_index(
    world: Any,
) -> None:
    conn, w = world
    keys, times = _frames(w)
    plan = plan_tree(
        conn, _psycopg(reads.FRAME_FACES_AT_SQL), _frame_params(w, keys, times), project=w.a
    )
    _uses(plan, 'uq_video_frames_time', 'video_frames')
    assert rows_read(plan, 'video_frames') <= 2 * len(keys)
    assert rows_read(plan, 'faces') <= len(keys) * FACES_PER_FRAME + SMALL


def test_q11f_the_tracks_over_the_time_of_a_page_of_frames_are_the_videos_own_rows(
    world: Any,
) -> None:
    conn, w = world
    keys, times = _frames(w)
    plan = plan_tree(
        conn,
        _psycopg(reads.FRAME_TRACKS_AT_SQL),
        {**_frame_params(w, keys, times), 'classes': list(VEHICLE_CLASSES)},
        project=w.a,
    )
    _uses(plan, TRACK_INDEXES, 'video_object_tracks')
    assert rows_read(plan, 'video_object_tracks') <= 3 * TRACKS + SMALL


# --- Q13m: the set form of Q13 and Q18 for the videos of a zip's slice (pending the wave run) -----------


def test_q13m_the_frames_of_a_slice_of_videos_are_read_per_key_by_the_unique_time_index(
    world: Any,
) -> None:
    conn, w = world
    plan = plan_tree(
        conn,
        _psycopg(reads.FRAMES_MANY_SQL),
        {'project': w.a, 'keys': w.videos[: reads.VIDEO_SLICE], 'cap': reads.FRAMES_PER_PAGE + 1},
        project=w.a,
    )
    _uses(plan, 'uq_video_frames_time', 'video_frames')
    assert rows_read(plan, 'video_frames') <= FRAMES + SMALL


def test_q13m_the_faces_of_a_slice_of_videos_are_read_per_key_through_the_frame_key(
    world: Any,
) -> None:
    conn, w = world
    plan = plan_tree(
        conn,
        _psycopg(reads.FRAME_FACES_MANY_SQL),
        {'project': w.a, 'keys': w.videos[: reads.VIDEO_SLICE], 'cap': reads.FACE_ROWS_CAP + 1},
        project=w.a,
    )
    _uses(plan, 'uq_video_frames_time', 'video_frames')
    assert rows_read(plan, 'faces') <= FRAMES * FACES_PER_FRAME + SMALL


def test_q13m_the_tracks_of_a_slice_of_videos_are_their_own_rows_by_the_primary_key(
    world: Any,
) -> None:
    conn, w = world
    plan = plan_tree(
        conn,
        _psycopg(reads.VIDEO_TRACKS_MANY_SQL),
        {
            'project': w.a,
            'keys': w.videos[: reads.VIDEO_SLICE],
            'classes': list(VEHICLE_CLASSES),
        },
        project=w.a,
    )
    _uses(plan, TRACK_INDEXES, 'video_object_tracks')
    assert rows_read(plan, 'video_object_tracks') <= TRACKS + SMALL


def test_q18m_the_ledger_rows_of_a_slice_of_videos_are_read_by_the_primary_key(world: Any) -> None:
    conn, w = world
    plan = plan_tree(
        conn,
        _psycopg(copies.LEDGER_MANY_SQL),
        {'project': w.a, 'keys': w.videos[: copies.CHUNK]},
        project=w.a,
    )
    _uses(plan, 'analysis_ledger_pkey|pk_analysis_ledger', 'analysis_ledger')
    assert rows_read(plan, 'analysis_ledger') <= SMALL
