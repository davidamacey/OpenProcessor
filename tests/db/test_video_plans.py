"""Plan tests of chapter 14's statements: no sequential scan of a large table (the frame).

Every plan runs as the application role (``_app_plan.app_explain``) on a database seeded at the
chapter's size: 500,000 photos, 50,000 videos, 5,000,000 video frames and 200,000 video faces.
Lane B14 appends V1 to V12 (the statements of the new tables and indexes); every lane that adds or
changes a statement appends one function for it (``INTERFACE.md`` sections 4 and 14: V13 to V17 are
the statements the chapter changes). A function names the statement, the index it must use and
the table it must not scan; run with ``OP_CH2_SEED_DATABASE`` set.
"""

from __future__ import annotations

import re
import uuid
from typing import Any

import pytest
from _app_plan import APP_ROLE
from _library9_frame import (
    assert_plan,
    explain,
    make_planner,
    named,
    psycopg_style,
    seeded_registry,
)
from _storage_seed import analyser

from src.db import vector_ddl
from src.db.repos import vector_search
from src.domain.embedding_spaces import Target


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

PHOTOS = 500_000
VIDEO_EVERY = 10
"""One photo in ten is a video: 50,000 of the 500,000."""
VIDEOS = PHOTOS // VIDEO_EVERY
FRAMES_PER_VIDEO = 100
"""A frame every second of a hundred-second clip: 5,000,000 frames."""
FACE_EVERY = 25
"""One frame in 25 holds a face: 200,000 video faces."""
TEXT_EVERY = 50
CAPTIONED_VIDEOS = 5_000
CUES = 20
OBJECT_CLASSES = ('car', 'person', 'dog', 'bike', 'tree', 'boat', 'bus', 'cat', 'horse', 'plane')
SEEDED, seeded = seeded_registry()
planner = pytest.fixture(scope='module', name='planner')(make_planner(SEEDED))


def _video_key(base: int, v: int) -> str:
    """The SQL for the ``photo_key`` of video ``v`` (the plan frame writes keys by hand, no photo row)."""
    return f'{base} + {v} * {VIDEO_EVERY}'


@seeded('photo_state')
def _photo_states(conn: Any, project: uuid.UUID, base: int) -> None:
    """500,000 photos in time order, one in ten a video."""
    conn.execute(
        'INSERT INTO photo_state (photo_key, project_id, taken_local, revision, updated_at, media_kind) '
        "SELECT %(base)s + g, %(p)s, TIMESTAMP '2015-01-01' + g * interval '10 minutes', 1, now(), "
        "CASE WHEN g %% %(every)s = 0 THEN 'video' ELSE 'photo' END FROM generate_series(1, %(n)s) g",
        {'p': project, 'base': base, 'n': PHOTOS, 'every': VIDEO_EVERY},
    )


@seeded('photos')
def _photos(conn: Any, project: uuid.UUID, base: int) -> None:
    """The catalogue rows of the same photos (one in ten a video), keys as ``photo_state`` holds them."""
    conn.execute(
        'INSERT INTO photos (photo_key, project_id, image_id, imohash, storage_key, size_bytes, width, height, '
        'frame, decode_route, source, media_kind) OVERRIDING SYSTEM VALUE SELECT %(base)s + g, %(p)s, '
        "gen_random_uuid(), decode(repeat('00', 16), 'hex'), 'p/' || g, 10, 640, 480, 1, 'gpu', 'test', "
        "CASE WHEN g %% %(every)s = 0 THEN 'video' ELSE 'photo' END FROM generate_series(1, %(n)s) g",
        {'p': project, 'base': base, 'n': PHOTOS, 'every': VIDEO_EVERY},
    )


@seeded('analysis_ledger')
def _ledger(conn: Any, project: uuid.UUID, base: int) -> None:
    """A done ``face_detector`` row for every second photo, a failed one for every hundredth."""
    conn.execute(
        'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
        "SELECT %(base)s + g, %(p)s, 'face_detector', %(a)s, CASE WHEN g %% 100 = 0 THEN 'failed' ELSE 'done' END "
        'FROM generate_series(2, %(n)s, 2) g',
        {'p': project, 'base': base, 'n': PHOTOS, 'a': analyser(conn)},
    )


@seeded('analysis_ledger')
def _video_ledger(conn: Any, project: uuid.UUID, base: int) -> None:
    """The ``video_analysis`` row of every video: pending for one in five (10,000), failed (refused) for one
    in a hundred, done for the rest."""
    conn.execute(
        'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state, reason) '
        "SELECT %(base)s + v * %(every)s, %(p)s, 'video_analysis', %(a)s, "
        "CASE WHEN v %% 100 = 0 THEN 'failed' WHEN v %% 5 = 0 THEN 'pending' ELSE 'done' END, "
        "CASE WHEN v %% 100 = 0 THEN 'video_codec' END "
        'FROM generate_series(1, %(n)s) v',
        {'p': project, 'base': base, 'n': VIDEOS, 'every': VIDEO_EVERY, 'a': analyser(conn)},
    )


@seeded('jobs')
def _analysis_jobs(conn: Any, project: uuid.UUID, base: int) -> None:
    """The analysis jobs of the last hour (completed, with their media seconds) among a busy table of other jobs."""
    conn.execute(
        'INSERT INTO jobs (project_id, kind, queue, status, max_queue_wait, requested_by, finished_at, '
        'created_at, result) '
        "SELECT %(p)s, CASE WHEN g %% 10 = 0 THEN 'library_video_analyse' ELSE 'library_places' END, "
        "'library', 'completed', interval '1 hour', 'system', now() - g * interval '10 seconds', "
        "now() - g * interval '10 seconds', jsonb_build_object('media_s', 60.0) "
        'FROM generate_series(1, 20000) g',
        {'p': project},
    )


@seeded('library_videos')
def _videos(conn: Any, project: uuid.UUID, base: int) -> None:
    conn.execute(
        'INSERT INTO library_videos (project_id, content_key, path, size_bytes, photo_key, analysed_at) '
        "SELECT %(p)s, %(base)s || '-' || v, 'v' || v || '.mp4', 1000 + v, %(base)s + v * %(every)s, now() "
        'FROM generate_series(1, %(n)s) v',
        {'p': project, 'base': base, 'n': VIDEOS, 'every': VIDEO_EVERY},
    )


@seeded('video_frames')
def _frames(conn: Any, project: uuid.UUID, base: int) -> None:
    """100 frames of each video, a second apart, in video order (the table is append-only in time)."""
    conn.execute(
        'INSERT INTO video_frames (project_id, photo_key, t_s, segment_no, quality, motion, faces, has_text, '
        'still_key) SELECT %(p)s, %(base)s + v * %(every)s, f, f / 20, (f %% 10) / 10.0, (f %% 7) / 7.0, '
        'CASE WHEN f %% %(face)s = 0 THEN 1 ELSE 0 END, f %% %(text)s = 0, '
        "CASE WHEN f %% 10 = 0 THEN 'derived/still/' || v || '/' || f END "
        'FROM generate_series(1, %(n)s) v CROSS JOIN generate_series(1, %(per)s) f ORDER BY v, f',
        {
            'p': project,
            'base': base,
            'n': VIDEOS,
            'per': FRAMES_PER_VIDEO,
            'every': VIDEO_EVERY,
            'face': FACE_EVERY,
            'text': TEXT_EVERY,
        },
    )


@seeded('faces')
def _faces(conn: Any, project: uuid.UUID, base: int) -> None:
    """200,000 faces, one on every 25th frame; four of five have a track number."""
    conn.execute(
        'INSERT INTO faces (project_id, photo_key, face_id, analyser_id, bbox, video_frame_key, track_no) '
        "SELECT project_id, photo_key, gen_random_uuid(), %(a)s, '{0.1,0.1,0.4,0.5}', video_frame_key, "
        'CASE WHEN (video_frame_key / %(face)s) %% 5 = 0 THEN NULL ELSE t_s::int / %(face)s END '
        'FROM video_frames WHERE project_id = %(p)s AND faces = 1 ORDER BY video_frame_key',
        {'p': project, 'a': analyser(conn), 'face': FACE_EVERY},
    )


@seeded('video_face_tracks')
def _face_tracks(conn: Any, project: uuid.UUID, base: int) -> None:
    conn.execute(
        'INSERT INTO video_face_tracks (project_id, photo_key, track_no, start_s, end_s, exemplar_face_key, '
        'n_faces) SELECT f.project_id, f.photo_key, f.track_no, min(v.t_s), max(v.t_s), min(f.face_key), '
        'count(*) FROM faces f JOIN video_frames v ON v.video_frame_key = f.video_frame_key '
        'WHERE f.project_id = %(p)s AND f.track_no IS NOT NULL GROUP BY f.project_id, f.photo_key, f.track_no',
        {'p': project},
    )


@seeded('text_lines')
def _text_lines(conn: Any, project: uuid.UUID, base: int) -> None:
    conn.execute(
        'INSERT INTO text_lines (project_id, photo_key, analyser_id, seq, text, box_norm, video_frame_key) '
        "SELECT project_id, photo_key, %(a)s, 0, 'sign ' || (video_frame_key %% 1000), "
        "'{0.1,0.1,0.4,0.2}', video_frame_key FROM video_frames WHERE project_id = %(p)s AND has_text "
        'ORDER BY video_frame_key',
        {'p': project, 'a': analyser(conn)},
    )


@seeded('video_object_tracks')
def _object_tracks(conn: Any, project: uuid.UUID, base: int) -> None:
    """Three tracks in each video, the class by the track's number among ten."""
    classes = '{' + ','.join(OBJECT_CLASSES) + '}'
    conn.execute(
        'INSERT INTO video_object_tracks (project_id, photo_key, track_no, class_name, start_s, end_s, '
        'best_t_s, best_box, score, n_frames) SELECT %(p)s, %(base)s + v * %(every)s, t, '
        "(%(classes)s::text[])[1 + (v + t) %% 10], t, t + 30, t + 10, '{0.1,0.1,0.5,0.6}', 0.9, 30 "
        'FROM generate_series(1, %(n)s) v CROSS JOIN generate_series(1, 3) t ORDER BY v, t',
        {'p': project, 'base': base, 'n': VIDEOS, 'every': VIDEO_EVERY, 'classes': classes},
    )


@seeded('video_captions')
def _captions(conn: Any, project: uuid.UUID, base: int) -> None:
    conn.execute(
        'INSERT INTO video_captions (project_id, photo_key, source, language, label, vtt_key, cue_count) '
        "SELECT %(p)s, %(base)s + v * %(every)s, 'embedded', 'en', 'English', 'derived/vtt/' || v, %(cues)s "
        'FROM generate_series(1, %(n)s) v',
        {'p': project, 'base': base, 'n': CAPTIONED_VIDEOS, 'every': VIDEO_EVERY, 'cues': CUES},
    )


TRANSCRIPT_VIDEOS = 2_000
"""Videos with an OpenTranscribe transcript: a ``speech`` row, three cues and a ``video_transcript`` ledger row."""


@seeded('video_captions')
def _speech_captions(conn: Any, project: uuid.UUID, base: int) -> None:
    conn.execute(
        'INSERT INTO video_captions (project_id, photo_key, source, language, label, vtt_key, cue_count, '
        'external_ref) '
        "SELECT %(p)s, %(base)s + v * %(every)s, 'speech', 'en', 'Transcript', 'derived/vtt/s' || v, 3, "
        "'00000000-0000-4000-8000-' || lpad(v::text, 12, '0') "
        'FROM generate_series(1, %(n)s) v',
        {'p': project, 'base': base, 'n': TRANSCRIPT_VIDEOS, 'every': VIDEO_EVERY},
    )


@seeded('video_caption_text')
def _speech_cues(conn: Any, project: uuid.UUID, base: int) -> None:
    conn.execute(
        'INSERT INTO video_caption_text (caption_key, project_id, seq, start_s, end_s, text, speaker) '
        "SELECT c.caption_key, %(p)s, s, s, s + 1, 'words ' || s, CASE WHEN s = 0 THEN 'Ana' ELSE 'Speaker 2' END "
        "FROM video_captions c, generate_series(0, 2) s WHERE c.project_id = %(p)s AND c.source = 'speech'",
        {'p': project},
    )


@seeded('analysis_ledger')
def _transcript_ledger(conn: Any, project: uuid.UUID, base: int) -> None:
    """The ``video_transcript`` row of the first 2,000 videos: waiting for OpenTranscribe for one in seven, done
    for the rest; the other videos have none (the sweep's list of videos to send)."""
    conn.execute(
        'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state, reason) '
        "SELECT %(base)s + v * %(every)s, %(p)s, 'video_transcript', %(a)s, "
        "CASE WHEN v %% 7 = 0 THEN 'pending' ELSE 'done' END, CASE WHEN v %% 7 = 0 THEN 'submitted' END "
        'FROM generate_series(1, %(n)s) v',
        {
            'p': project,
            'base': base,
            'n': TRANSCRIPT_VIDEOS,
            'every': VIDEO_EVERY,
            'a': analyser(conn),
        },
    )


@seeded('erasure_jobs')
def _transcript_erasures(conn: Any, project: uuid.UUID, base: int) -> None:
    """3,000 finished erasure rows of the project, one in sixty still holding an OpenTranscribe file."""
    conn.execute(
        'INSERT INTO erasure_jobs (project_id, subject_kind, state, pending_files) '
        "SELECT %(p)s, 'photo', 'done', CASE WHEN g %% 60 = 0 THEN ARRAY['transcript:00000000-0000-4000-8000-' "
        "|| lpad(g::text, 12, '0'), 'derived:abc'] ELSE '{}'::text[] END FROM generate_series(1, 3000) g",
        {'p': project},
    )


@seeded('video_highlights')
def _highlights(conn: Any, project: uuid.UUID, base: int) -> None:
    conn.execute(
        'INSERT INTO video_highlights (project_id, photo_key, start_s, end_s, score, reasons, method) '
        "SELECT %(p)s, %(base)s + v * %(every)s, 10, 20, ((v * 7919) %% 10007) / 10007.0, '{faces,motion}', "
        "'rubric_v1' FROM generate_series(1, %(n)s) v",
        {'p': project, 'base': base, 'n': VIDEOS, 'every': VIDEO_EVERY},
    )


@pytest.fixture(scope='module')
def world(planner: tuple[Any, dict[str, Any]]) -> tuple[Any, dict[str, Any]]:
    """``(connection, params)``: the frame's project plus rows the statements are aimed at, found in the data."""
    conn, params = planner
    project = params['p']

    def column(query: str, *args: Any) -> list[Any]:
        return [r[0] for r in conn.execute(query, args)]

    videos = column(
        'SELECT photo_key FROM library_videos WHERE project_id = %s ORDER BY photo_key LIMIT 50',
        project,
    )
    return conn, {
        **params,
        'video': videos[0],
        'videos': videos,
        'frames': column(
            'SELECT video_frame_key FROM video_frames WHERE photo_key = %s ORDER BY t_s LIMIT 50',
            videos[0],
        ),
        'text_frames': column(
            'SELECT video_frame_key FROM video_frames WHERE project_id = %s AND has_text '
            'ORDER BY video_frame_key LIMIT 50',
            project,
        ),
        'faces': column(
            'SELECT exemplar_face_key FROM video_face_tracks WHERE project_id = %s '
            'ORDER BY photo_key LIMIT 50',
            project,
        ),
        'after': conn.execute(
            'SELECT max(photo_key) FROM library_videos WHERE project_id = %s', (project,)
        ).fetchone()[0],
        'period_from': '2015-03-01',
        'period_to': '2015-04-01',
    }


def test_statement_1_the_videos_view_reads_the_partial_timeline_index_of_the_videos(world) -> None:
    conn, params = world
    assert_plan(
        conn,
        params,
        "SELECT photo_key FROM photo_state WHERE project_id = %(p)s AND media_kind = 'video' "
        'ORDER BY taken_local DESC NULLS LAST, photo_key DESC LIMIT 100',
        'photo_state',
        'ix_photo_state_videos',
    )


def test_statement_2_the_video_facts_of_a_page_of_photos_are_read_by_their_unique_key(
    world,
) -> None:
    conn, params = world
    assert_plan(
        conn,
        params,
        'SELECT photo_key, analysed_at, poster_t_s, duration_s FROM library_videos '
        'WHERE photo_key = ANY(%(videos)s)',
        'library_videos',
        'uq_library_videos_photo',
    )


def test_statement_3_a_videos_frames_in_time_order_are_one_range_of_the_unique_index(world) -> None:
    conn, params = world
    assert_plan(
        conn,
        params,
        'SELECT video_frame_key, t_s, quality FROM video_frames WHERE photo_key = %(video)s '
        'AND t_s BETWEEN 10 AND 40 ORDER BY t_s',
        'video_frames',
        'uq_video_frames_time',
    )


def test_statement_5_the_text_lines_of_a_set_of_moments_are_read_by_their_frame_key(world) -> None:
    conn, params = world
    assert_plan(
        conn,
        params,
        'SELECT line_key, video_frame_key, text FROM text_lines WHERE video_frame_key = ANY(%(text_frames)s)',
        'text_lines',
        'ix_text_lines_video_frame_key',
    )


def test_statement_6_the_tracks_of_a_video_are_read_by_the_primary_key(world) -> None:
    conn, params = world
    assert_plan(
        conn,
        params,
        'SELECT track_no, start_s, end_s, exemplar_face_key, n_faces FROM video_face_tracks '
        'WHERE photo_key = %(video)s ORDER BY track_no',
        'video_face_tracks',
        'pk_video_face_tracks',
    )


def test_statement_7_from_a_persons_faces_to_their_video_spans_reads_the_exemplar_index(
    world,
) -> None:
    conn, params = world
    assert_plan(
        conn,
        params,
        'SELECT photo_key, track_no, start_s, end_s FROM video_face_tracks '
        'WHERE exemplar_face_key = ANY(%(faces)s)',
        'video_face_tracks',
        'ix_video_face_tracks_exemplar',
    )


def test_statement_8_the_caption_tracks_of_a_video_are_read_by_the_unique_key(world) -> None:
    conn, params = world
    assert_plan(
        conn,
        params,
        'SELECT caption_key, source, language, label, cue_count FROM video_captions '
        'WHERE photo_key = %(video)s',
        'video_captions',
        'uq_video_captions_track',
    )


def test_statement_10_the_highlight_of_a_page_of_videos_is_read_by_the_primary_key(world) -> None:
    conn, params = world
    assert_plan(
        conn,
        params,
        'SELECT photo_key, start_s, end_s, score, reasons FROM video_highlights '
        'WHERE photo_key = ANY(%(videos)s)',
        'video_highlights',
        'pk_video_highlights',
    )


def test_statement_12_a_video_frame_space_is_a_frame_space_and_its_exact_search_reads_vectors_by_key(
    world,
) -> None:
    """The space's table is made by the DDL of every space (the code ``v`` in its name; no index of its own
    beyond the primary key and the approximate index of gate B, as a frame space has); the search statement
    is :func:`vector_search.exact_sql`, the one the search runs."""
    conn, params = world
    project = params['p']
    lock_key = conn.execute('SELECT lock_key FROM projects WHERE id = %s', (project,)).fetchone()[0]
    table = vector_ddl.qualified(lock_key, 'video_frame', 'plan_space')
    for statement in vector_ddl.create_statements(
        lock_key, 'video_frame', 'plan_space', 8, app_role=APP_ROLE
    ):
        conn.execute(statement)
    conn.execute(
        f'INSERT INTO {table} (subject_key, project_id, input_rev, embedding) '  # nosec B608  validated name
        "SELECT video_frame_key, project_id, 0, '[0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1]'::halfvec "
        'FROM video_frames WHERE project_id = %s AND photo_key = ANY(%s)',
        (project, params['videos']),
    )
    conn.execute(f'ANALYZE {table}')  # nosec B608  validated name
    statement = psycopg_style(
        vector_search.exact_sql(Target.VIDEO_FRAME, table, 's.photo_key = :video', None)
    )
    found = explain(
        conn,
        statement,
        {
            'video': params['video'],
            'search_project': project,
            'flt_project': project,
            'search_vector': '[0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1]',
            'search_limit': 20,
        },
        project=project,
    )
    assert 'uq_video_frames_time' in found, found
    assert re.search(r'_pkey', found), found
    assert 'Seq Scan on video_frames' not in found, found
    assert not re.search(r'Seq Scan on v\d+_v_plan_space', found), found
    conn.execute(f'DROP TABLE {table}')  # nosec B608  validated name


def test_statement_18_the_videos_with_a_class_are_a_keyset_page_of_the_class_index(world) -> None:
    conn, params = world
    assert_plan(
        conn,
        params,
        'SELECT DISTINCT photo_key FROM video_object_tracks WHERE project_id = %(p)s '
        "AND class_name = 'car' AND photo_key < %(after)s ORDER BY photo_key DESC LIMIT 100",
        'video_object_tracks',
        'ix_video_object_tracks_class',
    )


def test_statement_19_the_object_tracks_of_a_video_are_read_by_the_primary_key(world) -> None:
    conn, params = world
    assert_plan(
        conn,
        params,
        'SELECT track_no, class_name, start_s, end_s, best_t_s, best_box, score FROM video_object_tracks '
        'WHERE photo_key = %(video)s ORDER BY track_no',
        'video_object_tracks',
        'pk_video_object_tracks',
    )


def test_statement_20_the_kept_stills_of_a_video_and_of_a_set_of_faces_use_the_unique_and_the_primary_key(
    world,
) -> None:
    conn, params = world
    assert_plan(
        conn,
        params,
        'SELECT video_frame_key, t_s, still_key FROM video_frames WHERE photo_key = %(video)s '
        'AND still_key IS NOT NULL ORDER BY t_s',
        'video_frames',
        'uq_video_frames_time',
    )
    assert_plan(
        conn,
        params,
        'SELECT video_frame_key, still_key FROM video_frames WHERE video_frame_key = ANY(%(frames)s)',
        'video_frames',
        'pk_video_frames',
    )


def test_statement_21_the_videos_along_a_track_walk_the_time_index_and_join_the_photo_and_its_state_by_key(
    world,
) -> None:
    """V14: the wire id is the photo's ``image_id``, the trash is the photo's state, both by primary key."""
    conn, params = world
    assert_plan(
        conn,
        params,
        'SELECT vp.image_id, v.path, v.start_utc, v.duration_s FROM library_videos v '
        'JOIN photos vp ON vp.photo_key = v.photo_key '
        'JOIN photo_state vs ON vs.photo_key = v.photo_key '
        "WHERE v.project_id = %(p)s AND vs.trashed_at IS NULL AND v.start_utc >= TIMESTAMPTZ '2015-01-01' "
        "AND v.start_utc <= TIMESTAMPTZ '2015-02-01' AND v.end_utc >= TIMESTAMPTZ '2015-01-02' "
        'ORDER BY v.start_utc, v.video_key LIMIT 51',
        'library_videos',
        'ix_library_videos_time',
    )


def test_statement_22_a_video_route_resolves_its_image_id_by_the_unique_photo_key_then_the_primary_keys(
    world,
) -> None:
    """The one resolver of every video route: ``uq_photos_image_id``, then the state and the facts."""
    conn, params = world
    image = conn.execute(
        'SELECT image_id FROM photos WHERE project_id = %s LIMIT 1', (params['p'],)
    ).fetchone()
    assert_plan(
        conn,
        {**params, 'image': image[0] if image else uuid.uuid4()},
        'SELECT v.video_key, v.photo_key, ph.image_id, v.path FROM photos ph '
        'JOIN photo_state s ON s.photo_key = ph.photo_key '
        'JOIN library_videos v ON v.photo_key = ph.photo_key '
        'WHERE ph.project_id = %(p)s AND ph.image_id = %(image)s AND s.trashed_at IS NULL',
        'photos',
        'uq_photos_image_id',
    )


def test_statement_23_the_duration_of_a_page_of_tiles_is_read_by_the_unique_photo_key(
    world,
) -> None:
    """The tile builder's left join to the video facts."""
    conn, params = world
    assert_plan(
        conn,
        params,
        'SELECT s.photo_key, lv.duration_s FROM photo_state s '
        'LEFT JOIN library_videos lv ON lv.photo_key = s.photo_key '
        'WHERE s.photo_key = ANY(%(videos)s) AND s.project_id = %(p)s',
        'library_videos',
        'uq_library_videos_photo',
    )


# --- the statements chapter 14 changes (lane L-VI1b): V13, V15 and V16 -------------------------


def _own(statement: Any) -> str:
    """A repository statement as the driver's ``%(name)s`` style, the text the product sends."""
    return psycopg_style(statement.text)


def test_v13_the_large_videos_list_walks_the_size_index_and_reads_each_trash_by_key(world) -> None:
    from src.db.repos.library_cleanup import _VIDEOS

    conn, params = world
    bound = {
        **params,
        'project': params['p'],
        'min_bytes': 0,
        'cu_cap': 10_001,
        'cu_up': 'store/%',
        'cu_fold': 'source/%',
    }
    assert_plan(conn, bound, _own(_VIDEOS), 'library_videos', 'ix_library_videos_size')
    assert_plan(conn, bound, _own(_VIDEOS), 'photo_state', 'pk_photo_state')


def test_v15_the_statistics_read_the_videos_through_their_photo_state_index(world) -> None:
    from src.db.repos.library_statistics import SHOWN_VIDEOS_SQL, VIDEOS_SQL

    conn, params = world
    bound = {**params, 'project': params['p']}
    assert_plan(conn, bound, _own(VIDEOS_SQL), 'photo_state', 'ix_photo_state_videos')
    assert_plan(conn, bound, _own(VIDEOS_SQL), 'library_videos', 'uq_library_videos_photo')
    assert_plan(conn, bound, _own(SHOWN_VIDEOS_SQL), 'photo_state', 'ix_photo_state_videos')


def test_v16_the_trash_counts_of_an_empty_read_the_trashed_photos_and_their_videos_by_index(
    world,
) -> None:
    import datetime as dt

    from src.db.repos.library_media_trash import _COUNTS
    from src.db.repos.library_trash import _COUNTS as PHOTO_COUNTS, _EXPIRED

    conn, params = world
    bound = {**params, 'w': dt.datetime.now(dt.UTC), 'watermark': dt.datetime.now(dt.UTC)}
    bound['cutoff'] = bound['w']
    assert_plan(conn, bound, _own(_COUNTS), 'photo_state', 'ix_photo_state_trashed')
    assert_plan(conn, bound, _own(PHOTO_COUNTS), 'photo_state', 'ix_photo_state_trashed')
    assert_plan(conn, bound, _own(_EXPIRED), 'photo_state', 'ix_photo_state_trashed')


# --- V17: the statements that gained ``media_kind = 'photo'`` (lane L-VI1c) ---------------------------------
# The added predicate is on a column no index holds, so each plan must keep the index it had. The other
# changed statements are planned where they already were, at the same wave: the edit keys and the
# candidates of an edited copy (``test_library9_plans`` ec1, ec2), the face-region walk (f1), the capture
# work list (``test_capture_record_plans``), the newest-waiting read (``test_meanings_build_plans``), the
# combine page (``test_combine_record``), the region evaluation frames (``test_region_eval_reads``), the
# blur cull (``test_stack_plans``) and the run settle read (``test_run_photos_without_ledger``).


def test_statement_17_the_work_list_of_a_kind_pages_the_photos_by_the_project_key_index(
    world,
) -> None:
    from src.db.repos import analysers

    conn, params = world
    given = {
        **params,
        'project': params['p'],
        'kind': 'face_detector',
        'analyser': analyser(conn),
        'after': 0,
        'n': 100,
    }
    assert_plan(conn, given, named(analysers._WORK_LIST), 'photos', 'ix_photos_project_photo')


def test_statement_17_the_rerun_page_of_every_photo_walks_the_project_key_index(world) -> None:
    conn, params = world
    sql = (
        'SELECT p.photo_key, p.image_id, p.storage_key FROM photos p '
        "WHERE p.project_id = %(p)s AND p.media_kind = 'photo' AND p.photo_key > 0 "
        'ORDER BY p.photo_key LIMIT 200'
    )
    assert_plan(conn, params, sql, 'photos', 'ix_photos_project_photo')


def test_statement_17_the_rerun_page_of_failed_ledger_rows_starts_at_the_open_index(world) -> None:
    conn, params = world
    sql = (
        'SELECT p.photo_key, p.image_id, p.storage_key FROM analysis_ledger l '
        "JOIN photos p ON p.photo_key = l.photo_key AND p.media_kind = 'photo' "
        "WHERE l.project_id = %(p)s AND l.kind = 'face_detector' AND l.state = ANY(ARRAY['failed']) "
        'AND l.photo_key > 0 ORDER BY l.photo_key LIMIT 200'
    )
    assert_plan(conn, params, sql, 'analysis_ledger', 'ix_analysis_ledger_open')


def test_statement_17_the_frame_reindex_total_counts_the_videos_by_the_project_index(world) -> None:
    from src.db.repos import reindex_reads

    conn, params = world
    sql = psycopg_style(reindex_reads.total_sql(Target.FRAME))
    found = explain(conn, sql, {**params, 'project': params['p']}, project=params['p'])
    assert 'Seq Scan on library_videos' not in found, found
    assert 'ix_library_videos' in found or 'uq_library_videos' in found, found


def test_v25_the_window_upsert_reads_its_frame_keys_and_the_track_base_by_key(world) -> None:
    """V25: one window's frame keys come from ``uq_video_frames_time`` (the video and a set of times) and the
    track-number base of a resume reads the highest number of each of the three numberings by its key."""
    from src.db.repos import video_frames

    conn, params = world
    bound = {**params, 'photo': params['video'], 'times': [1.0, 2.0, 3.0]}
    keys = _own(video_frames._FRAME_KEYS)
    assert_plan(conn, bound, keys, 'video_frames', 'uq_video_frames_time')
    base = _own(video_frames._TRACK_BASE)
    assert_plan(conn, bound, base, 'faces', 'ix_faces_video_track')
    assert_plan(conn, bound, base, 'video_object_tracks', 'pk_video_object_tracks')
    assert_plan(conn, bound, base, 'video_face_tracks', 'pk_video_face_tracks')
    segment = _own(video_frames._SEGMENT_NEXT)
    assert_plan(conn, bound, segment, 'video_frames', 'uq_video_frames_time')


def test_v21_the_fresh_work_list_walks_the_open_ledger_backwards_and_reads_the_photo_by_key(
    world,
) -> None:
    """V21: the pending videos, newest registered first (``photo_key`` below the last page), each with its
    photo (``created_at``, ``image_id``) and its state (trash) by primary key."""
    from src.db.repos import video_dispatch_reads as reads

    conn, params = world
    bound = {**params, 'project': params['p'], 'before': 1 << 62, 'n': 50}
    sql = _own(reads.FRESH_SQL)
    assert_plan(conn, bound, sql, 'analysis_ledger', 'ix_analysis_ledger_open')
    assert_plan(conn, bound, sql, 'photos', 'pk_photos')
    assert_plan(conn, bound, sql, 'photo_state', 'pk_photo_state')


def test_v22_the_backlog_work_list_walks_the_videos_by_capture_time_and_reads_the_ledger_by_key(
    world,
) -> None:
    """V22: the dated pending videos by ``taken_local`` newest first (keyset after the last page) through
    ``ix_photo_state_videos``, each ledger row by its primary key; the undated ones by key after them."""
    from src.db.repos import video_dispatch_reads as reads

    conn, params = world
    dated = {
        **params,
        'project': params['p'],
        'after_taken': reads.NEVER,
        'after_key': 1 << 62,
        'n': 50,
    }
    sql = _own(reads.BACKLOG_SQL)
    assert_plan(conn, dated, sql, 'photo_state', 'ix_photo_state_videos')
    assert_plan(conn, dated, sql, 'analysis_ledger', 'pk_analysis_ledger')
    undated = {**params, 'project': params['p'], 'after_key': 1 << 62, 'n': 50}
    assert_plan(conn, undated, _own(reads.UNDATED_SQL), 'photo_state', 'ix_photo_state_videos')


def test_v23_the_counts_read_the_videos_and_the_open_ledger_by_index(world) -> None:
    """V23: the videos of the library through ``ix_photo_state_videos`` and the pending ledger rows through
    ``ix_analysis_ledger_open`` (the partial index holds only the rows that are not done)."""
    from src.db.repos import video_dispatch_reads as reads

    conn, params = world
    bound = {**params, 'project': params['p']}
    sql = _own(reads.COUNTS_SQL)
    assert_plan(conn, bound, sql, 'photo_state', 'ix_photo_state_videos')
    assert_plan(conn, bound, sql, 'analysis_ledger', 'ix_analysis_ledger_open')


def test_v24_the_rate_and_the_live_jobs_read_the_recent_jobs_of_the_kind_by_index(world) -> None:
    """V24: the analysis jobs of the last hour and the live ones walk ``ix_jobs_project_recent``."""
    from src.db.repos import video_dispatch_reads as reads

    conn, params = world
    bound = {**params, 'project': params['p'], 'n': 1000}
    assert_plan(conn, bound, _own(reads.RATE_SQL), 'jobs', 'ix_jobs_project_recent')
    assert_plan(conn, bound, _own(reads.LIVE_SQL), 'jobs', 'ix_jobs_project_recent')


def test_v26_a_videos_analysis_and_the_videos_of_a_selection_are_read_by_key(world) -> None:
    """V26: the analysis row of one video (the photo by its unique image id, the video row by its unique
    ``photo_key`` and the ledger row by its primary key) and the videos among a set of photo keys."""
    from src.db.repos import video_dispatch_reads as reads

    conn, params = world
    bound = {**params, 'project': params['p'], 'keys': params['videos']}
    row = conn.execute(
        'SELECT image_id FROM photos WHERE photo_key = %s', (params['video'],)
    ).fetchone()
    one = {**bound, 'image_id': row[0]}
    sql = _own(reads.ANALYSIS_SQL)
    assert_plan(conn, one, sql, 'photos', 'uq_photos_image_id')
    assert_plan(conn, one, sql, 'analysis_ledger', 'pk_analysis_ledger')
    assert_plan(conn, bound, _own(reads.VIDEOS_AMONG_SQL), 'photos', 'pk_photos')


# --- the statements of the OpenTranscribe transcripts (lane L-OT): V27 to V33 ------------------


def test_v27_the_video_of_a_transcript_job_is_read_by_its_unique_image_id_then_its_keys(
    world,
) -> None:
    """V27: the photo by ``uq_photos_image_id``, its state by ``pk_photo_state``, its video by ``photo_key``."""
    from src.db.repos import video_transcripts as repo

    conn, params = world
    row = conn.execute(
        'SELECT image_id FROM photos WHERE photo_key = %s', (params['video'],)
    ).fetchone()
    bound = {**params, 'project': params['p'], 'image_id': row[0]}
    sql = _own(repo._VIDEO)
    assert_plan(conn, bound, sql, 'photos', 'uq_photos_image_id')
    assert_plan(conn, bound, sql, 'photo_state', 'pk_photo_state')
    assert_plan(conn, bound, sql, 'library_videos', 'uq_library_videos_photo')


def test_v28_a_videos_ledger_row_speech_row_and_page_read_use_their_keys(world) -> None:
    """V28: the transcript ledger row by its primary key, the ``speech`` row and the page's one read by the
    unique ``(photo_key, source, language)`` index."""
    from src.db.repos import video_transcripts as repo

    conn, params = world
    bound = {**params, 'photo': params['video'], 'kind': 'video_transcript'}
    assert_plan(conn, bound, _own(repo._LEDGER), 'analysis_ledger', 'pk_analysis_ledger')
    assert_plan(conn, bound, _own(repo._SPEECH), 'video_captions', 'uq_video_captions_track')
    detail = _own(repo._DETAIL)
    assert_plan(conn, bound, detail, 'analysis_ledger', 'pk_analysis_ledger')
    assert_plan(conn, bound, detail, 'video_captions', 'uq_video_captions_track')


def test_v29_the_files_waiting_for_opentranscribe_walk_the_open_ledger_index(world) -> None:
    """V29: the sent files, oldest first, through ``ix_analysis_ledger_open`` (the partial index of rows not
    done), each photo by ``pk_photos`` and each ``speech`` row by the unique track index."""
    from src.db.repos import video_transcripts as repo

    conn, params = world
    bound = {**params, 'project': params['p'], 'n': 200}
    sql = psycopg_style(repo.WAITING_SQL)
    assert_plan(conn, bound, sql, 'analysis_ledger', 'ix_analysis_ledger_open')
    assert_plan(conn, bound, sql, 'photos', 'pk_photos')
    assert_plan(conn, bound, sql, 'video_captions', 'uq_video_captions_track')


def test_v30_the_videos_still_to_send_walk_the_project_video_index_and_read_the_ledger_by_key(
    world,
) -> None:
    """V30: the analysed videos after a key by ``ix_library_videos_recent``, each transcript ledger row by its
    primary key (the anti-join), each photo and its state by key."""
    import datetime as dt

    from src.db.repos import video_transcripts as repo

    conn, params = world
    bound = {
        **params,
        'project': params['p'],
        'after': 0,
        'stale': dt.datetime(2026, 12, 3, tzinfo=dt.UTC),
        'n': 200,
    }
    sql = psycopg_style(repo.TO_SEND_SQL)
    assert_plan(conn, bound, sql, 'library_videos', 'ix_library_videos_recent')
    assert_plan(conn, bound, sql, 'analysis_ledger', 'pk_analysis_ledger')
    assert_plan(conn, bound, sql, 'photo_state', 'pk_photo_state')


def test_v31_the_transcripts_to_read_again_walk_the_projects_caption_index(world) -> None:
    """V31: the ``speech`` rows of the project after a ``caption_key`` through ``ix_video_captions_project_id``,
    each ledger row by its primary key and each photo by ``pk_photos``."""
    import datetime as dt

    from src.db.repos import video_transcripts as repo

    conn, params = world
    bound = {
        **params,
        'project': params['p'],
        'after': 0,
        'before': dt.datetime(2026, 12, 3, tzinfo=dt.UTC),
        'n': 200,
    }
    sql = psycopg_style(repo.TO_REFRESH_SQL)
    assert_plan(conn, bound, sql, 'video_captions', 'ix_video_captions_project_id')
    assert_plan(conn, bound, sql, 'analysis_ledger', 'pk_analysis_ledger')


def test_v32_the_speakers_of_a_video_read_its_speech_rows_and_their_cues_by_key(world) -> None:
    """V32: the video's ``speech`` rows by the unique track index, their cues by the primary key."""
    from src.db.repos import video_transcripts as repo

    conn, params = world
    bound = {**params, 'photo': params['video'], 'n': 50}
    sql = _own(repo._SPEAKERS)
    assert_plan(conn, bound, sql, 'video_captions', 'uq_video_captions_track')
    assert_plan(conn, bound, sql, 'video_caption_text', 'pk_video_caption_text')


def test_v33_the_files_of_a_chunk_and_the_erasure_leftovers_are_read_by_index(world) -> None:
    """V33: the ``speech`` file ids of a chunk of photo keys through the unique track index, and the erasure rows
    of the project that still hold OpenTranscribe files through ``ix_erasure_jobs_project_id``."""
    from src.db.repos import video_transcripts as repo

    conn, params = world
    refs = {**params, 'project': params['p'], 'keys': params['videos']}
    assert_plan(conn, refs, named(repo._SPEECH_REFS), 'video_captions', 'uq_video_captions_track')
    leftovers = {**params, 'project': params['p'], 'n': 200}
    assert_plan(
        conn,
        leftovers,
        psycopg_style(repo.PENDING_ROWS_SQL),
        'erasure_jobs',
        'ix_erasure_jobs_project_id',
    )
