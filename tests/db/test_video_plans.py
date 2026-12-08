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
from _app_plan import APP_ROLE, app_explain, rows_read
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
from src.db.repos import vector_search, video_moment_reads as moment_reads
from src.domain.embedding_spaces import Target
from src.services.library.video import moments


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


PLAN_PERSONS = 1_000


@seeded('entities')
def _persons(conn: Any, project: uuid.UUID, base: int) -> None:
    """A thousand persons for the exemplars of the tracks to be placed in."""
    conn.execute(
        'INSERT INTO entities (entity_key, project_id, kind) '
        "OVERRIDING SYSTEM VALUE SELECT %(base)s + g, %(p)s, 'person' FROM generate_series(1, %(n)s) g",
        {'p': project, 'base': base, 'n': PLAN_PERSONS},
    )


@seeded('entity_state')
def _person_states(conn: Any, project: uuid.UUID, base: int) -> None:
    conn.execute(
        'INSERT INTO entity_state (entity_key, project_id, kind, name, state, revision, updated_at) '
        "SELECT %(base)s + g, %(p)s, 'person', 'n' || g, 'active', 0, now() FROM generate_series(1, %(n)s) g",
        {'p': project, 'base': base, 'n': PLAN_PERSONS},
    )


@seeded('face_state')
def _exemplar_states(conn: Any, project: uuid.UUID, base: int) -> None:
    """Every exemplar of a track has a state: a third assigned to a person, a third suggested, a third none."""
    conn.execute(
        'INSERT INTO face_state (face_key, project_id, person_entity_key, person_state) '
        'SELECT exemplar_face_key, project_id, '
        'CASE WHEN exemplar_face_key %% 3 = 2 THEN NULL ELSE %(base)s + 1 + exemplar_face_key %% %(n)s END, '
        "CASE exemplar_face_key %% 3 WHEN 0 THEN 'assigned' WHEN 1 THEN 'suggested' ELSE 'unassigned' END "
        'FROM video_face_tracks WHERE project_id = %(p)s',
        {'p': project, 'base': base, 'n': PLAN_PERSONS},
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


@seeded('project_classes')
def _classes(conn: Any, project: uuid.UUID, base: int) -> None:
    """A registry of 5,000 classes: the ten the tracks name first, then numbered ones; ``dog`` (id 2) has two
    classes merged into it."""
    names = ','.join(f"'{n}'" for n in OBJECT_CLASSES)
    conn.execute(
        'INSERT INTO project_classes (project_id, class_id, name, name_key, deprecated, merged_into) '
        f'SELECT %(p)s, g, n, n, g >= 5000 - 2, CASE WHEN g >= 5000 - 2 THEN 2 END FROM ('  # nosec B608  constant names
        f"SELECT g, CASE WHEN g < 10 THEN (ARRAY[{names}])[g + 1] ELSE 'class_' || g END AS n "
        'FROM generate_series(0, 4999) g) c',
        {'p': project},
    )


@seeded('video_captions')
def _captions(conn: Any, project: uuid.UUID, base: int) -> None:
    conn.execute(
        'INSERT INTO video_captions (project_id, photo_key, source, language, label, vtt_key, cue_count) '
        "SELECT %(p)s, %(base)s + v * %(every)s, 'embedded', 'en', 'English', 'derived/vtt/' || v, %(cues)s "
        'FROM generate_series(1, %(n)s) v',
        {'p': project, 'base': base, 'n': CAPTIONED_VIDEOS, 'every': VIDEO_EVERY, 'cues': CUES},
    )


@seeded('video_caption_text')
def _caption_text(conn: Any, project: uuid.UUID, base: int) -> None:
    """Twenty cues for each captioned video; a word is in one cue in a thousand."""
    conn.execute(
        'INSERT INTO video_caption_text (caption_key, project_id, seq, start_s, end_s, text, speaker) '
        "SELECT c.caption_key, c.project_id, q, q * 3, q * 3 + 2, 'said word' || ((c.caption_key * %(cues)s + q) %% 1000) "
        "|| ' today', 'Speaker 1' FROM video_captions c CROSS JOIN generate_series(1, %(cues)s) q "
        'WHERE c.project_id = %(p)s ORDER BY c.caption_key, q',
        {'p': project, 'cues': CUES},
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
    """V8: the statement the detail, the caption route and the captions job run (``video_captions.tracks_of``),
    served (``min_cues`` 1) and for the writer (0); and the videos among a set of photo keys that a new
    subtitle file names (``video_captions.video_image_ids``)."""
    from src.db.repos import video_captions

    conn, params = world
    for min_cues in (0, 1):
        bound = {**params, 'project': params['p'], 'photo': params['video'], 'min_cues': min_cues}
        assert_plan(
            conn,
            bound,
            _own(video_captions.TRACKS_SQL),
            'video_captions',
            'uq_video_captions_track',
        )
    ids = {**params, 'project': params['p'], 'keys': params['videos']}
    assert_plan(conn, ids, _own(video_captions.IMAGE_IDS_SQL), 'photos', 'pk_photos')


def test_statement_10_the_highlight_of_a_page_of_videos_is_read_by_the_primary_key(world) -> None:
    """V10: the statement the video page and the memories run (``video_highlight_reads.spans_of``)."""
    from src.db.repos import video_highlight_reads

    conn, params = world
    assert_plan(
        conn,
        {**params, 'project': params['p'], 'keys': params['videos']},
        named(video_highlight_reads.SPANS_SQL),
        'video_highlights',
        'pk_video_highlights',
    )


def test_the_highlight_job_reads_a_videos_frames_as_one_range_of_the_unique_index(world) -> None:
    """The statement the highlight job runs (``video_signal_reads.frames_of``)."""
    from src.db.repos import video_signal_reads

    conn, params = world
    assert_plan(
        conn,
        {**params, 'project': params['p'], 'photo': params['video'], 'cap': 50_000},
        _own(video_signal_reads.FRAMES_SQL),
        'video_frames',
        'uq_video_frames_time',
    )


def test_the_highlight_job_reads_a_videos_faces_by_the_photo_key_index(world) -> None:
    """The statement the highlight job runs (``video_signal_reads.faces_by_frame``): the faces of one photo,
    grouped by frame."""
    from src.db.repos import video_signal_reads

    conn, params = world
    assert_plan(
        conn,
        {**params, 'project': params['p'], 'photo': params['video']},
        _own(video_signal_reads.FACES_SQL),
        'faces',
        'ix_faces_photo_key',
    )


def test_the_highlight_job_reads_a_videos_caption_cues_through_the_track_index(world) -> None:
    """The statement the highlight job runs (``video_signal_reads.cues_of``): the video's tracks by the unique
    track index, their cues by the primary key."""
    from src.db.repos import video_signal_reads

    conn, params = world
    assert_plan(
        conn,
        {**params, 'project': params['p'], 'photo': params['video'], 'cap': 50_000},
        _own(video_signal_reads.CUES_SQL),
        'video_captions',
        'uq_video_captions_track',
    )


def test_a_highlight_is_written_and_dropped_by_the_primary_key(world) -> None:
    """The writer's two statements (``video_highlights.SAVE_SQL`` arbitrates on the primary key; ``DROP_SQL`` is a
    primary-key delete)."""
    from src.db.repos import video_highlights

    conn, params = world
    bound = {
        **params,
        'project': params['p'],
        'photo_key': params['video'],
        'start_s': 1.0,
        'end_s': 9.0,
        'score': 0.5,
        'reasons': ['faces'],
        'method': 'rubric_v1',
    }
    assert_plan(
        conn, bound, _own(video_highlights.SAVE_SQL), 'video_highlights', 'pk_video_highlights'
    )
    assert_plan(
        conn, bound, _own(video_highlights.DROP_SQL), 'video_highlights', 'pk_video_highlights'
    )


def test_the_state_of_a_saved_copy_reads_the_newest_clip_job_of_the_video_by_the_recent_jobs_index(
    world,
) -> None:
    """The statement the clip state and download run (``video_clip_reads.latest_job``), among a busy table of jobs."""
    from src.db.repos import video_clip_reads

    conn, params = world
    bound = {
        **params,
        'project': params['p'],
        'kind': 'library_video_clip',
        'scope': 'a' * 32,
        'window': video_clip_reads.WINDOW_S,
    }
    assert_plan(conn, bound, _own(video_clip_reads.LATEST_SQL), 'jobs', 'ix_jobs_project_recent')


def test_the_trim_of_a_video_is_read_from_its_photo_state_by_the_primary_key(world) -> None:
    """The statement the video page runs for the folded trim (``video_trim_reads.trim_of``)."""
    from src.db.repos import video_trim_reads

    conn, params = world
    found = explain(
        conn,
        _own(video_trim_reads.TRIM_SQL),
        {**params, 'project': params['p'], 'photo_key': params['video']},
        project=params['p'],
    )
    # measured: ``Index Scan using ix_photo_state_added`` with both bound values as its index condition
    # ((project_id, photo_key) is as exact as the primary key and the planner prefers it)
    assert 'pk_photo_state' in found or 'ix_photo_state_added' in found, found
    assert 'Seq Scan on photo_state' not in found, found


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
    # a waiting row is held back only while its copy's job is live: the copy row by its photo and mode, the job by
    # its key or among the open jobs (``ix_jobs_open``, revision 0055: only the queued, running, paused and
    # interrupted rows, a few where the table holds every finished job)
    assert_plan(conn, bound, sql, 'video_playables', 'uq_video_playables_photo_mode')
    assert_plan(conn, bound, sql, 'jobs', 'pk_jobs|ix_jobs_open')


def test_v21b_the_recheck_of_analysed_videos_walks_the_ledger_by_key_and_reads_each_video_and_photo_by_key(
    world,
) -> None:
    """V21b: the analysed videos the analysis would refuse by their facts, by ``photo_key`` after the last page."""
    from src.db.repos import video_dispatch_reads as reads
    from src.domain.video_analysis import MAX_DURATION_S, MAX_FRAME_SIDE_PX

    conn, params = world
    bound = {
        **params,
        'project': params['p'],
        'after': 0,
        'n': 200,
        'max_duration': MAX_DURATION_S,
        'max_side': MAX_FRAME_SIDE_PX,
    }
    sql = _own(reads.REFUSABLE_DONE_SQL)
    assert_plan(conn, bound, sql, 'analysis_ledger', 'pk_analysis_ledger')
    assert_plan(conn, bound, sql, 'photos', 'pk_photos')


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
    """V24: the analysis jobs of the last hour walk ``ix_jobs_project_recent``; the live ones are read from
    ``ix_jobs_open`` (revision 0055: the open rows of the kind only, where the recent index walks the project's
    finished jobs of the kind too)."""
    from src.db.repos import video_dispatch_reads as reads

    conn, params = world
    bound = {**params, 'project': params['p'], 'n': 1000}
    assert_plan(conn, bound, _own(reads.RATE_SQL), 'jobs', 'ix_jobs_project_recent')
    assert_plan(conn, bound, _own(reads.LIVE_SQL), 'jobs', 'ix_jobs_open')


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


def test_st1_the_storage_bars_read_the_originals_and_motion_files_through_the_project_indexes(
    world,
) -> None:
    """L-ST: the bytes of a library's originals by place and kind, two grouped reads of the project's own
    rows (the photos by their project index, the Live clips by ``ix_photo_files_project_id``), run by the
    statistics job and never by a request."""
    import re

    from src.db.repos.library_storage_use import ORIGINALS_SQL

    conn, params = world
    found = explain(
        conn, _own(ORIGINALS_SQL), {**params, 'project': params['p']}, project=params['p']
    )
    assert 'ix_photo_files_project_id' in found, found
    assert re.search(r'Index (Only )?Scan using \S+ on photos|Bitmap Index Scan on \S+', found), (
        found
    )
    assert re.search(r'Index Cond: \(project_id = ', found), found
    assert 'Seq Scan on photos' not in found, found
    assert 'Seq Scan on photo_files' not in found, found


def test_v27_the_spans_of_named_classes_over_a_key_set_are_read_by_index(world) -> None:
    """V27: the moments of an object search: the tracks of a given set of videos (a page, at most ``SPANS_MAX``
    keys), under the project and the class names. The planner probes ``pk_video_object_tracks`` once per key
    (a few tracks each) and filters the class: the work follows the key set, where the class index
    (``ix_video_object_tracks_class``) would walk every video of the class in the project to find those keys.
    Either is an index-led read; a scan of the tracks is not."""
    from src.db.repos import video_object_reads as reads

    conn, params = world
    bound = {
        **params,
        'project': params['p'],
        'names': ['car', 'dog'],
        'keys': params['videos'],
        'cap': reads.SPANS_MAX,
    }
    found = explain(conn, named(reads.SPANS_SQL), bound, project=params['p'])
    _reads_tracks_by_index(found)
    assert 'photo_key = ANY' in found or 'ix_video_object_tracks_class' in found, found


def test_v28_the_tracks_of_a_video_page_are_read_by_the_primary_key(world) -> None:
    """V28: one video's tracks for its page, by ``pk_video_object_tracks`` under the project predicate."""
    from src.db.repos import video_object_reads as reads

    conn, params = world
    bound = {
        **params,
        'project': params['p'],
        'photo': params['video'],
        'cap': reads.TRACKS_MAX,
    }
    assert_plan(
        conn, bound, _own(reads.TRACKS_SQL), 'video_object_tracks', 'pk_video_object_tracks'
    )


def _class_list(world_params: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    """The library's first page under ``class_name = ['car']``: the statement ``query.build`` composes."""
    from src.db.queries.library_filter.objects import LibraryScope
    from src.domain.library_filter import LibraryFilterSpec
    from src.services.library import query

    scope = LibraryScope(
        project_id=world_params['p'],
        location_policy='store',
        class_families={'car': (1,)},
        class_family_names={'car': ('car',)},
    )
    built = query.build(scope, query.ListSpec(LibraryFilterSpec(class_name=('car',))))
    sql, bound = built.statement(built.segments[0], None, 100)
    return psycopg_style(sql), {**world_params, **bound}


def _reads_tracks_by_index(found: str) -> None:
    """The tracks are reached by their primary key (a probe per video) or by the class index (the class's
    videos first), never by a scan of the table."""
    assert 'pk_video_object_tracks' in found or 'ix_video_object_tracks_class' in found, found
    assert 'Seq Scan on video_object_tracks' not in found, found
    assert 'Parallel Seq Scan on video_object_tracks' not in found, found


def test_v29_the_objects_filter_reads_a_videos_tracks_by_index_beside_the_photos_items(
    world,
) -> None:
    """V29: ``class_name`` lists photos by their items and videos by their tracks (its statement is the
    one ``query.build`` composes); the tracks are read by index and ``photo_state`` is never scanned."""
    conn, params = world
    sql, bound = _class_list(params)
    found = explain(conn, sql, bound, project=params['p'])
    _reads_tracks_by_index(found)
    assert 'Seq Scan on photo_state' not in found, found


def test_v30_the_class_facet_counts_the_tracks_of_each_listed_video_by_the_primary_key(
    world,
) -> None:
    """V30: the class facet over the videos reads the classes of the project's photos from their items and
    the tracks of its videos by index (the classes are one set joined once, so the tracks are read by the
    class index of the project or by key), never by a scan. The conditions carry the project as
    ``query.build`` writes them: the set is scoped by the project the photos are."""
    from src.db.queries.library_filter import facet_sql

    conn, params = world
    sql = psycopg_style(
        facet_sql('class_name', ['s.project_id = :p', "s.media_kind = 'video'"], limit_param='lim')
    )
    found = explain(conn, sql, {**params, 'lim': 20}, project=params['p'])
    _reads_tracks_by_index(found)
    assert 'Seq Scan on photo_state' not in found, found


def test_v31_a_class_rule_reads_the_videos_with_the_class_by_the_class_index(world) -> None:
    """V31: the photos a hide-level class rule may cover include the videos with a track of the family's
    names: ``ix_video_object_tracks_class``, one row per video (``DISTINCT``)."""
    from src.db.queries.item_filter.scope import Binder
    from src.db.queries.library_filter.exclusions import hidden_keys_sql
    from src.db.queries.library_filter.objects import LibraryScope
    from src.domain.library_visibility import ActiveRule

    conn, params = world
    scope = LibraryScope(
        project_id=params['p'],
        location_policy='store',
        class_families={'car': (1,)},
        class_family_names={'car': ('car',)},
    )
    rule = ActiveRule(rule_key=1, subject_kind='class', level='hide', subject={'class_name': 'car'})
    b = Binder()
    sql = psycopg_style(hidden_keys_sql([rule], scope, b))
    assert_plan(
        conn,
        {**params, **b.params},
        sql,
        'video_object_tracks',
        'ix_video_object_tracks_class',
    )


# --- the moment search (lane L-VSR): V3, V5, V9, V12 and V26 as the search runs them ----------------------

_MOMENT_WHERE = ['s.trashed_at IS NULL', 'NOT s.locked']
"""A typical view of the library: nothing in the trash, nothing in the locked folder."""


def _moment_params(params: dict[str, Any], words: str) -> dict[str, Any]:
    return {
        'moment_words': words,
        'moment_cap': moments.WORDS_DEPTH,
        'moment_project': params['p'],
        'moment_video': params['video'],
    }


def test_statement_3_the_frames_of_a_set_of_hits_are_read_by_the_primary_key(world) -> None:
    conn, params = world
    assert_plan(
        conn,
        {**params, 'project': params['p'], 'keys': params['frames']},
        psycopg_style(moment_reads._FRAMES_OF.text),
        'video_frames',
        'pk_video_frames',
    )


def test_statement_5_the_words_read_in_one_video_use_its_frames_and_their_lines_by_key(
    world,
) -> None:
    conn, params = world
    found = explain(
        conn,
        psycopg_style(moment_reads.FRAMES_WITH_WORDS.text),
        _moment_params(params, '123'),
        project=params['p'],
    )
    assert 'uq_video_frames_time' in found, found
    assert 'ix_text_lines_video_frame_key' in found, found
    assert 'Seq Scan on video_frames' not in found, found
    assert 'Seq Scan on text_lines' not in found, found


def test_statement_9_the_words_in_captions_are_read_through_the_definer_function_and_its_gin_index(
    world,
) -> None:
    conn, params = world
    found = explain(
        conn,
        psycopg_style(moment_reads.cues_matching_sql(_MOMENT_WHERE)),
        _moment_params(params, 'word42'),
        project=params['p'],
    )
    assert 'ix_video_caption_text_words' in found, found
    for table in ('video_caption_text', 'video_captions', 'photo_state'):
        assert f'Seq Scan on {table}' not in found, found


def test_statement_9_the_captions_of_one_video_are_read_by_its_unique_track_key(world) -> None:
    conn, params = world
    found = explain(
        conn,
        psycopg_style(moment_reads.CUES_WITH_WORDS.text),
        _moment_params(params, 'word42'),
        project=params['p'],
    )
    assert 'uq_video_captions_track' in found, found
    assert 'Seq Scan on video_captions' not in found, found
    assert 'Seq Scan on video_caption_text' not in found, found


def test_statement_26_the_words_read_in_frames_use_the_partial_gin_index_through_the_definer_function(
    world,
) -> None:
    conn, params = world
    found = explain(
        conn,
        psycopg_style(moment_reads.frames_matching_sql(_MOMENT_WHERE)),
        _moment_params(params, '123'),
        project=params['p'],
    )
    assert 'ix_text_lines_video_words' in found, found
    for table in ('text_lines', 'video_frames', 'photo_state'):
        assert f'Seq Scan on {table}' not in found, found


def test_statement_12_the_picture_arm_keeps_a_video_by_a_primary_key_probe_of_its_state(
    world,
) -> None:
    """The search's exact statement with the library filter in it: the frames are read by the video's key and
    each candidate video is probed in ``photo_state`` by primary key, never scanned."""
    conn, params = world
    project = params['p']
    lock_key = conn.execute('SELECT lock_key FROM projects WHERE id = %s', (project,)).fetchone()[0]
    table = vector_ddl.qualified(lock_key, 'video_frame', 'plan_moments')
    for statement in vector_ddl.create_statements(
        lock_key, 'video_frame', 'plan_moments', 8, app_role=APP_ROLE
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
        vector_search.exact_sql(
            Target.VIDEO_FRAME, table, moment_reads.keeps('ps.photo_key', _MOMENT_WHERE), None
        )
    )
    found = explain(
        conn,
        statement,
        {
            'search_project': project,
            'flt_project': project,
            'search_vector': '[0.1,0.1,0.1,0.1,0.1,0.1,0.1,0.1]',
            'search_limit': moments.FRAME_DEPTH,
        },
        project=project,
    )
    assert 'Seq Scan on photo_state' not in found, found
    assert 'Seq Scan on video_frames' not in found, found
    conn.execute(f'DROP TABLE {table}')  # nosec B608  validated name


def test_the_other_faces_of_a_purged_persons_tracks_are_read_by_the_exemplar_and_the_track_index(
    world,
) -> None:
    """Pending the wave run: a person's purge reads the faces that share a track with the erased exemplars."""
    from src.db.repos import erasure

    conn, params = world
    sql = _own(erasure._TRACK_MATES)
    bound = {**params, 'exemplars': params['faces']}
    assert_plan(conn, bound, sql, 'video_face_tracks', 'ix_video_face_tracks_exemplar')
    assert_plan(conn, bound, sql, 'faces', 'ix_faces_video_track')


def test_the_people_of_a_video_read_its_tracks_by_the_primary_key_and_the_exemplar_state_by_key(
    world,
) -> None:
    """Pending the wave run: ``GET {L}/videos/{image_id}/people`` and the exemplar of a face's track."""
    from src.db.repos import video_face_tracks, video_people_reads

    conn, params = world
    spans = {**params, 'photo': params['video'], 'states': ['assigned', 'confirmed'], 'cap': 200}
    assert_plan(
        conn, spans, _own(video_people_reads._SPANS), 'video_face_tracks', 'pk_video_face_tracks'
    )
    assert_plan(conn, spans, _own(video_people_reads._SPANS), 'faces', 'pk_faces')
    track_of = {**params, 'faces': params['faces']}
    assert_plan(conn, track_of, _own(video_face_tracks._TRACK_OF), 'faces', 'pk_faces')
    assert_plan(
        conn,
        track_of,
        _own(video_face_tracks._TRACK_OF),
        'video_face_tracks',
        'pk_video_face_tracks',
    )


def test_the_face_tracks_of_a_video_are_one_range_of_the_primary_key_in_track_order(world) -> None:
    """Pending the wave run: ``GET {L}/videos/{image_id}/face_tracks``. The tracks are one range of
    ``pk_video_face_tracks`` already in the order of the page (no sort), the exemplar's face, state and person
    are read by their primary keys, and a hidden-person set does not change that."""
    from src.db.repos import video_people_reads

    conn, params = world
    sql = _own(video_people_reads._TRACK_PAGE)
    for hidden in ([], [params['video']]):
        bound = {
            **params,
            'photo': params['video'],
            'after': -(2**31),
            'hidden': hidden,
            'limit': 51,
        }
        assert_plan(conn, bound, sql, 'video_face_tracks', 'pk_video_face_tracks')
        assert_plan(conn, bound, sql, 'faces', 'pk_faces')
        assert_plan(conn, bound, sql, 'face_state', 'pk_face_state')
        assert_plan(conn, bound, sql, 'entity_state', 'pk_entity_state')
        assert_plan(conn, bound, sql, 'entities', 'pk_entities')
        assert 'Sort' not in explain(conn, sql, bound, project=params['p']), (
            'the page is read in key order'
        )


# --- the statements of the OpenTranscribe transcripts (lane L-OT): V34 to V40 ------------------


def test_v34_the_video_of_a_transcript_job_is_read_by_its_unique_image_id_then_its_keys(
    world,
) -> None:
    """V34: the photo by ``uq_photos_image_id``, its state by ``pk_photo_state``, its video by ``photo_key``."""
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


def test_v35_a_videos_ledger_row_speech_row_and_page_read_use_their_keys(world) -> None:
    """V35: the transcript ledger row by its primary key, the ``speech`` row and the page's one read by the
    unique ``(photo_key, source, language)`` index."""
    from src.db.repos import video_transcripts as repo

    conn, params = world
    bound = {**params, 'photo': params['video'], 'kind': 'video_transcript'}
    assert_plan(conn, bound, _own(repo._LEDGER), 'analysis_ledger', 'pk_analysis_ledger')
    assert_plan(conn, bound, _own(repo._SPEECH), 'video_captions', 'uq_video_captions_track')
    detail = _own(repo._DETAIL)
    assert_plan(conn, bound, detail, 'analysis_ledger', 'pk_analysis_ledger')
    assert_plan(conn, bound, detail, 'video_captions', 'uq_video_captions_track')


def test_v36_the_files_waiting_for_opentranscribe_walk_the_open_ledger_index(world) -> None:
    """V36: the sent files, oldest first, through ``ix_analysis_ledger_open`` (the partial index of rows not
    done), each photo by ``pk_photos`` and each ``speech`` row by the unique track index."""
    from src.db.repos import video_transcripts as repo

    conn, params = world
    bound = {**params, 'project': params['p'], 'n': 200}
    sql = psycopg_style(repo.WAITING_SQL)
    assert_plan(conn, bound, sql, 'analysis_ledger', 'ix_analysis_ledger_open')
    assert_plan(conn, bound, sql, 'photos', 'pk_photos')
    assert_plan(conn, bound, sql, 'video_captions', 'uq_video_captions_track')


PAGE = 200
"""The page a sweep reads; a plan that reads more than twice this walks the table."""


def _analysed(conn: Any, params: dict[str, Any], statement: str) -> dict[str, Any]:
    """The top node of ``EXPLAIN (ANALYZE, FORMAT JSON)`` of a statement as the application role bound to the
    frame's project; the statement runs in a transaction that is rolled back."""
    rows = app_explain(
        conn, 'EXPLAIN (ANALYZE, FORMAT JSON) ' + statement, params, project=params['p']
    ).fetchone()
    assert rows is not None
    return rows[0][0]['Plan']


def test_v37_the_videos_still_to_send_walk_the_project_video_index_and_read_the_ledger_by_key(
    world,
) -> None:
    """V37: the newest ``2 * n`` videos by ``ix_library_videos_recent`` (the page reads no more of the table),
    each transcript ledger row by its primary key (the anti-join), each photo and its state by key."""
    import datetime as dt

    from src.db.repos import video_transcripts as repo

    conn, params = world
    bound = {
        **params,
        'project': params['p'],
        'stale': dt.datetime(2026, 12, 3, tzinfo=dt.UTC),
        'n': 200,
    }
    sql = psycopg_style(repo.TO_SEND_SQL)
    assert_plan(conn, bound, sql, 'library_videos', 'ix_library_videos_recent')
    assert_plan(conn, bound, sql, 'analysis_ledger', 'pk_analysis_ledger')
    assert_plan(conn, bound, sql, 'photo_state', 'pk_photo_state')
    # an index scan that filters every video still "uses the index": the page reads a page of videos
    plan = _analysed(conn, bound, sql)
    assert int(plan['Actual Rows']) == PAGE
    assert rows_read(plan, 'library_videos') <= 2 * PAGE, plan


def test_v37b_the_transcripts_waiting_for_the_connection_walk_the_open_ledger_index(world) -> None:
    """V37b: the rows waiting for the connection or an interrupted upload through ``ix_analysis_ledger_open``,
    each video, photo and state by key, none of the 50,000 videos scanned."""
    import datetime as dt

    from src.db.repos import video_transcripts as repo

    conn, params = world
    bound = {
        **params,
        'project': params['p'],
        'stale': dt.datetime(2026, 12, 3, tzinfo=dt.UTC),
        'n': 200,
    }
    sql = psycopg_style(repo.TO_RETRY_SQL)
    assert_plan(conn, bound, sql, 'analysis_ledger', 'ix_analysis_ledger_open')
    assert_plan(conn, bound, sql, 'library_videos', 'uq_library_videos_photo')
    assert rows_read(_analysed(conn, bound, sql), 'library_videos') <= 2 * PAGE


def test_v38_the_transcripts_to_read_again_walk_the_projects_caption_index(world) -> None:
    """V38: the ``speech`` rows of the project after a ``caption_key`` through the partial index
    ``ix_video_captions_speech`` (never the subtitle rows), each ledger row by its primary key and each photo by
    ``pk_photos``."""
    import datetime as dt

    from src.db.repos import video_transcripts as repo

    conn, params = world
    bound = {
        **params,
        'project': params['p'],
        'after': 0,
        'before': dt.datetime.now(dt.UTC) + dt.timedelta(days=1),
        'n': 200,
    }
    sql = psycopg_style(repo.TO_REFRESH_SQL)
    assert_plan(conn, bound, sql, 'video_captions', 'ix_video_captions_speech')
    assert_plan(conn, bound, sql, 'analysis_ledger', 'pk_analysis_ledger')
    plan = _analysed(conn, bound, sql)
    assert int(plan['Actual Rows']) == PAGE
    assert rows_read(plan, 'video_captions') <= 2 * PAGE, plan


def test_v39_the_speakers_of_a_video_read_its_speech_rows_and_their_cues_by_key(world) -> None:
    """V39: the video's ``speech`` rows by the unique track index, their cues by the primary key."""
    from src.db.repos import video_transcripts as repo

    conn, params = world
    bound = {**params, 'photo': params['video'], 'n': 50}
    sql = _own(repo._SPEAKERS)
    assert_plan(conn, bound, sql, 'video_captions', 'uq_video_captions_track')
    assert_plan(conn, bound, sql, 'video_caption_text', 'pk_video_caption_text')


def test_v40_the_files_of_a_chunk_and_the_erasure_leftovers_are_read_by_index(world) -> None:
    """V40: the ``speech`` file ids of a chunk of photo keys through the unique track index, and the erasure rows
    of the project that still hold OpenTranscribe files through ``ix_erasure_jobs_project_id``."""
    from src.db.repos import video_transcripts as repo

    conn, params = world
    refs = {**params, 'project': params['p'], 'keys': params['videos']}
    assert_plan(conn, refs, named(repo._SPEECH_REFS), 'video_captions', 'uq_video_captions_track')
    leftovers = {**params, 'project': params['p'], 'n': 200}
    assert_plan(
        conn,
        leftovers,
        psycopg_style(repo.PENDING_ROWS_SQL).replace('%', '%%').replace('%%(', '%('),
        'erasure_jobs',
        'ix_erasure_jobs_project_id',
    )


def test_v42_the_ledger_rows_a_reanalysis_forgets_are_deleted_by_the_primary_key(world) -> None:
    """V42: ``forget_ledger`` deletes ``(photo_key, kind)`` rows of a key set through ``pk_analysis_ledger``."""
    from src.db.repos import analysers

    conn, params = world
    bound = {**params, 'project': params['p'], 'kind': 'face_grouping', 'keys': params['videos']}
    assert_plan(conn, bound, named(analysers._FORGET), 'analysis_ledger', 'pk_analysis_ledger')


def test_v43_the_face_of_a_video_is_cut_from_its_frame_read_by_the_primary_key(world) -> None:
    """V43: the face by its unique wire id, its photo by ``pk_photos`` and the kept still of its frame by
    ``pk_video_frames`` (the crop route of a video face)."""
    from src.db.repos import library_people_reads as reads

    conn, params = world
    face_id = conn.execute(
        'SELECT face_id FROM faces WHERE face_key = %s', (params['faces'][0],)
    ).fetchone()[0]
    bound = {**params, 'id': face_id}
    sql = psycopg_style(reads._FACE_FOR_CROP)
    assert_plan(conn, bound, sql, 'faces', 'uq_faces_face_id')
    assert_plan(conn, bound, sql, 'video_frames', 'pk_video_frames')


def test_the_registry_class_of_typed_words_is_read_by_its_active_name_and_its_merged_classes_by_key(
    world,
) -> None:
    """The registry statement of the object moments: the active class of a name by
    ``uq_project_classes_active_name``, the classes merged into it by the registry's primary key."""
    from src.db.repos import video_object_reads as reads

    conn, params = world
    bound = {**params, 'project': params['p'], 'key': 'dog', 'cap': reads.FAMILY_MAX}
    sql = named(reads.FAMILY_SQL)
    assert_plan(conn, bound, sql, 'project_classes', 'uq_project_classes_active_name')
    assert_plan(conn, bound, sql, 'project_classes', 'pk_project_classes')


def test_v44_the_videos_an_older_analysis_made_are_read_by_their_unique_photo_key(world) -> None:
    """V44: the videos analysed by another method than the current one, for the upgrade backfill of the nightly
    check: the project's videos by their unique ``photo_key`` after the last page, each photo and state by
    primary key, at most ``n`` rows."""
    from src.db.repos import video_dispatch_reads as reads

    conn, params = world
    bound = {**params, 'project': params['p'], 'version': '2', 'after': 0, 'n': 50}
    sql = _own(reads.OUTDATED_SQL)
    assert_plan(conn, bound, sql, 'library_videos', 'uq_library_videos_photo')
    assert_plan(conn, bound, sql, 'photos', 'pk_photos')
