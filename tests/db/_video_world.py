"""The seeded world of ``test_video_plans.py``: 500,000 photos, 50,000 videos, 5,000,000 video frames and
200,000 video faces, one ``@seeded`` loader for each table. The readers of that world (``test_video_*_plans.py``)
import ``SEEDED`` through ``test_video_plans``."""

from __future__ import annotations

import uuid
from typing import Any

from _library9_frame import seed_planner, seeded_registry
from _storage_seed import analyser
from fixtures.seed_cache import Seed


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


def seed_video_world(conn: Any) -> dict[str, str]:
    """The recipe of the video world: every ``@seeded`` loader above, in order."""
    return seed_planner(conn, SEEDED)


VIDEO_WORLD_SEED = Seed(seed_video_world)
"""The one seed of the video world. The cache keys a seed by its recipe function, so the modules that read
this world set ``PG_MODULE_OWN_SEED = VIDEO_WORLD_SEED`` and share one stored database; ``pg_module_own``
still gives each module its own copy to write to."""
