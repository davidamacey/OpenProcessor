"""Plans of the video repositories' own functions as the application role (needs PostgreSQL 18).

The world is the one of ``test_video_plans`` (50,000 videos, 5,000,000 frames, 200,000 video faces beside other
projects'). Every function runs for real on a session in ``project_tx`` and the plan of each statement it sent
is read as the application role (``_site_plan``); no statement reads a video table in full. ``test_video_plans``
holds the plans of the same statements written out by hand, this module the plans of the functions the
application calls.
"""

from __future__ import annotations

import datetime as dt

import pytest
import test_video_plans as video
from _site_plan import assert_plan, plan_of, run_real
from _storage_seed import analyser
from _video_world import VIDEO_WORLD_SEED
from fixtures.postgres import point_settings_at

from src.db.repos import (
    video_captions,
    video_dispatch_reads,
    video_face_tracks,
    video_moment_reads,
    video_object_reads,
    video_still_boxes,
    video_transcripts,
)
from src.domain.face_tracks import Track
from src.domain.webvtt import Cue


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

BIG = ('video_frames', 'video_captions', 'video_caption_text', 'library_videos', 'photo_state',
       'video_object_tracks', 'video_face_tracks', 'video_still_boxes', 'analysis_ledger', 'text_lines')  # fmt: skip
WHERE = ['s.trashed_at IS NULL', 'NOT s.locked']


PG_MODULE_OWN_SEED = VIDEO_WORLD_SEED


@pytest.fixture
def pg_env(pg_module_own, monkeypatch, tmp_path):
    """``bound_async_engine`` reaches the module-own database the frame is built in."""
    yield from point_settings_at(pg_module_own, monkeypatch, tmp_path)


planner = video.planner  # the frame the world is read from
world = video.world  # its fixture


def _clean(plans: list[str], *tables: str) -> None:
    for plan in plans:
        assert_plan(plan, never_scanned=tuple(tables or BIG))


def test_the_fresh_work_list_walks_the_open_ledger_and_skips_videos_waiting_for_a_copy(
    world,
) -> None:
    conn, params = world
    found, plans = run_real(
        conn,
        params['p'],
        lambda s: video_dispatch_reads.fresh_page(s, params['p'], params['after'] + 1),
    )
    assert isinstance(found, list)
    assert 'video_playables' in video_dispatch_reads.NOT_WAITING_FOR_A_LIVE_COPY
    _clean(plans)


def test_the_frames_and_cues_of_the_words_read_the_definer_indexes(world) -> None:
    conn, params = world
    project = params['p']
    _, plans = run_real(
        conn,
        project,
        lambda s: video_moment_reads.frames_matching(s, project, '123', WHERE, {}, cap=200),
    )
    _clean(plans, 'text_lines', 'video_frames', 'photo_state')
    _, plans = run_real(
        conn,
        project,
        lambda s: video_moment_reads.cues_matching(s, project, 'word42', WHERE, {}, cap=200),
    )
    _clean(plans, 'video_caption_text', 'video_captions', 'photo_state')


def test_the_object_tracks_of_a_video_and_of_a_page_are_read_by_the_primary_key(world) -> None:
    conn, params = world
    project, video = params['p'], params['video']
    _, plans = run_real(
        conn, project, lambda s: video_object_reads.tracks_of_video(s, project, video)
    )
    assert video_object_reads.TRACKS_SQL is not None
    _clean(plans, 'video_object_tracks')
    names = ['car', 'person']
    _, plans = run_real(
        conn,
        project,
        lambda s: video_object_reads.spans_of_classes(s, project, params['videos'], names),
    )
    assert video_object_reads.SPANS_SQL is not None
    _clean(plans, 'video_object_tracks')


def test_the_best_track_of_each_video_reads_the_class_index(world) -> None:
    conn, params = world
    project = params['p']
    (tracks, _truncated), plans = run_real(
        conn,
        project,
        lambda s: video_object_reads.best_tracks(s, project, ['car'], WHERE, {}, cap=50),
    )
    assert isinstance(tracks, list)
    assert 'video_object_tracks' in video_object_reads.best_tracks_sql(WHERE)
    assert 'object_names' in str(video_object_reads.best_tracks_text(WHERE))
    _clean(plans, 'video_object_tracks', 'photo_state')


def test_the_family_of_a_class_reads_the_registry_by_the_name_key(world) -> None:
    conn, params = world
    project = params['p']
    found, plans = run_real(
        conn, project, lambda s: video_object_reads.family_names_of(s, project, 'car')
    )
    assert isinstance(found, tuple)
    assert video_object_reads.FAMILY_SQL is not None
    assert 'project_classes' in plans[0], plans[0]


def test_the_transcript_work_lists_walk_the_open_ledger_and_the_newest_videos(world) -> None:
    conn, params = world
    project = params['p']
    _, plans = run_real(conn, project, lambda s: video_transcripts.waiting(s, project, 50))
    _clean(plans)
    stale = dt.datetime.now(dt.UTC) - dt.timedelta(hours=1)
    _, plans = run_real(conn, project, lambda s: video_transcripts.to_send(s, project, stale, 50))
    _clean(plans)
    _, plans = run_real(conn, project, lambda s: video_transcripts.unsent_below(s, project, 0, 50))
    _clean(plans)
    _, plans = run_real(conn, project, lambda s: video_transcripts.held(s, project, 8))
    _clean(plans)
    before = dt.datetime.now(dt.UTC) - dt.timedelta(days=8)
    _, plans = run_real(
        conn, project, lambda s: video_transcripts.to_refresh(s, project, 0, before, 50)
    )
    _clean(plans)
    _, plans = run_real(conn, project, lambda s: video_transcripts.pending_rows(s, project, 50))
    assert 'erasure_jobs' in plans[0], plans[0]


def test_a_caption_track_is_written_over_its_cues_by_key(world) -> None:
    conn, params = world
    project, video = params['p'], params['video']
    cues = [Cue(0, 1000, 'plan one'), Cue(1000, 2000, 'plan two', 'ann')]
    key, plans = run_real(
        conn,
        project,
        lambda s: video_captions.write_track(
            s,
            project,
            video,
            existing=None,
            source='sidecar',
            language='en',
            label='Plan',
            vtt_key='projects/plan/captions/plan.vtt',
            cues=cues,
        ),
    )
    assert key > 0
    assert len(plans) >= 2
    existing = conn.execute(
        'SELECT caption_key FROM video_captions WHERE caption_key = %s', (key,)
    ).fetchone()
    assert existing is not None
    tracks, plans = run_real(
        conn, project, lambda s: video_captions.tracks_of(s, project, video, min_cues=1)
    )
    assert tracks
    row = next(t for t in tracks if t.caption_key == key)
    key_again, plans = run_real(
        conn,
        project,
        lambda s: video_captions.write_track(
            s,
            project,
            video,
            existing=row,
            source='sidecar',
            language='en',
            label='Plan 2',
            vtt_key='projects/plan/captions/plan.vtt',
            cues=cues,
        ),
    )
    assert key_again == key
    _clean(plans, 'video_captions', 'video_caption_text')


def test_a_videos_face_tracks_are_replaced_by_the_photo_key(world) -> None:
    conn, params = world
    project = params['p']
    row = conn.execute(
        'SELECT photo_key, track_no, start_s, end_s, exemplar_face_key, n_faces FROM video_face_tracks '
        'WHERE project_id = %s ORDER BY photo_key LIMIT 1',
        (project,),
    ).fetchone()
    track = Track(row[1], row[2], row[3], row[4], (row[4],))
    _, plans = run_real(
        conn,
        project,
        lambda s: video_face_tracks.replace_tracks(s, project, row[0], [track], {}),
    )
    assert len(plans) == 2
    _clean(plans, 'video_face_tracks')


def test_the_people_visible_faces_probe_the_face_state_of_the_project(world) -> None:
    conn, params = world
    project = params['p']
    statement = (
        'SELECT count(*) FROM (SELECT 1 FROM faces f WHERE f.project_id = %(p)s AND '
        f'({video_face_tracks.PEOPLE_VISIBLE.replace(":p", "%(p)s")}) LIMIT 1000) q'
    )
    plan = plan_of(conn, statement, {'p': project}, project=project)
    assert 'ix_face_state_project_id' in plan or 'pk_face_state' in plan, plan
    assert_plan(plan, never_scanned=('face_state',))


def test_the_boxes_of_a_window_of_stills_are_replaced_by_the_frame_key_set(world) -> None:
    conn, params = world
    project, video = params['p'], params['video']
    detector = analyser(conn, 'detector', 'plan-still-boxes')
    frames = params['frames'][:3]
    boxed = {
        frame: [
            video_still_boxes.StillBoxWrite(
                video_still_boxes.OBJECT_SOURCE, 0, None, 'car', [0.1, 0.1, 0.5, 0.5], 0.9
            )
        ]
        for frame in frames
    }
    analysers = video_still_boxes.BoxAnalysers({video_still_boxes.OBJECT_SOURCE: detector})
    _, plans = run_real(
        conn,
        project,
        lambda s: video_still_boxes.replace_still_boxes(s, project, video, analysers, boxed),
    )
    assert len(plans) >= 3
    _clean(plans, 'video_still_boxes', 'video_frames')
