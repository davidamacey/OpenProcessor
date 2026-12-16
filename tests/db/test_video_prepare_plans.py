"""Plans of the two lists the prepare-ahead job reads (pending the wave run: PostgreSQL 18).

Read against the library the G0a plan test builds, through its ``planner`` fixture, as the application role under
row-level security (``_app_plan.app_explain``): the statements are the repository's own text. Today's pick and a
highlight are seeded for every video of the project in a transaction that is rolled back, so the planner reads the
real size of the tables. The library's videos are made videos in ``photos`` and ``photo_state`` (the shared seed
registers their ``library_videos`` rows on photos of kind ``photo``, so the statements' ``media_kind = 'video'``
matches nothing and the planner reads an empty set), and the featured log is spread over 600 days, a few photos a
day, as a year and a half of picks is: a day's pick is a handful of rows, not every video of the library.
"""

from __future__ import annotations

import datetime as dt
import uuid
from contextlib import contextmanager
from typing import TYPE_CHECKING, Any

import _library_seed as seed
import pytest
import test_library_index_plans as library_plans
from _site_plan import plan_of

from src.db.repos import video_prepare_reads as reads
from src.domain.video_analysis import STORYBOARD_VERSION


if TYPE_CHECKING:
    from collections.abc import Iterator


pytestmark = pytest.mark.db

planner = library_plans.planner  # the fixture that builds (or reads) the library of the gate
PG_SEED = library_plans.PG_SEED  # the seed it reads: the cache hands the module its own copy


@contextmanager
def _seeded(planner: Any, *, analysed: bool = False) -> Iterator[tuple[Any, uuid.UUID]]:
    """The library's videos made as the nightly one has them (featured, highlighted, optionally analysed), in a
    transaction rolled back after."""
    conn, base = planner
    project = base['p']
    with conn.transaction(force_rollback=True):
        with seed.unchecked_loading(conn):
            for table in ('photo_state', 'photos'):
                conn.execute(
                    f"UPDATE {table} SET media_kind = 'video' WHERE photo_key IN "  # nosec B608  fixed names
                    '(SELECT photo_key FROM library_videos WHERE project_id = %s)',
                    (project,),
                )
            conn.execute(
                'INSERT INTO featured_log (project_id, featured_on, photo_key) '
                "SELECT project_id, (now() AT TIME ZONE 'UTC')::date - (row_number() OVER (ORDER BY photo_key) %% 600)::int, "
                'photo_key FROM library_videos WHERE project_id = %s',
                (project,),
            )
            conn.execute(
                'INSERT INTO video_highlights (project_id, photo_key, start_s, end_s, score, reasons, method) '
                "SELECT project_id, photo_key, 1.0, 6.0, (photo_key %% 1000) / 1000.0, ARRAY['faces'], 'plan' "
                'FROM library_videos WHERE project_id = %s',
                (project,),
            )
            if analysed:
                # the nightly library: every video analysed, the storyboard of the current method on all but a fiftieth
                conn.execute(
                    'UPDATE library_videos SET analysed_at = now(), storyboard = CASE WHEN photo_key %% 50 = 0 '
                    "THEN NULL ELSE jsonb_build_object('version', %s::text) END WHERE project_id = %s",
                    (STORYBOARD_VERSION, project),
                )
        conn.execute('ANALYZE featured_log, video_highlights, photo_state, photos, library_videos')
        yield conn, project


def _binds(project: uuid.UUID, **extra: Any) -> dict[str, Any]:
    return {'project': project, 'n': 50, 'version': STORYBOARD_VERSION, **extra}


def test_todays_pick_is_read_by_the_primary_key_of_the_featured_log(planner) -> None:
    with _seeded(planner) as (conn, project):
        plan = plan_of(
            conn,
            reads.TODAYS_PICK_SQL.text,
            _binds(project, day=dt.datetime.now(dt.UTC).date()),
            project=project,
        )
    assert 'pk_featured_log' in plan, plan
    assert 'Seq Scan on featured_log' not in plan, plan
    assert 'Seq Scan on library_videos' not in plan, plan


def test_the_best_highlights_are_read_in_score_order_from_their_index_and_stop_at_the_limit(
    planner,
) -> None:
    with _seeded(planner) as (conn, project):
        plan = plan_of(conn, reads.BEST_HIGHLIGHTS_SQL.text, _binds(project), project=project)
    assert 'ix_video_highlights_score' in plan, plan
    assert 'Seq Scan on video_highlights' not in plan, plan
    assert 'Seq Scan on library_videos' not in plan, plan
    assert 'Sort' not in plan, plan


def test_the_modes_made_are_read_by_the_photo_mode_key_never_by_a_scan(planner) -> None:
    for statement, extra in (
        (reads.TODAYS_PICK_SQL, {'day': dt.datetime.now(dt.UTC).date()}),
        (reads.BEST_HIGHLIGHTS_SQL, {}),
    ):
        with _seeded(planner) as (conn, project):
            plan = plan_of(conn, statement.text, _binds(project, **extra), project=project)
        assert 'uq_video_playables_photo_mode' in plan, plan
        assert 'Seq Scan on video_playables' not in plan, plan


def test_the_live_clips_of_today_are_read_by_the_featured_log_the_clip_key_and_the_photo_state(
    planner,
) -> None:
    conn, base = planner
    project = base['p']
    with conn.transaction(force_rollback=True):
        with seed.unchecked_loading(conn):
            conn.execute(
                'INSERT INTO motion_clips (project_id, photo_key, storage_key, tracks_reader, size_bytes) '
                "SELECT project_id, photo_key, 'plan/' || photo_key || '.mov', '3', 900 FROM photos "
                "WHERE project_id = %s AND media_kind = 'photo' ORDER BY photo_key LIMIT 200",
                (project,),
            )
            conn.execute(
                'INSERT INTO featured_log (project_id, featured_on, photo_key) '
                "SELECT project_id, (now() AT TIME ZONE 'UTC')::date, photo_key FROM motion_clips "
                'WHERE project_id = %s',
                (project,),
            )
        conn.execute('ANALYZE featured_log, motion_clips')
        plan = plan_of(
            conn,
            reads.TODAYS_LIVE_SQL.text,
            {'project': project, 'n': 50, 'day': dt.datetime.now(dt.UTC).date()},
            project=project,
        )
    # the log by its key or by its photo index (the planner takes either for a day's two hundred rows)
    assert 'pk_featured_log' in plan or 'ix_featured_log_photo' in plan, plan
    assert 'pk_motion_clips' in plan, plan
    assert 'uq_video_playables_photo_mode' in plan, plan
    for table in ('featured_log', 'motion_clips', 'photo_state', 'video_playables'):
        assert f'Seq Scan on {table}' not in plan, plan


def test_the_analysed_videos_with_no_storyboard_are_read_by_their_unique_photo_key(
    planner,
) -> None:
    """The nightly check's list (no storyboard or one of another version, a filter on the row read): the project's videos by ``uq_library_videos_photo`` after the last page, each photo
    and state by its primary key, at most ``n`` rows, never a scan of the videos or a sort."""
    with _seeded(planner, analysed=True) as (conn, project):
        plan = plan_of(
            conn, reads.OUTDATED_STORYBOARD_SQL.text, _binds(project, after=0), project=project
        )
    assert 'uq_library_videos_photo' in plan, plan
    assert 'pk_photos' in plan, plan
    assert 'Seq Scan on library_videos' not in plan, plan
    assert 'Sort' not in plan, plan
    assert 'uq_video_playables_photo_mode' in plan, plan


def test_the_storyboard_attempts_are_read_by_the_idempotency_key_index(planner) -> None:
    conn, base = planner
    project = base['p']
    with conn.transaction(force_rollback=True):
        # a library's jobs table holds its finished jobs of every kind (the gate's library holds almost none, and
        # a table of a few rows is read whole by design); a tenth of them storyboards, each with its key
        conn.execute(
            'INSERT INTO jobs (project_id, kind, queue, status, max_queue_wait, requested_by, idempotency_key, '
            "finished_at) SELECT %s, CASE WHEN g %% 10 = 0 THEN 'library_video_storyboard' ELSE 'library_places' "
            "END, 'library', 'completed', interval '1 hour', 'system', 'video-storyboard:' || g || ':abc:0', now() "
            'FROM generate_series(1, 20000) g',
            (project,),
        )
        conn.execute('ANALYZE jobs')
        plan = plan_of(
            conn,
            reads.STORYBOARD_ATTEMPTS_SQL.text,
            {
                'project': project,
                'kind': 'library_video_storyboard',
                'keys': [f'video-storyboard:{n}:abc:0' for n in range(500)],
            },
            project=project,
        )
    assert 'uq_jobs_idempotency' in plan, plan
    assert 'Seq Scan on jobs' not in plan, plan
