"""Plans of the two lists the prepare-ahead job reads (pending the wave run: PostgreSQL 18).

Read against the library the G0a plan test builds, through its ``planner`` fixture, as the application role under
row-level security (``_app_plan.app_explain``): the statements are the repository's own text. Today's pick and a
highlight are seeded for every video of the project in a transaction that is rolled back, so the planner reads the
real size of the tables.
"""

from __future__ import annotations

import datetime as dt
import re
from typing import Any

import _library_seed as seed
import pytest
import test_library_index_plans as library_plans
from _app_plan import app_explain

from src.db.repos import video_prepare_reads as reads


pytestmark = pytest.mark.db

planner = library_plans.planner  # the fixture that builds (or reads) the library of the gate


def sql_of(statement: Any) -> str:
    """The repository statement with psycopg's parameter style."""
    return re.sub(r':([a-z_]+)', r'%(\1)s', statement.text)


def _seeded_plan(planner: Any, statement: Any, extra: dict[str, Any]) -> str:
    conn, base = planner
    project = base['p']
    with conn.transaction(force_rollback=True):
        with seed.unchecked_loading(conn):
            conn.execute(
                'INSERT INTO featured_log (project_id, featured_on, photo_key) '
                "SELECT project_id, (now() AT TIME ZONE 'UTC')::date, photo_key FROM library_videos WHERE project_id = %s",
                (project,),
            )
            conn.execute(
                'INSERT INTO video_highlights (project_id, photo_key, start_s, end_s, score, reasons, method) '
                "SELECT project_id, photo_key, 1.0, 6.0, (photo_key %% 1000) / 1000.0, ARRAY['faces'], 'plan' "
                'FROM library_videos WHERE project_id = %s',
                (project,),
            )
        conn.execute('ANALYZE featured_log, video_highlights')
        rows = app_explain(
            conn,
            'EXPLAIN ' + sql_of(statement),
            {'project': project, 'n': 50, **extra},
            project=project,
        ).fetchall()
    return '\n'.join(r[0] for r in rows)


def test_todays_pick_is_read_by_the_primary_key_of_the_featured_log(planner) -> None:
    plan = _seeded_plan(planner, reads.TODAYS_PICK_SQL, {'day': dt.datetime.now(dt.UTC).date()})
    assert 'pk_featured_log' in plan, plan
    assert 'Seq Scan on featured_log' not in plan, plan
    assert 'Seq Scan on library_videos' not in plan, plan


def test_the_best_highlights_are_read_in_score_order_from_their_index_and_stop_at_the_limit(
    planner,
) -> None:
    plan = _seeded_plan(planner, reads.BEST_HIGHLIGHTS_SQL, {})
    assert 'ix_video_highlights_score' in plan, plan
    assert 'Seq Scan on video_highlights' not in plan, plan
    assert 'Seq Scan on library_videos' not in plan, plan
    assert 'Sort' not in plan, plan


def test_the_modes_made_are_read_by_the_photo_mode_key_never_by_a_scan(planner) -> None:
    for statement, extra in (
        (reads.TODAYS_PICK_SQL, {'day': dt.datetime.now(dt.UTC).date()}),
        (reads.BEST_HIGHLIGHTS_SQL, {}),
    ):
        plan = _seeded_plan(planner, statement, extra)
        assert 'uq_video_playables_photo_mode' in plan, plan
        assert 'Seq Scan on video_playables' not in plan, plan
