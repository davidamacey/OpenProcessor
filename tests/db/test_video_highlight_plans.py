"""Plans of the statements the hover preview and the prepare-ahead tick read about a video's highlight (pending
the wave run: PostgreSQL 18).

Read against the library the G0a plan test builds, through its ``planner`` fixture, as the application role under
row-level security (``_app_plan.app_explain``): the statements are the repositories' own text, not copies. A
highlight is seeded for every video of the project (in a transaction that is rolled back), so the planner reads
the real size of the table rather than an empty one.
"""

from __future__ import annotations

import re
from typing import Any

import _library_seed as seed
import pytest
import test_library_index_plans as library_plans
from _app_plan import app_explain
from _site_plan import assert_plan, plan_of_call

from src.db.repos import library_video_reads, video_highlight_reads as reads


pytestmark = pytest.mark.db

planner = library_plans.planner  # the fixture that builds (or reads) the library of the gate
HIGHLIGHT_PK = 'pk_video_highlights'
VIDEO_BY_PHOTO = (
    'uq_library_videos_photo'  # the key of a video's facts moved from video_key to photo_key
)


def sql_of(statement: Any) -> str:
    """The repository statement with psycopg's parameter style."""
    return re.sub(r':([a-z_]+)', r'%(\1)s', statement.text)


def test_the_start_of_a_highlight_is_read_by_the_primary_keys_of_both_tables(planner) -> None:
    conn, base = planner
    project = base['p']
    with conn.transaction(force_rollback=True):
        with seed.unchecked_loading(conn):
            conn.execute(
                'INSERT INTO video_highlights (project_id, photo_key, start_s, end_s, score, reasons, method) '
                "SELECT project_id, photo_key, 1.0, 6.0, 0.5, ARRAY['faces'], 'plan' "
                'FROM library_videos WHERE project_id = %s',
                (project,),
            )
        conn.execute('ANALYZE video_highlights')
        photo_key = conn.execute(
            'SELECT photo_key FROM library_videos WHERE project_id = %s ORDER BY photo_key LIMIT 1',
            (project,),
        ).fetchone()[0]
        rows = app_explain(
            conn,
            'EXPLAIN ' + sql_of(reads.START_SQL),
            {'photo_key': photo_key, 'project': project},
            project=project,
        ).fetchall()
    plan = '\n'.join(r[0] for r in rows)
    assert HIGHLIGHT_PK in plan, plan
    assert 'Seq Scan on video_highlights' not in plan, plan
    # the facts of the same video are read by its photo key: the highlight's start no longer joins them
    facts = plan_of_call(
        conn,
        lambda session: library_video_reads.facts_by_photo_keys(session, project, [photo_key]),
        project=project,
    )
    assert_plan(facts, (VIDEO_BY_PHOTO,), never_scanned=('library_videos',))
