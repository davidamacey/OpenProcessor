"""Plan of the statement a memory reads its videos' clip facts with (pending the wave run: PostgreSQL 18).

Read against the library the G0a plan test builds, through its ``planner`` fixture, as the application role
under row-level security (``_app_plan.app_explain``): the statement is the repository's own text, not a
copy. The videos are marked ``video`` and given a highlight inside a transaction that is rolled back, so the
planner reads the real size of the tables.
"""

from __future__ import annotations

import re
from typing import Any

import _library_seed as seed
import pytest
import test_library_index_plans as library_plans
from _app_plan import app_explain

from src.db.repos import memory_clip_reads as reads


pytestmark = pytest.mark.db

planner = library_plans.planner  # the fixture that builds (or reads) the library of the gate
KEYS = 500


def sql_of(statement: Any) -> str:
    """The repository statement with psycopg's parameter style."""
    return re.sub(r'(?<!:):([a-z_]+)', r'%(\1)s', statement.text)


def test_the_clip_facts_of_a_set_of_photos_are_read_by_primary_keys(planner) -> None:
    conn, base = planner
    project = base['p']
    with conn.transaction(force_rollback=True):
        with seed.unchecked_loading(conn):
            conn.execute(
                "UPDATE photo_state SET media_kind = 'video' WHERE project_id = %s AND photo_key IN "
                '(SELECT photo_key FROM library_videos WHERE project_id = %s)',
                (project, project),
            )
            conn.execute(
                'INSERT INTO video_highlights (project_id, photo_key, start_s, end_s, score, reasons, method) '
                "SELECT project_id, photo_key, 1.0, 6.0, 0.5, ARRAY['faces'], 'plan' "
                'FROM library_videos WHERE project_id = %s',
                (project,),
            )
        conn.execute('ANALYZE photo_state, library_videos, video_highlights')
        keys = [
            r[0]
            for r in conn.execute(
                'SELECT photo_key FROM library_videos WHERE project_id = %s ORDER BY photo_key LIMIT %s',
                (project, KEYS),
            ).fetchall()
        ]
        rows = app_explain(
            conn,
            'EXPLAIN ' + sql_of(reads.VIDEOS_SQL),
            {'keys': keys, 'project': project},
            project=project,
        ).fetchall()
    plan = '\n'.join(r[0] for r in rows)
    assert 'Seq Scan on photo_state' not in plan, plan
    assert 'Seq Scan on library_videos' not in plan, plan
    assert 'Seq Scan on video_highlights' not in plan, plan
