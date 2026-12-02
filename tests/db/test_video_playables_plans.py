"""Plans of the statements ``db/repos/video_playables.py`` runs (pending the wave run: PostgreSQL 18).

Read against the library the G0a plan test builds (300 playables, 200 ready, a neighbour project),
through its ``planner`` fixture; the statements are the repository's own text, not copies. The row of
one (project, video, mode) and the touch use the unique index or the (video_key) index (the planner
may take either: a video has at most two rows); the eviction's page uses
``ix_video_playables_lru`` and never scans the table. ``total_bytes`` and the dead-row read scan
``video_playables`` on purpose (and ``project_keys`` the small ``projects`` table): the table holds at most the cache's rows (a version is at least one
file of the bound), so the test asserts its row count stays under 10,000 and prints the plans.
"""

from __future__ import annotations

import datetime as dt
import re
from typing import Any

import pytest
import test_library_index_plans as library_plans

from src.db.repos import video_playables as repo


pytestmark = pytest.mark.db

planner = library_plans.planner  # the fixture that builds (or reads) the library of the gate
explain = library_plans.explain
MAX_ROWS = 10_000
UNIQUE = 'uq_video_playables_video_mode'
VIDEO_KEY = 'ix_video_playables_video_key'
LRU = 'ix_video_playables_lru'


def sql_of(statement: Any) -> str:
    """The repository statement with psycopg's parameter style."""
    return re.sub(r':([a-z_]+)', r'%(\1)s', statement.text)


@pytest.fixture
def params(planner) -> dict[str, Any]:
    conn, base = planner
    row = conn.execute(
        'SELECT video_key, mode FROM video_playables WHERE project_id = %s ORDER BY playable_key LIMIT 1',
        (base['p'],),
    ).fetchone()
    return {
        'project': base['p'],
        'image_id': conn.execute(
            'SELECT ph.image_id FROM library_videos v JOIN photos ph ON ph.photo_key = v.photo_key '
            'WHERE v.video_key = %s',
            (row[0],),
        ).fetchone()[0],
        'video_key': row[0],
        'mode': row[1],
        'grace': 60.0,
        'dead': list(repo.DEAD_JOB_STATUSES),
        'cutoff': dt.datetime.now(dt.UTC),
        'after_at': dt.datetime(2000, 1, 1, tzinfo=dt.UTC),
        'after_key': 0,
        'limit': 100,
        'project_key': conn.execute(
            'SELECT lock_key FROM projects WHERE id = %s', (base['p'],)
        ).fetchone()[0],
        'image_ids': [
            r[0]
            for r in conn.execute(
                'SELECT ph.image_id FROM library_videos v JOIN photos ph ON ph.photo_key = v.photo_key '
                'WHERE v.project_id = %s LIMIT 100',
                (base['p'],),
            )
        ],
    }


CASES = (
    ((UNIQUE, VIDEO_KEY), repo._VIEW),
    ((UNIQUE, VIDEO_KEY), repo._TOUCH),
    ((LRU,), repo._LRU_FIRST),
    ((LRU,), repo._LRU_NEXT),
)


@pytest.mark.parametrize(
    ('indexes', 'statement'), CASES, ids=[f'{"/".join(c[0])}:{i}' for i, c in enumerate(CASES)]
)
def test_each_playable_statement_uses_its_index_and_never_scans_the_table(
    planner,
    params,
    indexes: tuple[str, ...],
    statement: Any,
) -> None:
    conn, _ = planner
    plan = explain(conn, sql_of(statement), params)
    assert any(index in plan for index in indexes), f'none of {indexes} is used:\n{plan}'
    assert 'Seq Scan on video_playables' not in plan, plan


def test_the_play_routes_one_statement_reads_the_video_and_its_row_by_index(
    planner, params
) -> None:
    """The video by its wire id, its row of one mode and the job: no scan of either large table."""
    conn, _ = planner
    plan = explain(conn, sql_of(repo._VIEW_BY_VIDEO), params)
    assert 'uq_photos_image_id' in plan, plan
    assert any(index in plan for index in (UNIQUE, VIDEO_KEY)), plan
    assert 'Seq Scan on library_videos' not in plan, plan
    assert 'Seq Scan on video_playables' not in plan, plan


def test_the_orphan_check_reads_the_video_index_and_never_scans_the_videos(planner, params) -> None:
    conn, _ = planner
    plan = explain(conn, sql_of(repo._WITHOUT_ROW), params)
    assert 'uq_photos_image_id' in plan, plan
    assert 'Seq Scan on library_videos' not in plan, plan


def test_the_two_statements_that_scan_by_design_read_a_bounded_table(
    planner,
    params,
    capsys: pytest.CaptureFixture[str],
) -> None:
    conn, _ = planner
    rows = conn.execute('SELECT count(*) FROM video_playables').fetchone()[0]
    assert rows < MAX_ROWS
    with capsys.disabled():
        for name, statement in (
            ('total_bytes', repo._TOTAL),
            ('dead_rows', repo._DEAD_ROWS),
            ('project_keys', repo._PROJECT_KEYS),
        ):
            print(f'\n-- {name} ({rows} rows)\n{explain(conn, sql_of(statement), params)}')
