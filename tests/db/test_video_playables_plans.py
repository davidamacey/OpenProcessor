"""Plans of the statements ``db/repos/video_playables.py`` runs (pending the wave run: PostgreSQL 18).

Read against the library the G0a plan test builds (300 playables, 200 ready, a neighbour project),
through its ``planner`` fixture; the statements are the repository's own text, not copies. The row of
one (photo, mode), the touch, the insert and the find use ``uq_video_playables_photo_mode``; the two arms of the
job's source (a video, a Live still's clip) and the clip read are planned on a Live still seeded in a transaction
that is rolled back; the eviction's page uses
``ix_video_playables_lru`` and never scans the table. ``total_bytes`` and the dead-row read scan
``video_playables`` on purpose (and ``project_keys`` the small ``projects`` table): the table holds at most the cache's rows (a version is at least one
file of the bound), so the test asserts its row count stays under 10,000 and prints the plans.
"""

from __future__ import annotations

import datetime as dt
import re
import uuid
from typing import Any

import pytest
import test_library_index_plans as library_plans
from _site_plan import plan_of

from src.db.repos import video_playables as repo


pytestmark = pytest.mark.db

planner = library_plans.planner  # the fixture that builds (or reads) the library of the gate
PG_SEED = library_plans.PG_SEED  # the seed it reads: the cache hands the module its own copy

MAX_ROWS = 10_000
UNIQUE = 'uq_video_playables_photo_mode'
LRU = 'ix_video_playables_lru'


def sql_of(statement: Any) -> str:
    """The repository statement with psycopg's parameter style."""
    return re.sub(r'(?<!:):([a-z_]+)', r'%(\1)s', statement.text)


@pytest.fixture
def params(planner) -> dict[str, Any]:
    conn, base = planner
    row = conn.execute(
        'SELECT photo_key, mode FROM video_playables WHERE project_id = %s ORDER BY playable_key LIMIT 1',
        (base['p'],),
    ).fetchone()
    return {
        'project': base['p'],
        'image_id': conn.execute(
            'SELECT image_id FROM photos WHERE photo_key = %s', (row[0],)
        ).fetchone()[0],
        'photo_key': row[0],
        'job_id': uuid.uuid4(),
        'mode': row[1],
        'attempts': 2,
        'digest': 'facts',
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
    ((UNIQUE,), repo._VIEW),
    ((UNIQUE,), repo._TOUCH),
    ((UNIQUE,), repo._FIND),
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
    plan = plan_of(conn, sql_of(statement), params)
    assert any(index in plan for index in indexes), f'none of {indexes} is used:\n{plan}'
    assert 'Seq Scan on video_playables' not in plan, plan


def test_the_play_routes_one_statement_reads_the_video_and_its_row_by_index(
    planner, params
) -> None:
    """The video by its wire id, its row of one mode and the job: no scan of either large table."""
    conn, _ = planner
    plan = plan_of(conn, sql_of(repo._VIEW_BY_PHOTO), params)
    assert 'uq_photos_image_id' in plan, plan
    assert UNIQUE in plan, plan
    assert 'uq_library_videos_photo' in plan, plan
    assert 'Seq Scan on library_videos' not in plan, plan
    assert 'Seq Scan on motion_clips' not in plan, plan
    assert 'Seq Scan on video_playables' not in plan, plan


def test_the_orphan_check_reads_the_video_index_and_never_scans_the_videos(planner, params) -> None:
    conn, _ = planner
    plan = plan_of(conn, sql_of(repo._WITHOUT_ROW), params)
    assert 'uq_photos_image_id' in plan, plan
    assert 'Seq Scan on photos' not in plan, plan
    assert 'Seq Scan on motion_clips' not in plan, plan


def test_a_new_row_is_arbitrated_by_the_photo_mode_key(planner, params) -> None:
    conn, _ = planner
    plan = plan_of(conn, sql_of(repo._INSERT), params)
    assert f'Conflict Arbiter Indexes: {UNIQUE}' in plan, plan


def test_the_folder_rows_of_the_cache_join_the_photo_by_its_key(planner, params) -> None:
    conn, _ = planner
    plan = plan_of(conn, sql_of(repo._DEAD_ROWS), params)
    assert 'Seq Scan on photos' not in plan, plan


def _seed_live_still(conn: Any, project: Any) -> Any:
    """A Live still with its clip, its facts and a prepared copy, in the caller's rolled-back transaction."""
    photo = conn.execute(
        "SELECT photo_key FROM photos WHERE project_id = %s AND media_kind = 'photo' "
        'ORDER BY photo_key LIMIT 1',
        (project,),
    ).fetchone()[0]
    conn.execute(
        'INSERT INTO photo_files (photo_key, project_id, role, storage_key, size_bytes) '
        "VALUES (%s, %s, 'motion', 'plan/live.mov', 900)",
        (photo, project),
    )
    conn.execute(
        'INSERT INTO motion_clips (project_id, photo_key, storage_key, tracks_reader, size_bytes) '
        "VALUES (%s, %s, 'plan/live.mov', '3', 900)",
        (project, photo),
    )
    job = uuid.uuid4()
    conn.execute(
        'INSERT INTO video_playables (project_id, photo_key, mode, state, job_id) '
        "VALUES (%s, %s, 'remux', 'preparing', %s)",
        (project, photo, job),
    )
    image = conn.execute('SELECT image_id FROM photos WHERE photo_key = %s', (photo,)).fetchone()[0]
    return photo, image, job


def test_the_job_source_reads_a_video_and_a_live_clip_by_their_keys(planner) -> None:
    from src.db.repos import playable_sources as sources

    conn, base = planner
    project = base['p']
    with conn.transaction(force_rollback=True):
        photo, image, job = _seed_live_still(conn, project)
        params = {'project': project, 'image_id': image, 'mode': 'remux', 'job_id': job}
        clip = plan_of(conn, sql_of(sources.JOB_SOURCE_SQL), params)
        found = plan_of(conn, sql_of(sources.MOTION_SOURCE_SQL), {'photo_key': photo})
    assert 'uq_photos_image_id' in clip, clip
    assert UNIQUE in clip, clip
    assert 'uq_library_videos_photo' in clip, clip
    assert 'pk_motion_clips' in clip, clip
    assert 'pk_photo_files' in clip, clip
    for table in ('photos', 'library_videos', 'motion_clips', 'photo_files', 'video_playables'):
        assert f'Seq Scan on {table}' not in clip, clip
    assert 'pk_photo_files' in found, found
    assert 'Seq Scan on photo_files' not in found, found


def test_a_clips_facts_are_written_by_the_primary_key_of_the_still(planner) -> None:
    from sqlalchemy.dialects import postgresql
    from sqlalchemy.dialects.postgresql import insert as pg_insert

    from src.db.models.library import MotionClip

    conn, base = planner
    project = base['p']
    insert = pg_insert(MotionClip).values(
        project_id=project, photo_key=1, storage_key='k', tracks_reader='3', size_bytes=1
    )
    statement = insert.on_conflict_do_update(
        index_elements=['photo_key'], set_={'size_bytes': insert.excluded.size_bytes}
    )
    compiled = str(statement.compile(dialect=postgresql.dialect()))
    assert 'ON CONFLICT (photo_key) DO UPDATE' in compiled
    with conn.transaction(force_rollback=True):
        photo, _image, _job = _seed_live_still(conn, project)
        plan = plan_of(
            conn,
            'INSERT INTO motion_clips (project_id, photo_key, storage_key, tracks_reader, size_bytes) '
            "VALUES (%(project)s, %(photo)s, 'k', '3', 1) ON CONFLICT (photo_key) DO UPDATE "
            'SET size_bytes = excluded.size_bytes',
            {'project': project, 'photo': photo},
        )
    assert 'Conflict Arbiter Indexes: pk_motion_clips' in plan, plan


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
            print(f'\n-- {name} ({rows} rows)\n{plan_of(conn, sql_of(statement), params)}')
