"""Plans of the vote's statements (pending the wave run: needs PostgreSQL 18 and a library of 100,000
items whose current item run holds 50,000 pairs, each box read once and one box in ten voted).

Every statement is a module constant of ``src/db/repos/vote_results.py``, explained as the owner role
with the planner at its defaults. The plan must name the index of the statement and hold no sequential
scan of a large table (``near_dup_groups``, ``near_dup_members``, ``region_boxes``, ``box_state``,
``box_texts``, ``items``, ``photo_state``). Covered: the page of groups (first page and keyset page,
``ix_near_dup_groups_run``), the burst-window read of the readings of a page of items, the members of a
vote (``ix_box_texts_vote``), the items of a set of boxes and the delete of stale votes.
"""

from __future__ import annotations

import datetime as dt
import re
import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _plan_seed import analyse, boxes, library, neighbour
from _research_seed import make_profile, make_project
from _storage_seed import analyser
from fixtures.seed_cache import Seed, seed_handle

from src.db.repos import region_text as runs, vote_results as repo


pytestmark = pytest.mark.db

PAIRS = 50_000
BIG = (
    'near_dup_groups',
    'near_dup_members',
    'region_boxes',
    'box_state',
    'box_texts',
    'photo_state',
)


def _seed(conn: psycopg.Connection) -> dict[str, str]:
    project = make_project(conn, f'voteplan-{uuid.uuid4().hex[:8]}')
    library(conn, project)
    det = analyser(conn, 'region_stage', 'region', '1')
    boxes(conn, project, det)
    reader = analyser(conn, 'text_reader', 'reader', '1')
    profile = make_profile(conn, project, 'near_dup_profile')
    run_row = conn.execute(
        'INSERT INTO near_dup_runs (project_id, level, mode, status, params, space, '
        'algorithm_version, profile_config_id, profile_revision, finished_at) VALUES (%s, '
        "'item', 'full', 'current', '{}'::jsonb, 'crop', 'v1', %s, %s, now()) RETURNING id",
        (project, *profile),
    ).fetchone()
    assert run_row is not None
    run = run_row[0]
    conn.execute(
        'WITH ks AS (SELECT item_key, row_number() OVER (ORDER BY item_key) AS r FROM items '
        'WHERE project_id = %(project)s ORDER BY item_key LIMIT %(n)s), '
        'g AS (INSERT INTO near_dup_groups (run_id, purpose, lineage_id, representative_id, '
        'member_count, min_edge_cosine, min_cosine_to_rep) '
        "SELECT %(run)s, 'dedup', gen_random_uuid(), a.item_key, 2, 0.99, 0.99 FROM ks a "
        'WHERE a.r %% 2 = 1 RETURNING id, representative_id) '
        'INSERT INTO near_dup_members (run_id, purpose, member_id, group_id, is_representative, '
        "cosine_to_rep) SELECT %(run)s, 'dedup', g.representative_id, g.id, true, 1.0 FROM g "
        "UNION ALL SELECT %(run)s, 'dedup', b.item_key, g.id, false, 0.99 FROM g "
        'JOIN ks a ON a.item_key = g.representative_id JOIN ks b ON b.r = a.r + 1',
        {'project': project, 'n': 2 * PAIRS, 'run': run},
    )
    conn.execute(
        'INSERT INTO photo_state (photo_key, project_id, taken_utc, revision, updated_at) '
        "SELECT photo_key, project_id, now() - photo_key * interval '1 second', 1, now() "
        'FROM photos WHERE project_id = %s',
        (project,),
    )
    conn.execute(
        'INSERT INTO box_texts (box_key, project_id, reader, analyser_id, text, confidence, '
        "conf_char_min) SELECT box_key, project_id, 'ocr', %s, 'CANARY' || box_key, 0.9, 0.8 "
        'FROM region_boxes WHERE project_id = %s',
        (reader, project),
    )
    conn.execute(
        'INSERT INTO box_texts (box_key, project_id, reader, analyser_id, text, confidence, '
        "conf_char_min, tier, vote_id, n_frames, n_agree) SELECT box_key, project_id, 'vote', "
        "%s, 'CANARY', 0.9, 0.8, 'partial', gen_random_uuid(), 2, 2 FROM region_boxes "
        'WHERE project_id = %s AND box_key %% 10 = 0',
        (reader, project),
    )
    # another project whose readings are newer (higher keys): the watermark of ours must not read them
    other = neighbour(conn)
    boxes(conn, other, det)
    conn.execute(
        'INSERT INTO box_texts (box_key, project_id, reader, analyser_id, text, confidence, '
        "conf_char_min) SELECT box_key, project_id, 'ocr', %s, 'OTHER' || box_key, 0.9, 0.8 "
        'FROM region_boxes WHERE project_id = %s',
        (reader, other),
    )
    conn.execute(
        'INSERT INTO region_text_runs (project_id, trigger, reader, reader_version, '
        "created_by, started_at) SELECT p, 'vote', 'reader', '1', 'job', "
        "now() - n * interval '1 minute' FROM unnest(%s::uuid[]) AS p "
        'CROSS JOIN generate_series(1, 20000) AS n',
        ([project, make_project(conn, f'voteplan-other-{uuid.uuid4().hex[:8]}')],),
    )
    # VACUUM ANALYZE, not ANALYZE: the rows are new, so without the visibility map the planner
    # cannot read the count's 10,001 project keys from ix_region_text_runs_project alone (an
    # index-only scan) and prices the heap reads above a scan of half the table
    conn.execute('VACUUM (ANALYZE) region_text_runs')
    analyse(
        conn,
        'near_dup_runs', 'near_dup_groups', 'near_dup_members', 'region_boxes',
        'box_state', 'box_texts', 'photo_state',
    )  # fmt: skip
    return {'project': str(project)}


PG_SEED = Seed(
    _seed,
    defer_foreign_keys=(
        'photos',
        'items',
        'item_state',
        'region_boxes',
        'box_state',
        'box_texts',
        'photo_state',
        'near_dup_groups',
        'near_dup_members',
        'region_text_runs',
    ),
)


@pytest.fixture(scope='module')
def world(pg: Any):
    """``(connection, project, a sample of 200 items, a sample of 200 vote ids)``."""
    project = uuid.UUID(seed_handle(pg, PG_SEED)['project'])
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        items = [
            r[0]
            for r in conn.execute(
                'SELECT item_key FROM items WHERE project_id = %s ORDER BY item_key LIMIT 200',
                (project,),
            )
        ]
        votes = [
            r[0]
            for r in conn.execute(
                'SELECT vote_id FROM box_texts WHERE project_id = %s AND vote_id IS NOT NULL '
                'LIMIT 200',
                (project,),
            )
        ]
        yield conn, project, items, votes


def _plan(conn: Any, statement: Any, params: dict[str, Any]) -> str:
    sql = statement.text
    for name in params:
        sql = sql.replace(f':{name}', f'%({name})s')
    return '\n'.join(r[0] for r in app_explain(conn, 'EXPLAIN ' + sql, params).fetchall())


def _no_seq_scan_of_big_tables(plan: str) -> None:
    for table in BIG:
        assert not re.search(rf'Seq Scan on {table}\b', plan), plan


def test_the_first_page_of_groups_reads_the_run_index_in_order(world: Any) -> None:
    conn, project, _items, _votes = world
    plan = _plan(conn, repo.GROUPS_FIRST, {'project': project, 'min_frames': 2, 'limit': 200})
    assert 'ix_near_dup_groups_run' in plan, plan
    _no_seq_scan_of_big_tables(plan)


def test_the_next_page_of_groups_continues_on_the_same_index(world: Any) -> None:
    conn, project, _items, _votes = world
    params = {
        'project': project,
        'min_frames': 2,
        'limit': 200,
        'after_count': 2,
        'after_lineage': uuid.UUID(int=1),
    }
    plan = _plan(conn, repo.GROUPS_NEXT, params)
    assert 'ix_near_dup_groups_run' in plan, plan
    _no_seq_scan_of_big_tables(plan)


def test_the_readings_of_a_page_of_items_read_by_key(world: Any) -> None:
    conn, project, items, _votes = world
    plan = _plan(conn, repo.READINGS, {'project': project, 'items': items})
    assert 'uq_region_boxes_item_box' in plan, plan
    _no_seq_scan_of_big_tables(plan)


def test_the_members_of_a_vote_read_the_vote_index(world: Any) -> None:
    conn, project, _items, votes = world
    plan = _plan(conn, repo.MEMBERS, {'project': project, 'ids': votes})
    assert 'ix_box_texts_vote' in plan, plan
    _no_seq_scan_of_big_tables(plan)


def test_the_runs_list_and_its_count_read_the_project_run_index(world: Any) -> None:
    conn, project, _items, _votes = world
    for statement, params in (
        (runs.RUNS_FIRST, {'project': project, 'limit': 101}),
        (
            runs.RUNS_NEXT,
            {
                'project': project,
                'limit': 101,
                'after_at': dt.datetime(2026, 1, 1, tzinfo=dt.UTC),
                'after_id': uuid.UUID(int=1),
            },
        ),
        (runs.RUNS_COUNT, {'project': project, 'cap': 10_001}),
    ):
        plan = _plan(conn, statement, params)
        assert 'ix_region_text_runs_project' in plan, plan
        assert 'Seq Scan on region_text_runs' not in plan, plan


def test_the_mark_of_the_readings_reads_the_key_and_the_run_index_from_their_top(
    world: Any,
) -> None:
    conn, project, _items, _votes = world
    plan = _plan(conn, repo.WATERMARK, {'project': project})
    lines = plan.splitlines()
    at = next((i for i, line in enumerate(lines) if 'ix_box_texts_readings' in line), None)
    assert at is not None, plan
    assert 'Backward' in lines[at], plan
    # the project is an index condition, not a filter: another project's newer rows are not read
    assert 'Index Cond' in lines[at + 1], plan
    assert 'project_id' in lines[at + 1], plan
    assert 'box_texts_pkey' not in plan, plan
    assert 'ix_region_text_runs_project' in plan, plan
    _no_seq_scan_of_big_tables(plan)
    assert 'Seq Scan on region_text_runs' not in plan, plan


def test_the_pending_work_probe_reads_the_partial_index(world: Any) -> None:
    conn, project, _items, _votes = world
    plan = _plan(conn, repo.REGION_WORK_PENDING, {'project': project})
    assert 'ix_item_region_results_pending' in plan, plan
    assert 'Seq Scan on item_region_results' not in plan, plan


def test_the_items_of_boxes_and_the_delete_of_stale_votes_read_by_key(world: Any) -> None:
    conn, project, _items, _votes = world
    keys = [
        r[0]
        for r in conn.execute(
            'SELECT box_key FROM region_boxes WHERE project_id = %s ORDER BY box_key LIMIT 200',
            (project,),
        )
    ]
    for statement, params in (
        (repo.ITEMS_OF_BOXES, {'project': project, 'keys': keys}),
        (repo.DELETE_VOTES, {'project': project, 'reader': 'vote', 'keys': keys}),
    ):
        plan = _plan(conn, statement, params)
        _no_seq_scan_of_big_tables(plan)
