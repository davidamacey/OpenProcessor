"""Plans of lane L-B3's stack reads (pending the wave run: needs PostgreSQL 18 and a library of 100,000
photos whose current image run holds 10,000 pairs, beside two older runs of 50,000 groups each).

Every statement is captured from the code that runs it, then explained as the application role under
row-level security (``_app_plan``) with the planner at its defaults: the plan must name the index of the
statement (``a|b``: either), have no JIT section and hold no sequential scan of a large table (``photo_state``, ``photo_signals``, ``near_dup_members``, ``near_dup_groups``,
``photos``). Covered: the collapse clause on a timeline page and its count, the quality filter, the stacks
page and its count, the shown tops of a page, the ranking's work list, the facts of a stack's members, the
stack of one lineage id, the picks of a stack and the ``stack_size`` of a page of tiles.
"""

from __future__ import annotations

import datetime as dt
import json
import re
import uuid
from typing import Any

import _library_query_seed as seed
import psycopg
import pytest
from _app_plan import APP_ROLE, app_explain, as_app, binds_settings
from _plan_seed import analyse
from _research_seed import make_job, make_profile
from _site_plan import capturing, check_captured, undone_session
from _storage_seed import analyser
from fixtures.seed_cache import Seed, seed_handle
from sqlalchemy import event, text
from sqlalchemy.engine import Engine

from src.db import vector_ddl
from src.db.queries.item_filter.scope import Binder
from src.db.queries.library_filter import stacks
from src.db.queries.library_filter.objects import LibraryScope
from src.db.repos import (
    library_culling as culling,
    library_stacks,
    library_stacks as repo,
    near_dup,
    near_dup_holdout,
    near_dup_pending,
)
from src.db.session import async_session_factory, project_tx
from src.domain.library_filter import LibraryFilterSpec
from src.services.library import query
from src.services.library.tiles import keyed_tiles_for


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

LARGE = {
    'photos',
    'photo_state',
    'photo_signals',
    'photo_face_traits',
    'photo_focus_grids',
    'near_dup_members',
    'near_dup_groups',
    'claims',
}
CURRENT_GROUPS, OLDER_GROUPS = 10_000, 50_000
PHOTO_STATE_BY_KEYS = 'pk_photo_state|ix_photo_state_added'
"""A statement that names the asked keys and carries the view's ``s.project_id = :p`` conjunct: the
planner reads ``photo_state`` either by ``pk_photo_state (photo_key)`` or by ``ix_photo_state_added
(project_id, photo_key DESC)``, which holds both conditions as index conditions. Each is a probe of
the asked keys, not a walk of the project."""


def _groups(conn: Any, project: Any, run: Any, groups: int, *, ranked: bool) -> None:
    """``groups`` groups of two consecutive photos of the library in ``run``; ``ranked`` stores the
    second photo of each as its automatic top."""
    conn.execute(
        'WITH ks AS (SELECT photo_key, row_number() OVER (ORDER BY photo_key) AS r FROM photos '
        'WHERE project_id = %(project)s ORDER BY photo_key LIMIT %(n)s), '
        'g AS (INSERT INTO near_dup_groups (run_id, purpose, lineage_id, representative_id, '
        'member_count, min_edge_cosine, min_cosine_to_rep, auto_top_key) '
        "SELECT %(run)s, 'dedup', gen_random_uuid(), a.photo_key, 2, 0.99, 0.99, "
        'CASE WHEN %(ranked)s THEN a.photo_key + 1 END FROM ks a WHERE a.r %% 2 = 1 '
        'RETURNING id, representative_id) '
        'INSERT INTO near_dup_members (run_id, purpose, member_id, group_id, is_representative, '
        "cosine_to_rep) SELECT %(run)s, 'dedup', g.representative_id, g.id, true, 1.0 FROM g "
        "UNION ALL SELECT %(run)s, 'dedup', b.photo_key, g.id, false, 0.99 FROM g "
        'JOIN ks a ON a.photo_key = g.representative_id JOIN ks b ON b.r = a.r + 1',
        {'project': project, 'n': 2 * groups, 'run': run, 'ranked': ranked},
    )


def _run(conn: Any, project: Any, profile: tuple[Any, int], status: str) -> Any:
    row = conn.execute(
        'INSERT INTO near_dup_runs (project_id, level, mode, status, params, space, '
        'algorithm_version, profile_config_id, profile_revision, finished_at) VALUES (%s, '
        "'image', 'full', %s, '{}'::jsonb, 'frame', 'v1', %s, %s, now()) RETURNING id",
        (project, status, *profile),
    ).fetchone()
    assert row is not None
    return row[0]


def _seed(conn: psycopg.Connection) -> dict[str, str]:
    project = seed.seed_library_query(conn)
    seed.face_traits(conn, project)
    profile = make_profile(conn, project, 'near_dup_profile')
    runs = [
        _run(conn, project, profile, status) for status in ('superseded', 'superseded', 'current')
    ]
    sizes = (OLDER_GROUPS, OLDER_GROUPS, CURRENT_GROUPS)
    for run, groups in zip(runs, sizes, strict=True):
        _groups(conn, project, run, groups, ranked=run == runs[-1])
    conn.execute(
        'INSERT INTO near_dup_edges (project_id, level, space, a_id, b_id, kind, score) '
        "SELECT %s, 'image', 'frame', photo_key, photo_key + 1, 'embedding', 0.95 FROM photos "
        'WHERE project_id = %s ORDER BY photo_key LIMIT 50000',
        (project, project),
    )
    conn.execute(
        'INSERT INTO near_dup_pending (project_id, level, member_id, reason) '
        "SELECT %s, 'image', photo_key, 'added' FROM photos WHERE project_id = %s "
        'ORDER BY photo_key LIMIT 5000',
        (project, project),
    )
    lock_row = conn.execute('SELECT lock_key FROM projects WHERE id = %s', (project,)).fetchone()
    assert lock_row is not None
    lock_key = lock_row[0]
    for statement in vector_ddl.create_statements(
        lock_key, 'frame', 'plan_frames', 8, app_role=APP_ROLE
    ):
        conn.execute(statement)
    conn.execute(
        f'INSERT INTO {vector_ddl.qualified(lock_key, "frame", "plan_frames")} '  # nosec B608  validated name
        '(subject_key, project_id, input_rev, embedding) SELECT photo_key, project_id, 0, '
        "('[' || array_to_string(ARRAY(SELECT ((photo_key * k) %% 97) / 97.0 FROM generate_series(1, 8) k), "
        "',') || ']')::halfvec FROM photos WHERE project_id = %s AND photo_key %% 2 = 0",
        (project,),
    )
    conn.execute(f'ANALYZE {vector_ddl.qualified(lock_key, "frame", "plan_frames")}')  # nosec B608
    # the neighbour holds more rows of each table, so the project is a minority of every one
    other = conn.execute(
        'SELECT DISTINCT project_id FROM photos WHERE project_id <> %s LIMIT 1', (project,)
    ).fetchone()
    assert other is not None
    neighbour = other[0]
    conn.execute(
        'INSERT INTO near_dup_edges (project_id, level, space, a_id, b_id, kind, score) '
        "SELECT %s, 'image', 'frame', photo_key, photo_key + 1, 'embedding', 0.95 FROM photos "
        'WHERE project_id = %s ORDER BY photo_key LIMIT 150000',
        (neighbour, neighbour),
    )
    conn.execute(
        'INSERT INTO near_dup_pending (project_id, level, member_id, reason) '
        "SELECT %s, 'image', photo_key, 'added' FROM photos WHERE project_id = %s "
        'ORDER BY photo_key LIMIT 20000',
        (neighbour, neighbour),
    )
    conn.execute(
        'INSERT INTO near_dup_runs (project_id, level, mode, status, params, space, '
        'algorithm_version, profile_config_id, profile_revision, finished_at) SELECT %s, '
        "'image', 'full', 'superseded', '{}'::jsonb, 'frame', 'v1', %s, %s, now() "
        'FROM generate_series(1, 3000)',
        (neighbour, *profile),
    )
    conn.execute('ANALYZE near_dup_runs')
    conn.execute('ANALYZE near_dup_edges')
    conn.execute('ANALYZE near_dup_pending')
    det = analyser(conn, 'signals', 'signals', '1')
    with seed.seed.unchecked_loading(conn):
        conn.execute(
            'INSERT INTO photo_signals (photo_key, project_id, analyser_id, sharpness, exposure) '
            'SELECT photo_key, project_id, %s, (photo_key %% 1000) / 10.0, (photo_key %% 50) / 100.0 '
            'FROM photos WHERE project_id = %s',
            (det, project),
        )
        conn.execute(
            'INSERT INTO photo_focus_grids (photo_key, project_id, analyser_id, cols, rows, grid) '
            "SELECT photo_key, project_id, %s, 4, 4, decode(repeat('80', 16), 'hex') FROM photos "
            'WHERE project_id = %s',
            (analyser(conn, 'focus_grid', 'frame_engine_focus_grid', '1'), project),
        )
    analyse(
        conn,
        'near_dup_runs',
        'near_dup_groups',
        'near_dup_members',
        'photo_signals',
        'photo_focus_grids',
    )
    return {'project': str(project), 'run': str(runs[-1])}


PG_SEED = Seed(
    _seed,
    defer_foreign_keys=(
        'photos', 'items', 'item_state', 'photo_state', 'entities', 'entity_state',
        'membership_state', 'near_dup_runs', 'near_dup_groups', 'near_dup_members', 'photo_signals',
    ),
)  # fmt: skip


@pytest.fixture(scope='module')
def library(pg):
    handle = seed_handle(pg, PG_SEED)
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        yield conn, uuid.UUID(handle['project']), uuid.UUID(handle['run'])


def _nodes(plan: dict[str, Any]):
    yield plan
    for child in plan.get('Plans', []):
        yield from _nodes(child)


def _check(
    conn: Any, project: Any, name: str, index: str, statement: str, params: Any
) -> list[str]:
    plan = app_explain(
        conn, 'EXPLAIN (FORMAT JSON) ' + statement, params, project=project
    ).fetchone()[0]
    plan = plan if isinstance(plan, list) else json.loads(plan)
    nodes = list(_nodes(plan[0]['Plan']))
    used = {n.get('Index Name') for n in nodes}
    problems = []
    if not used & set(index.split('|')):
        problems.append(f'{name}: the plan does not use {index} (it used {sorted(map(str, used))})')
    problems += [
        f'{name}: sequential scan of {n["Relation Name"]}'
        for n in nodes
        if n['Node Type'] == 'Seq Scan' and n.get('Relation Name') in LARGE
    ]
    return problems


async def test_every_stack_read_names_its_index_and_scans_no_large_table(library) -> None:
    conn, project, run = library
    captured: list[tuple[str, str, Any]] = []
    label = {'name': '', 'only': ''}

    def capture(
        _conn: Any, _cursor: Any, statement: str, parameters: Any, _context: Any, _many: Any
    ) -> None:
        if (
            label['name']
            and label['only'] in statement
            and statement.lstrip().upper().startswith(('SELECT', 'WITH'))
            and not binds_settings(statement)
        ):
            captured.append((label['name'], statement, parameters))

    event.listen(Engine, 'before_cursor_execute', capture)
    expected: dict[str, str] = {}

    async def step(name: str, index: str, call: Any, *, only: str = '') -> Any:
        """Run ``call`` and check every SELECT it runs (those containing ``only``, when given) uses ``index``."""
        label['name'] = name
        label['only'] = only
        expected[name] = index
        try:
            return await call
        finally:
            label['name'] = ''

    try:
        async with async_session_factory()() as session, project_tx(session, project):
            scope = await query.library_scope(session, project, positions=False)
            assert scope.stack_run_id == run
            plain = query.build(scope, query.ListSpec(LibraryFilterSpec()))
            collapsed = query.ListSpec(LibraryFilterSpec(collapse_stacks=True))
            page = await step(
                'collapsed timeline page',
                'ix_photo_state_taken',
                query.page_keys(session, scope, collapsed, cursor=None, limit=200),
            )
            await step(
                'collapsed timeline page after a cursor',
                'ix_photo_state_taken',
                query.page_keys(session, scope, collapsed, cursor=page.next_cursor, limit=200),
            )
            await step(
                'collapsed count',
                'ix_photo_state_taken|ix_near_dup_groups_run|pk_near_dup_members',
                query.count(session, scope, collapsed),
            )
            await step(
                'low quality page',
                'ix_photo_signals_blur|pk_photo_signals',
                query.page_keys(
                    session,
                    scope,
                    query.ListSpec(LibraryFilterSpec(quality='low')),
                    cursor=None,
                    limit=200,
                ),
            )
            rows = await step(
                'stacks page',
                'ix_near_dup_groups_run',
                repo.stack_page(session, run, plain.where, plain.params, None, 51),
            )
            await step(
                'stacks page after a cursor',
                'ix_near_dup_groups_run',
                repo.stack_page(
                    session,
                    run,
                    plain.where,
                    plain.params,
                    (rows[-1].member_count, rows[-1].lineage_id),
                    51,
                ),
            )
            await step(
                'stacks count',
                'ix_near_dup_groups_run',
                repo.count_stacks(session, run, plain.where, plain.params, 1_001),
            )
            groups = [r.group_id for r in rows[:50]]
            tops = await step(
                'shown tops of a page',
                'pk_near_dup_groups|ix_near_dup_members_group',
                repo.shown_tops(session, groups, plain.where, plain.params),
            )
            await step(
                'stack of a lineage id',
                'ix_near_dup_groups_lineage',
                repo.group_of_lineage(session, run, rows[0].lineage_id),
            )
            await step(
                'members of a group',
                'ix_near_dup_members_group',
                repo.group_members(session, groups[0]),
            )
            members = await repo.group_members(session, groups[0])
            await step(
                'facts of the members',
                PHOTO_STATE_BY_KEYS,
                repo.member_facts(session, members, plain.where, plain.params),
            )
            await step(
                'facts of the members with the expression counts',
                'pk_photo_face_traits',
                repo.member_facts(session, members, plain.where, plain.params, traits=True),
            )
            await step(
                'groups needing a top',
                'ix_near_dup_groups_run',
                repo.groups_needing_a_top(session, run, None, 500),
            )
            await step(
                'picked photos of a stack',
                'pk_photo_state',
                repo.picked_photos(session, members, rows[0].lineage_id),
            )
            await step(
                'groups holding photos',
                'pk_near_dup_members',
                repo.groups_holding(session, run, members),
            )
            await step(
                'stack_size of a page of tiles',
                'pk_photo_state',
                keyed_tiles_for(session, scope, [t.photo_key for t in tops.values()]),
                # the call also reads the project's privacy settings (their own statement and plan test)
                only='FROM photo_state s',
            )
            await step(
                'revision of a stack',
                'pk_photo_state',
                repo.members_revision(session, members),
            )
            blurry = await step(
                'culling: blurry photos',
                'ix_photo_signals_blur',
                culling.blurry_page(session, project, 30.0, None, plain.where, plain.params, 51),
            )
            await step(
                'culling: blurry photos after a cursor',
                'ix_photo_signals_blur',
                culling.blurry_page(
                    session,
                    project,
                    30.0,
                    (blurry[-1].sharpness, blurry[-1].photo_key),
                    plain.where,
                    plain.params,
                    51,
                ),
            )
            await step(
                'culling: unmarked photos among asked',
                PHOTO_STATE_BY_KEYS,
                culling.free_in_view(session, members, plain.where, plain.params),
            )
            await step(
                'culling: signals of photos',
                'pk_photo_signals',
                culling.signals_of(session, members),
            )
            await step(
                'culling: focus grids of photos',
                'pk_photo_focus_grids',
                culling.focus_grids_of(session, members),
            )
            await step(
                'culling: groups of photos',
                'pk_near_dup_members',
                culling.groups_of_members(session, run, members),
            )
            await step(
                'culling: members of a page of groups',
                'ix_near_dup_members_group',
                culling.members_of_groups(session, groups, plain.where, plain.params),
            )
    finally:
        event.remove(Engine, 'before_cursor_execute', capture)

    problems = [
        f'{name}: no statement was captured'
        for name in expected
        if name not in {c[0] for c in captured}
    ]
    for name, statement, parameters in captured:
        if name in expected:
            problems += _check(conn, project, name, expected[name], statement, parameters)
    assert not problems, '\n'.join(problems)


def _psycopg(sql: str) -> str:
    return re.sub(r'(?<!:):(\w+)', r'%(\1)s', sql)


async def test_a_collapsed_list_shows_each_stack_by_its_top_under_row_level_security(
    library,
) -> None:
    """The collapse clause's answer as the application reads it, on five stacks of two (``a`` the
    representative, ``b`` the stored automatic top) and one photo in no stack: the automatic top; the
    representative while unranked; a person's pick; a stack whose top is trashed falls apart into the
    members that are shown; and so does one whose pick is hidden. All changes are rolled back."""
    conn, project, run = library
    shown = 'trashed_at IS NULL AND NOT hidden AND NOT archived'
    groups = conn.execute(
        'SELECT g.id, g.lineage_id, g.representative_id, m.member_id FROM near_dup_groups g '
        'JOIN near_dup_members m ON m.group_id = g.id AND NOT m.is_representative '
        'WHERE g.run_id = %s AND g.auto_top_key = m.member_id AND NOT EXISTS (SELECT 1 '
        f'FROM photo_state x WHERE x.photo_key IN (g.representative_id, m.member_id) AND NOT ({shown})) '
        'ORDER BY g.id LIMIT 5',
        (run,),
    ).fetchall()
    (_, _, a1, b1), (g2, _, a2, _), (_, l3, a3, b3), (_, _, a4, b4), (_, l5, a5, b5) = groups
    (loose,) = conn.execute(
        f'SELECT p.photo_key FROM photo_state p WHERE p.project_id = %s AND {shown} '
        'AND NOT EXISTS (SELECT 1 FROM near_dup_members m WHERE m.run_id = %s '
        'AND m.member_id = p.photo_key) LIMIT 1',
        (project, run),
    ).fetchone()
    b = Binder()
    clause = stacks.condition(
        'collapse_stacks', 'is', True, LibraryScope(project_id=project, stack_run_id=run), b
    )
    keys = [a1, b1, a2, a3, b3, a4, b4, a5, b5, loose]
    with conn.transaction(force_rollback=True):
        conn.execute('UPDATE near_dup_groups SET auto_top_key = NULL WHERE id = %s', (g2,))
        conn.execute('UPDATE photo_state SET stack_pick_group = %s WHERE photo_key = %s', (l3, a3))
        conn.execute('UPDATE photo_state SET trashed_at = now() WHERE photo_key = %s', (b4,))
        conn.execute(
            'UPDATE photo_state SET stack_pick_group = %s, hidden = true WHERE photo_key = %s',
            (l5, a5),
        )
        with as_app(conn, project) as app:
            listed = {
                r[0]
                for r in app.execute(
                    _psycopg(
                        'SELECT s.photo_key FROM photo_state s WHERE s.project_id = :p '
                        'AND s.trashed_at IS NULL AND NOT s.hidden AND NOT s.archived '
                        f'AND s.photo_key = ANY(:keys) AND {clause}'
                    ),
                    {**b.params, 'p': project, 'keys': keys},
                )
            }
    assert listed == {b1, a2, a3, a4, b5, loose}


async def test_a_stack_read_never_returns_another_projects_groups(library) -> None:
    _conn, project, run = library
    async with async_session_factory()() as session, project_tx(session, project):
        found = await session.execute(
            text('SELECT count(*) FROM near_dup_groups WHERE project_id <> :project'),
            {'project': project},
        )
        assert found.scalar_one() == 0, 'row-level security hides the neighbor'
        assert await repo.group_of_lineage(session, run, run) is None


async def test_the_stack_writers_reach_their_groups_by_primary_key(library) -> None:
    """``set_auto_tops``, ``groups_snapshot`` and ``delete_groups`` of a page of groups, in a rolled-back
    transaction: each reads the groups of the current run by ``pk_near_dup_groups`` (the members by
    ``ix_near_dup_members_group``) and scans none of the large tables."""
    conn, project, run = library
    groups = [
        r[0]
        for r in conn.execute(
            'SELECT id, member_count FROM near_dup_groups WHERE run_id = %s ORDER BY id LIMIT 20',
            (run,),
        )
    ]
    with capturing() as recorder:
        async with undone_session(project) as session:
            recorder.step(
                'set automatic tops', ('pk_near_dup_groups', 'uq_near_dup_groups_id_project_id')
            )
            await library_stacks.set_auto_tops(session, dict.fromkeys(groups, 1))
            recorder.step('snapshot of groups', ['pk_near_dup_groups', 'ix_near_dup_members_group'])
            await library_stacks.groups_snapshot(session, groups)
            recorder.step('delete groups', 'pk_near_dup_groups')
            await library_stacks.delete_groups(session, groups)
    check_captured(conn, recorder, project=project, large=LARGE)


async def test_the_near_duplicate_repository_reads_and_writes_by_its_indexes(library) -> None:
    """The run, group, member, edge and pending functions of ``near_dup``, ``near_dup_pending`` and
    ``near_dup_holdout`` run in a rolled-back transaction beside the stack seed (three runs, 70,000
    groups, 50,000 edges and 5,000 pending members); each statement is explained as the application
    role."""
    conn, project, run = library
    members = [
        r[0]
        for r in conn.execute(
            'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT 40',
            (project,),
        )
    ]
    spare = [
        r[0]
        for r in conn.execute(
            'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key '
            'OFFSET 60000 LIMIT 2',
            (project,),
        )
    ]
    lineages = [
        r[0]
        for r in conn.execute(
            'SELECT lineage_id FROM near_dup_groups WHERE run_id = %s ORDER BY id LIMIT 20', (run,)
        )
    ]
    lock_key = conn.execute('SELECT lock_key FROM projects WHERE id = %s', (project,)).fetchone()[0]
    table = vector_ddl.qualified(lock_key, 'frame', 'plan_frames')
    job = make_job(conn, project)
    with capturing() as recorder:
        recorder.statement(
            'photos without a vector, as the statement',
            ('photos_pkey', 'ix_photos_project_photo'),
            f'SELECT count(*) FROM ({near_dup.without_vector_sql("image", table)}) c',
            {'project': project, 'cap': 500},
        )
        async with undone_session(project) as session:
            recorder.step('image keys of members', ('pk_photos', 'ix_photos_project_photo'))
            await near_dup.member_photo_keys(session, project, 'image', members)
            recorder.step('item keys of members', ('pk_items', 'items_pkey'))
            await near_dup.member_photo_keys(session, project, 'item', members)
            recorder.step('members of lineages', 'ix_near_dup_groups_lineage')
            await near_dup.lineage_members(session, run, lineages, 'dedup')
            recorder.step('uuids for groups', None)
            await near_dup.new_ids(session, 3)
            recorder.step('replace edges', ('uq_near_dup_edges_pair', 'ix_near_dup_edges_b'))
            await near_dup.replace_edges(
                session, project, 'image', 'frame', members[:5], [(members[0], members[1], 0.9)]
            )
            recorder.step('clear edges', ('uq_near_dup_edges_pair', 'ix_near_dup_edges_b'))
            await near_dup.clear_edges(session, project, 'image', 'frame')
            recorder.step('load edges', ('uq_near_dup_edges_pair', 'ix_near_dup_edges_b'))
            await near_dup.load_edges(session, project, 'image', 'frame', min_score=0.9)
            recorder.step('load edges touching', ('uq_near_dup_edges_pair', 'ix_near_dup_edges_b'))
            await near_dup.load_edges(
                session, project, 'image', 'frame', min_score=0.9, touching=members
            )
            recorder.step('current run', 'uq_near_dup_runs_current')
            current = await near_dup.current_run(session, project, 'image')
            recorder.step('list runs', 'ix_near_dup_runs_recent')
            await near_dup.list_runs(session, project, 'image', 10)
            recorder.step('discard the building run', 'uq_near_dup_runs_building')
            await near_dup.discard_building(session, project, 'image')
            recorder.step('load groups', 'ix_near_dup_groups_run')
            await near_dup.load_groups(session, run, 'dedup')
            recorder.step('write groups', None)
            await near_dup.write_groups(
                session,
                run,
                'dedup',
                [
                    near_dup.GroupToWrite(
                        uuid.uuid4(), spare[0], spare, {spare[0]: 1.0, spare[1]: 0.99}, 0.99, 0.99
                    )
                ],
            )
            recorder.step('finish a run', ('pk_near_dup_runs', 'uq_near_dup_runs_id_project_id'))
            await near_dup.finish_run(session, run, {'members_scored': 5}, status='current')
            recorder.step('flip the current run', 'uq_near_dup_runs_current')
            assert current is not None
            await near_dup.flip_current(session, current, {'members_scored': 5})
            recorder.step('photos without a vector', ('photos_pkey', 'ix_photos_project_photo'))
            await near_dup.count_without_vector(session, project, 'image', table, cap=500)
            recorder.step('pending count', 'ix_near_dup_pending_age')
            await near_dup.pending_count(session, project, 'image')
            recorder.step('enqueue pending', 'uq_near_dup_pending_member')
            await near_dup_pending.enqueue_pending(session, project, 'image', members, 'added')
            recorder.step('claim pending', 'ix_near_dup_pending_age')
            await near_dup_pending.claim_pending(session, project, 'image', job, 20)
            recorder.step('drain claimed', None)
            await near_dup_pending.drain_claimed(session, job, members)
            recorder.step('expire claimed', None)
            await near_dup_pending.expire_claimed(session, job, members, dt.timedelta(hours=1))
            recorder.step('queue on the project', 'pk_projects')
            await near_dup_holdout.queue_on_project(session, project)
            recorder.step('hold a freeze', None)
            await near_dup_holdout.hold_freeze(session, uuid.uuid4())
            recorder.step('stamp a freeze', None)
            await near_dup_holdout.stamp_freeze(
                session, uuid.uuid4(), image_run_id=run, item_run_id=None, moved=1
            )
    large = LARGE | {
        'near_dup_runs',
        'near_dup_edges',
        'near_dup_pending',
        vector_ddl.table_name(lock_key, 'frame', 'plan_frames'),
    }
    check_captured(conn, recorder, project=project, large=large)
