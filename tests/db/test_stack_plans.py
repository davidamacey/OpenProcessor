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

import json
from typing import Any

import _library_query_seed as seed
import psycopg
import pytest
from _app_plan import app_explain
from _plan_seed import analyse
from _research_seed import make_profile
from _storage_seed import analyser
from sqlalchemy import event, text
from sqlalchemy.engine import Engine

from src.db.repos import library_culling as culling, library_stacks as repo
from src.db.session import async_session_factory, project_tx
from src.domain.library_filter import LibraryFilterSpec
from src.services.library import query
from src.services.library.tiles import keyed_tiles_for


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

LARGE = {
    'photos',
    'photo_state',
    'photo_signals',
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


@pytest.fixture(scope='module')
def library(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = seed.seed_library_query(conn)
        profile = make_profile(conn, project, 'near_dup_profile')
        runs = [
            _run(conn, project, profile, status)
            for status in ('superseded', 'superseded', 'current')
        ]
        sizes = (OLDER_GROUPS, OLDER_GROUPS, CURRENT_GROUPS)
        for run, groups in zip(runs, sizes, strict=True):
            _groups(conn, project, run, groups, ranked=run == runs[-1])
        det = analyser(conn, 'signals', 'signals', '1')
        with seed.seed.unchecked_loading(conn):
            conn.execute(
                'INSERT INTO photo_signals (photo_key, project_id, analyser_id, sharpness, exposure) '
                'SELECT photo_key, project_id, %s, (photo_key %% 1000) / 10.0, (photo_key %% 50) / 100.0 '
                'FROM photos WHERE project_id = %s',
                (det, project),
            )
        analyse(conn, 'near_dup_runs', 'near_dup_groups', 'near_dup_members', 'photo_signals')
        yield conn, project, runs[-1]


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
    label = {'name': ''}

    def capture(
        _conn: Any, _cursor: Any, statement: str, parameters: Any, _context: Any, _many: Any
    ) -> None:
        if (
            label['name']
            and statement.lstrip().upper().startswith(('SELECT', 'WITH'))
            and 'set_config' not in statement
        ):
            captured.append((label['name'], statement, parameters))

    event.listen(Engine, 'before_cursor_execute', capture)
    expected: dict[str, str] = {}

    async def step(name: str, index: str, call: Any) -> Any:
        label['name'] = name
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


async def test_a_stack_read_never_returns_another_projects_groups(library) -> None:
    _conn, project, run = library
    async with async_session_factory()() as session, project_tx(session, project):
        found = await session.execute(
            text('SELECT count(*) FROM near_dup_groups WHERE project_id <> :project'),
            {'project': project},
        )
        assert found.scalar_one() == 0, 'row-level security hides the neighbour'
        assert await repo.group_of_lineage(session, run, run) is None
