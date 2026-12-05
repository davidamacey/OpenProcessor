"""Plans of lane L-A5's album reads (pending the wave run: needs PostgreSQL 18 and a library of 100,000
photos, one album of 40,000 of them).

Every statement is captured from the code that runs it (``query.page_keys`` and ``query.count``, the album
repository), then explained as the owner role with the planner at its defaults: the plan must name the
index of the statement (``a|b``: either) and hold no sequential scan of a large table. An album page in the
person's order must walk ``ix_membership_state_position`` with no sort node: the album is large, so a
bounded in-memory sort is not an option. A page after a cursor deep in the album must hold the cursor as an
index condition (the range starts at the cursor), not as a filter over the album read from its first
member: that needs every operator of the keyset to be leakproof under row-level security
(``tests/db/test_leakproof_operators.py``). The album list walks ``ix_entity_state_list``.
"""

from __future__ import annotations

import json
import re
from typing import Any

import _library_query_seed as seed
import psycopg
import pytest
from _app_plan import app_explain, binds_settings
from sqlalchemy import event
from sqlalchemy.engine import Engine

from src.db.repos import library_albums as repo
from src.db.session import async_session_factory, project_tx
from src.domain.library_filter import LibraryFilterSpec
from src.domain.title_words import title_prefix_query
from src.services.curation.list_cursor import cursor_for_row
from src.services.library import query


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

LARGE = {'photos', 'photo_state', 'membership_state', 'entity_state'}
ALBUM_MEMBERS = 40_000
DEEP = 36_000
"""How many members precede the cursor of the deep page (nine tenths of the album)."""


@pytest.fixture(scope='module')
def library(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = seed.seed_library_query(conn)
        found = conn.execute(
            'SELECT s.entity_key, e.entity_id FROM entity_state s JOIN entities e USING (entity_key) '
            "WHERE s.project_id = %s AND s.kind = 'album' ORDER BY s.entity_key LIMIT 1",
            (project,),
        ).fetchone()
        assert found is not None
        album, album_id = found
        conn.execute('DELETE FROM membership_state WHERE entity_key = %s', (album,))
        conn.execute(
            'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, source, '
            "position) SELECT %s, project_id, 'photo', photo_key, 'human', "
            'random() * 1000000 FROM photo_state WHERE project_id = %s '
            'ORDER BY photo_key LIMIT %s',
            (album, project, ALBUM_MEMBERS),
        )
        conn.execute(
            'UPDATE entity_state SET member_count = %s WHERE entity_key = %s',
            (ALBUM_MEMBERS, album),
        )
        conn.execute('ANALYZE membership_state')
        conn.execute('ANALYZE entity_state')
        yield conn, project, album, str(album_id)


def _nodes(plan: dict[str, Any]):
    yield plan
    for child in plan.get('Plans', []):
        yield from _nodes(child)


def _range_problems(name: str, nodes: list[dict[str, Any]], index: str, column: str) -> list[str]:
    """The scans of ``index`` whose cursor comparison on ``column`` is not an index condition: a
    comparison in the filter reads the album from its first member and drops the rows before the cursor
    (the ``IS NOT NULL`` of the statement is no range)."""
    problems = []
    for n in nodes:
        if n.get('Index Name') != index:
            continue
        cond = re.sub(rf'\(?"?{column}"? IS NOT NULL\)?', '', n.get('Index Cond', ''))
        if column not in cond or column in n.get('Filter', ''):
            problems.append(
                f'{name}: the comparison on {column} is not an index condition of {index} '
                f'(cond {n.get("Index Cond")!r}, filter {n.get("Filter")!r})'
            )
    return problems


def _check(
    conn: Any,
    project: Any,
    name: str,
    index: str,
    statement: str,
    params: Any,
    *,
    sorts: bool,
    ranged: str | None,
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
    if not sorts:
        problems += [f'{name}: the plan sorts' for n in nodes if n['Node Type'] == 'Sort']
    if ranged is not None:
        problems += _range_problems(name, nodes, index, ranged)
    return problems


async def test_every_album_read_names_its_index_and_scans_no_large_table(library) -> None:
    conn, project, album, album_id = library
    captured: list[tuple[str, str, Any]] = []
    label = {'name': ''}

    def capture(
        _conn: Any, _cursor: Any, statement: str, parameters: Any, _context: Any, _many: Any
    ) -> None:
        if statement.lstrip().upper().startswith('SELECT') and not binds_settings(statement):
            captured.append((label['name'], statement, parameters))

    event.listen(Engine, 'before_cursor_execute', capture)
    expected: dict[str, tuple[str, bool, str | None]] = {}

    # ``sorts=True``: the album list re-sorts the 51 rows its limited inner query read from the index; a date
    # order over an album's photos is a top-N over the album's own members (the planner reads them by the
    # primary key of ``membership_state``), so its cost follows the album's size, never the library's.
    # ``ranged``: a column the plan must hold in the index condition of the named index.
    async def step(
        name: str, index: str, call: Any, *, sorts: bool = False, ranged: str | None = None
    ) -> Any:
        label['name'] = name
        expected[name] = (index, sorts, ranged)
        return await call

    try:
        async with async_session_factory()() as session, project_tx(session, project):
            scope = await query.library_scope(session, project)
            by_hand = query.ListSpec(LibraryFilterSpec(), 'album_position', order_key=album)
            first = await step(
                'album page in the person order',
                'ix_membership_state_position',
                query.page_keys(session, scope, by_hand, cursor=None, limit=200),
            )
            await step(
                'album page after a cursor',
                'ix_membership_state_position',
                query.page_keys(session, scope, by_hand, cursor=first.next_cursor, limit=200),
            )
            deep = conn.execute(
                'SELECT position, subject_key FROM membership_state WHERE entity_key = %s '
                "AND subject_kind = 'photo' ORDER BY position, subject_key OFFSET %s LIMIT 1",
                (album, DEEP),
            ).fetchone()
            assert deep is not None
            deep_cursor = cursor_for_row(
                query.build(scope, by_hand).sort, {'k0': deep[0], 'k1': deep[1]}
            )
            await step(
                'album page after a cursor deep in the album',
                'ix_membership_state_position',
                query.page_keys(session, scope, by_hand, cursor=deep_cursor, limit=200),
                ranged='position',
            )
            members = LibraryFilterSpec(album=album_id)
            await step(
                'album oldest first',
                'ix_photo_state_taken|pk_membership_state',
                query.page_keys(
                    session, scope, query.ListSpec(members, 'taken_asc'), cursor=None, limit=200
                ),
                sorts=True,
            )
            await step(
                'album newest first',
                'ix_photo_state_taken|pk_membership_state',
                query.page_keys(session, scope, query.ListSpec(members), cursor=None, limit=200),
                sorts=True,
            )
            await step(
                'album count',
                'ix_photo_state_taken|pk_membership_state',
                query.count(session, scope, query.ListSpec(members)),
            )
            await step(
                'album list',
                'ix_entity_state_list',
                repo.album_page(session, project, None, 51),
                sorts=True,
            )
            await step(
                'album list after a cursor',
                'ix_entity_state_list',
                repo.album_page(session, project, (500, 0), 51),
                sorts=True,
            )
            # the titled list: the keys come from the word index through ``op_collections_matching`` (a
            # definer function, whose own plan is that of ``test_entity_words_plans``), joined by key
            await step(
                'album list by title',
                'pk_entity_state|ix_entity_state_list',
                repo.album_page(session, project, None, 51, title_q=title_prefix_query('n1')),
                sorts=True,
            )
            await step(
                'album total by title',
                'pk_entity_state|ix_entity_state_list',
                repo.album_total(session, project, [], {}, [], title_prefix_query('n1')),
            )
            await step(
                'album rows with their cover',
                'ix_membership_state_position',
                repo.album_rows(session, [album]),
            )
            await step(
                'members among photos',
                'pk_membership_state',
                repo.member_positions(session, album, list(range(1, 201))),
            )
            await step(
                'members for a delete',
                'pk_membership_state',
                repo.member_keys_after(session, album, 0, 1000),
            )
            await step(
                'first position',
                'ix_membership_state_position',
                repo.end_position(session, album, 'first', [1, 2, 3]),
            )
            await step(
                'last position',
                'ix_membership_state_position',
                repo.end_position(session, album, 'last', [1, 2, 3]),
            )
            await step(
                'position after',
                'ix_membership_state_position',
                repo.position_after(session, album, 500000.0, 7, [1, 2, 3]),
            )
            await step(
                'the album in order for a renumbering',
                'ix_membership_state_position',
                repo.members_in_order(session, album),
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
            index, sorts, ranged = expected[name]
            problems += _check(
                conn, project, name, index, statement, parameters, sorts=sorts, ranged=ranged
            )
    assert problems == []
