"""Plans of lane L-C7a's meaning reads, statements R1 to R8 (pending the wave run: needs PostgreSQL 18 and
a library of 100,000 photos with 40 meanings, ten of them of kind ``utility``).

Every statement is captured from the code that runs it, then explained as the owner role with the planner
at its defaults: the plan must name the index of the statement (``a|b``: either) and hold no sequential
scan of a large table (``photo_state``, ``membership_state``, ``entity_edges``, ``photos``, the ledger).
Row-level security is checked on the same reads: another project's rows never come back.
"""

from __future__ import annotations

import json
import uuid
from typing import Any

import _library_query_seed as seed
import psycopg
import pytest
from _app_plan import app_explain, binds_settings
from _plan_seed import analyse
from _storage_seed import analyser
from sqlalchemy import event, text
from sqlalchemy.engine import Engine

from src.db.queries.library_filter.meanings import KEEP_OUT_SQL, utility_clause
from src.db.repos import meaning_reads as reads
from src.db.session import async_session_factory, project_tx
from src.domain.library_filter import LibraryFilterSpec
from src.services.library import query


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

LARGE = {
    'photos',
    'photo_state',
    'membership_state',
    'entity_edges',
    'entity_state',
    'analysis_ledger',
}
MEANINGS = 40
UTILITY = 10
HEAVY = 5_000
"""Members of each meaning: one meaning in the library holds a twentieth of its photos."""
PERSONS = 100_000
"""Other entities of the library: a meaning list is a small part of ``entity_state``."""
EVENTS = 300
"""Entities standing in for events: each one matches every meaning."""


@pytest.fixture(scope='module')
def library(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = seed.seed_library_query(conn)
        det = analyser(conn, 'meanings', 'meaning_set', '1')
        with seed.seed.unchecked_loading(conn):
            conn.execute(
                'INSERT INTO entities (project_id, kind, analyser_id) '
                "SELECT %s, 'meaning', %s FROM generate_series(1, %s)",
                (project, det, MEANINGS),
            )
            conn.execute(
                'INSERT INTO entity_state (entity_key, project_id, kind, name, name_key, state, '
                'member_count, revision, updated_at) SELECT entity_key, project_id, kind, '
                "'m' || entity_key, 'm' || entity_key, 'active', %s, 1, now() FROM entities "
                "WHERE project_id = %s AND kind = 'meaning'",
                (HEAVY, project),
            )
            conn.execute(
                'INSERT INTO meaning_details (entity_key, project_id, meaning_kind, mode, active, '
                'document_revision) SELECT entity_key, project_id, CASE WHEN row_number() OVER '
                "(ORDER BY entity_key) <= %s THEN 'utility' ELSE 'theme' END, 'photo', true, 1 "
                "FROM entities WHERE project_id = %s AND kind = 'meaning'",
                (UTILITY, project),
            )
            conn.execute(
                'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, '
                "source, weight) SELECT m.entity_key, p.project_id, 'photo', p.photo_key, 'machine', "
                '((p.photo_key * 7919) %% 1000) / 1000.0 '
                'FROM (SELECT entity_key, row_number() OVER (ORDER BY entity_key) AS i FROM entities '
                "WHERE project_id = %s AND kind = 'meaning') m "
                'JOIN photos p ON p.project_id = %s AND (p.photo_key + m.i) %% 20 = 0',
                (project, project),
            )
            conn.execute(
                'INSERT INTO meaning_keep_out (photo_key, entity_key, project_id, score) '
                'SELECT p.photo_key, m.entity_key, p.project_id, 0.15 '
                'FROM (SELECT d.entity_key, row_number() OVER (ORDER BY d.entity_key) AS i '
                "FROM meaning_details d WHERE d.project_id = %s AND d.meaning_kind = 'utility') m "
                'JOIN photos p ON p.project_id = %s AND (p.photo_key + m.i) %% 40 = 1',
                (project, project),
            )
            conn.execute(
                'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
                "SELECT photo_key, project_id, 'meanings', %s, 'done' FROM photos WHERE project_id = %s",
                (det, project),
            )
            conn.execute(
                "INSERT INTO entities (project_id, kind) SELECT %s, 'person' FROM generate_series(1, %s)",
                (project, PERSONS),
            )
            conn.execute(
                'INSERT INTO entity_state (entity_key, project_id, kind, name, name_key, state, '
                'member_count, revision, updated_at) SELECT entity_key, project_id, kind, '
                "'p' || entity_key, 'p' || entity_key, 'active', (entity_key %% 1000)::int, 1, now() "
                "FROM entities WHERE project_id = %s AND kind = 'person'",
                (project,),
            )
            conn.execute(
                'INSERT INTO event_meanings (entity_key, meaning_entity_key, project_id, score, share, '
                'analyser_id) SELECT e.entity_key, m.entity_key, %s, 0.3, NULL, %s '
                "FROM (SELECT entity_key FROM entities WHERE project_id = %s AND kind <> 'meaning' "
                'ORDER BY entity_key LIMIT %s) e '
                "CROSS JOIN (SELECT entity_key FROM entities WHERE project_id = %s AND kind = 'meaning') m",
                (project, det, project, EVENTS, project),
            )
        analyse(
            conn,
            'entity_state',
            'meaning_details',
            'membership_state',
            'analysis_ledger',
            'event_meanings',
            'meaning_keep_out',
        )
        yield conn, project


def _nodes(plan: dict[str, Any]):
    yield plan
    for child in plan.get('Plans', []):
        yield from _nodes(child)


def _check(conn: Any, name: str, index: str, statement: str, params: Any) -> list[str]:
    plan = app_explain(conn, 'EXPLAIN (FORMAT JSON) ' + statement, params).fetchone()[0]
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


async def test_every_meaning_read_names_its_index_and_scans_no_large_table(library) -> None:
    conn, project = library
    captured: list[tuple[str, str, Any]] = []
    label = {'name': ''}

    def capture(
        _conn: Any, _cursor: Any, statement: str, parameters: Any, _context: Any, _many: Any
    ) -> None:
        if (
            label['name']
            and statement.lstrip().upper().startswith(('SELECT', 'WITH'))
            and not binds_settings(statement)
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
            label['name'] = (
                ''  # the set-up reads between two steps are not the statements under test
            )

    try:
        async with async_session_factory()() as session, project_tx(session, project):
            window = list(range(1_000, 1_200))
            first = await step(
                'utility photos among asked',
                'ix_membership_state_subject',
                reads.utility_photo_keys(session, project, window),
            )
            assert isinstance(first, set)
            page = await step(
                'utility page',
                'pk_membership_state',
                reads.utility_photo_page(session, project, None, 200),
            )
            await step(
                'utility page after a cursor',
                'pk_membership_state',
                reads.utility_photo_page(session, project, page.next_cursor, 200),
            )
            scope = await query.library_scope(session, project, positions=False)
            built = query.build(scope, query.ListSpec(LibraryFilterSpec()))
            kinds = ['theme', 'setting']
            some = await session.execute(
                text(
                    "SELECT entity_key FROM entity_state WHERE project_id = :p AND kind = 'meaning' "
                    'ORDER BY entity_key LIMIT 10'
                ),
                {'p': project},
            )
            meanings = [int(r.entity_key) for r in some]
            found = await session.execute(
                text(
                    "SELECT entity_key FROM entity_state WHERE project_id = :p AND kind <> 'meaning' "
                    'ORDER BY entity_key LIMIT 30'
                ),
                {'p': project},
            )
            events = [int(r.entity_key) for r in found]
            head = await step(
                'R1 page',
                'ix_entity_state_list',
                reads.list_meanings_page(session, project, kinds, None, 51),
            )
            await step(
                'R1 page after a cursor',
                'ix_entity_state_list',
                reads.list_meanings_page(session, project, kinds, (HEAVY, head[-1].entity_key), 51),
            )
            # R2 and the R3 count read one meaning's members to the cap and probe photo_state by its
            # primary key. Any index led by the meaning's key serves that read: the partial weight
            # index (entity_key, weight, subject_key; photo rows only) is as good as the primary key
            # (PostgreSQL 18, "Indexes on multiple columns": the leading equality bounds the scan).
            await step(
                'R2 counts under a rule',
                'pk_membership_state|ix_membership_state_weight',
                reads.counts_under_rules(session, project, meanings, built.where, built.params),
            )
            spec = query.ListSpec(LibraryFilterSpec(), meaning_key=meanings[-1])
            first = await step(
                'R3 photos of a meaning',
                'pk_membership_state|ix_photo_state_taken',
                query.page_keys(session, scope, spec, cursor=None, limit=200),
            )
            await step(
                'R3 photos after a cursor',
                'pk_membership_state|ix_photo_state_taken',
                query.page_keys(session, scope, spec, cursor=first.next_cursor, limit=200),
            )
            # The count is the capped count over the photos the list keeps, the exclusion view clauses
            # included: a semi join that reads the meaning's members (LIMIT cap + 1) and probes
            # photo_state by its primary key. The partial position index (entity_key, position,
            # subject_key; photo rows only, revision 0019d) is led by the same equality as the primary
            # key and the weight index, so it bounds the read to this one meaning's members just as
            # they do; with the view clauses the planner costs the three alike and may pick any.
            await step(
                'R3 count',
                'pk_membership_state|ix_membership_state_weight|ix_membership_state_position|'
                'ix_photo_state_taken',
                query.count(session, scope, spec),
            )
            await step(
                'R4 meanings of photos',
                'ix_membership_state_subject',
                reads.meanings_of_photos(
                    session, project, window, [*kinds, 'event_kind', 'utility']
                ),
            )
            await step(
                'R6 meanings of events',
                'pk_event_meanings',
                reads.meanings_of_events(session, events),
            )
            await step(
                'R7 best photos of a meaning',
                'ix_membership_state_weight',
                reads.top_photos_of_meaning(
                    session, project, meanings[-1], 200, where=built.where, params=built.params
                ),
            )
            await step(
                'best visible photo of each meaning',
                'ix_membership_state_weight',
                reads.cover_photos(session, project, meanings, built.where, built.params),
            )
            # the one caller (the removal of a match) asks about one photo: the primary key probe
            await step(
                'members among photos',
                'pk_membership_state',
                reads.members_among(session, meanings[0], window[:1]),
            )
            await step(
                'a meaning by its id',
                'uq_entities_entity_id',
                reads.meaning_row(session, project, str(uuid.uuid4())),
            )
            await step(
                'a meaning key by its id',
                'uq_entities_entity_id',
                reads.meaning_key(session, project, str(uuid.uuid4())),
            )
            await step(
                'a meaning by its name',
                'ix_entity_state_list',
                reads.meaning_key_named(session, project, 'm1'),
            )
            # R5: a created output reads a bounded set of photos (a period), never the library
            await step(
                'utility clause',
                'ix_membership_state_subject',
                session.execute(
                    text(
                        'SELECT s.photo_key FROM photo_state s WHERE s.project_id = :project '
                        'AND s.photo_key BETWEEN :lo AND :hi AND '
                        + ' AND '.join(utility_clause(True))
                    ),
                    {'project': project, 'lo': 1_000, 'hi': 1_500},
                ),
            )
            await step(
                'keep-out clause',
                # the probe of the keep-out band leads with the photo
                'pk_meaning_keep_out',
                session.execute(
                    text(
                        'SELECT s.photo_key FROM photo_state s WHERE s.project_id = :project '
                        'AND s.photo_key BETWEEN :lo AND :hi AND ' + KEEP_OUT_SQL
                    ),
                    {'project': project, 'lo': 1_000, 'hi': 1_500},
                ),
            )
            await step(
                'metadata clause',
                # the verdict is a column of the photo_state row the range already reads
                'pk_photo_state',
                session.execute(
                    text(
                        'SELECT s.photo_key FROM photo_state s WHERE s.project_id = :project '
                        'AND s.photo_key BETWEEN :lo AND :hi AND '
                        + ' AND '.join(utility_clause(False))
                    ),
                    {'project': project, 'lo': 1_000, 'hi': 1_500},
                ),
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
            problems += _check(conn, name, expected[name], statement, parameters)
    assert not problems, '\n'.join(problems)


async def test_a_meaning_read_never_returns_another_projects_rows(library) -> None:
    _conn, project = library
    other = uuid.uuid4()
    async with async_session_factory()() as session, project_tx(session, project):
        every = await reads.utility_photo_page(session, project, None, 100_000)
        found = await session.execute(
            text('SELECT count(*) FROM membership_state WHERE project_id <> :project'),
            {'project': project},
        )
        assert found.scalar_one() == 0, 'row-level security hides the neighbour'
        assert every.photo_keys
        none = await reads.utility_photo_page(session, other, None, 100)
        assert none.photo_keys == []
