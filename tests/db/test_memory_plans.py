"""Plans of the memories engine's statements (pending the wave run: needs PostgreSQL 18 and a library of
100,000 photos with 2,000 memories, 300 events and 100 people beside a neighbour's rows).

Every statement of ``library_memory_reads``, ``library_memory_person_reads``, ``library_memory_writes`` and
``library_memory_views`` is captured from the code that runs it, then explained as the owner role with the
planner at its defaults: the plan must name the index of the statement (``a|b``: either; ``None``: the
statement reads every row of a small table of its project) and hold no sequential scan of a large table.
The one whole-library aggregate, the months with photos, reads every photo once whatever the plan; it is
named in ``WHOLE_LIBRARY`` and runs in the nightly build only.
"""

from __future__ import annotations

import datetime as dt
import json
import uuid
from typing import Any

import _library_query_seed as seed
import psycopg
import pytest
from _app_plan import app_explain, binds_settings
from _storage_seed import analyser
from sqlalchemy import event
from sqlalchemy.engine import Engine

from src.config.project_context import bind_project
from src.db.repos import (
    graph_reads,
    library_memory_person_reads as person_reads,
    library_memory_reads as reads,
    library_memory_views as views,
    library_memory_writes as writes,
)
from src.db.session import async_session_factory, project_tx
from src.domain.title_words import title_prefix_query
from src.services.library.memories.eligibility import eligibility
from src.services.projects.records import record_from_row
from src.services.projects.store import get_row


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

LARGE = {
    'photos',
    'photo_state',
    'membership_state',
    'entity_edges',
    'entity_state',
    'analysis_ledger',
    'faces',
    'face_state',
    'memory_member_details',
}
WHOLE_LIBRARY = {
    # every photo's processed state decides whether it counts, so the month counts read each photo, its
    # ledger rows and (to tell "no face" from "faces not grouped") the photo_key of every face
    'month counts': {'photo_state', 'faces'},
    # these read the state of every memory of the project (a kind's dismissals, the saved ones, the
    # list of one state): the join is bounded by project_id and kind = 'memory', but in the fixture
    # 2,000 of the ~3,100 rows of entity_state are memories, so reading the table whole is the plan
    # that touches the fewest pages; entity_state holds named things (memories, events, people,
    # keywords, albums), never one row per photo
    'kind history': {'entity_state'},
    'kept photo sets': {'entity_state'},
    'list total of a state': {'entity_state'},
    # the standout rule judges every event of the library, 2,000 of them to a statement
    # (``event_standout.PEOPLE_CHUNK``): their photos are most of the library, so one pass over the
    # faces joined to the members is the plan that touches the fewest pages, not one index probe per photo
    'people of events': {'faces'},
}
MEMBERS_OF_ENTITY = 'pk_membership_state|ix_membership_state_weight|ix_membership_state_position'
"""The statements that read the photos of one entity: its primary key prefix, or one of the two partial
indexes that lead with ``entity_key`` and carry the statement's ``subject_kind = 'photo'``; each is
bounded by the entity, and the planner takes whichever its statistics make cheaper."""
MEMORIES = 2_000
EVENTS = 300
PEOPLE = 100
EXCLUDED = [9_000_001, 9_000_002]
"""Persons a rule keeps out (keys no entity holds): the anti-join of every list and pick statement takes them."""
FACE_EVERY = 5
"""One photo in five holds a face."""


@pytest.fixture(scope='module')
def library(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = seed.seed_library_query(conn)
        gen = analyser(conn, 'memories', 'plan', '1')
        with seed.seed.unchecked_loading(conn):
            for kind, count in (('memory', MEMORIES), ('event', EVENTS), ('person', PEOPLE)):
                conn.execute(
                    'INSERT INTO entities (project_id, kind, analyser_id) '
                    'SELECT %s, %s, %s FROM generate_series(1, %s)',
                    (project, kind, gen, count),
                )
            conn.execute(
                'INSERT INTO entity_state (entity_key, project_id, kind, name, name_key, state, '
                'member_count, revision, updated_at) SELECT e.entity_key, e.project_id, e.kind, '
                "'n' || e.entity_key, 'n' || e.entity_key, CASE e.kind WHEN 'memory' THEN 'suggested' "
                "ELSE 'active' END, 300, 1, now() FROM entities e WHERE e.project_id = %s "
                "AND e.kind IN ('memory', 'event', 'person')",
                (project,),
            )
            conn.execute(
                'INSERT INTO memory_details (entity_key, project_id, kind, period_start, period_end, '
                'score, title_source, reasons, generator_version, analyser_id) SELECT e.entity_key, '
                "e.project_id, 'period', DATE '2020-01-01' + (e.entity_key %% 2000)::int, "
                "DATE '2020-01-08', 1.0, 'template', "
                "jsonb_build_object('subject', 'period:month:' || e.entity_key, 'items', '[]'::jsonb), "
                "'plan', %s FROM entities e WHERE e.project_id = %s AND e.kind = 'memory'",
                (gen, project),
            )
            conn.execute(
                'INSERT INTO event_details (entity_key, project_id, start_local, end_local, '
                'photo_count, away_from_home, segmenter_version, analyser_id) SELECT e.entity_key, '
                "e.project_id, TIMESTAMP '2020-01-01' + (e.entity_key %% 900) * INTERVAL '1 day', "
                "TIMESTAMP '2020-01-01' + (e.entity_key %% 900) * INTERVAL '1 day' + INTERVAL '2 hours', "
                "30 + e.entity_key %% 100, false, 'plan', %s FROM entities e "
                "WHERE e.project_id = %s AND e.kind = 'event'",
                (gen, project),
            )
            conn.execute(
                'INSERT INTO memory_chapters (entity_key, project_id, idx, title) SELECT e.entity_key, '
                "e.project_id, g, 'chapter ' || g FROM entities e, generate_series(0, 3) g "
                "WHERE e.project_id = %s AND e.kind = 'memory'",
                (project,),
            )
            conn.execute(
                'INSERT INTO entity_relations (project_id, src_key, relation, dst_key, weight, support, '
                "analyser_id, built_on) SELECT m.project_id, m.entity_key, 'about', p.entity_key, 1, '{}', %s, "
                'current_date FROM entities m JOIN LATERAL (SELECT entity_key FROM entities WHERE project_id = %s '
                "AND kind = 'person' ORDER BY entity_key LIMIT 1) p ON true "
                "WHERE m.project_id = %s AND m.kind = 'memory'",
                (gen, project, project),
            )
            for kind, count in (('memory', MEMORIES), ('event', EVENTS)):
                conn.execute(
                    'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, '
                    "source) SELECT m.entity_key, p.project_id, 'photo', p.photo_key, 'machine' "
                    'FROM photos p JOIN (SELECT e.entity_key, row_number() OVER (ORDER BY e.entity_key) '
                    f"- 1 AS n FROM entities e WHERE e.project_id = %s AND e.kind = '{kind}') m "
                    f'ON p.photo_key %% {count} = m.n WHERE p.project_id = %s',
                    (project, project),
                )
            conn.execute(
                'INSERT INTO memory_member_details (entity_key, project_id, photo_key, chapter_idx, '
                'position, role, reasons) SELECT s.entity_key, s.project_id, s.subject_key, '
                "s.subject_key %% 4, s.subject_key, CASE WHEN s.subject_key %% 50 = 0 THEN 'cover' "
                "ELSE 'member' END, '[]' FROM membership_state s JOIN entities e "
                "ON e.entity_key = s.entity_key AND e.kind = 'memory' WHERE s.project_id = %s",
                (project,),
            )
            conn.execute(
                'INSERT INTO entity_edges (entity_key, project_id, subject_kind, subject_key, '
                "analyser_id) SELECT s.entity_key, s.project_id, 'photo', s.subject_key, %s "
                'FROM membership_state s JOIN entities e ON e.entity_key = s.entity_key AND '
                "e.kind = 'memory' WHERE s.project_id = %s",
                (gen, project),
            )
            conn.execute(
                'INSERT INTO faces (project_id, photo_key, face_id, analyser_id, bbox, landmarks, '
                'det_score, side_px) SELECT project_id, photo_key, gen_random_uuid(), %s, '
                "'{0.1,0.1,0.3,0.3}', array_fill(0.5::real, ARRAY[10]), 0.9, 80 FROM photos "
                'WHERE project_id = %s AND photo_key %% %s = 0',
                (gen, project, FACE_EVERY),
            )
            conn.execute(
                'INSERT INTO face_state (face_key, project_id, person_entity_key, person_state) '
                "SELECT f.face_key, f.project_id, p.entity_key, 'assigned' FROM faces f JOIN "
                '(SELECT entity_key, row_number() OVER (ORDER BY entity_key) - 1 AS n FROM entities '
                "WHERE project_id = %s AND kind = 'person') p ON f.face_key %% %s = p.n "
                'WHERE f.project_id = %s',
                (project, PEOPLE, project),
            )
        # VACUUM ANALYZE, not ANALYZE: the rows above are new, so without the visibility map the planner
        # cannot read ix_faces_photo_key as an index-only scan and reads the heap of faces instead
        seed.seed.vacuum(
            conn,
            'entities',
            'entity_state',
            'memory_details',
            'event_details',
            'memory_chapters',
            'memory_member_details',
            'membership_state',
            'entity_edges',
            'faces',
            'face_state',
        )
        yield conn, project


def _nodes(plan: dict[str, Any]):
    yield plan
    for child in plan.get('Plans', []):
        yield from _nodes(child)


def _check(conn: Any, name: str, index: str | None, statement: str, params: Any) -> list[str]:
    plan = app_explain(conn, 'EXPLAIN (FORMAT JSON) ' + statement, params).fetchone()[0]
    plan = plan if isinstance(plan, list) else json.loads(plan)
    nodes = list(_nodes(plan[0]['Plan']))
    used = {n.get('Index Name') for n in nodes}
    problems = []
    if index is not None and not used & set(index.split('|')):
        problems.append(f'{name}: the plan does not use {index} (it used {sorted(map(str, used))})')
    allowed = WHOLE_LIBRARY.get(name, set())
    problems += [
        f'{name}: sequential scan of {n["Relation Name"]} (plan rows {n.get("Plan Rows")}, '
        f'filter {n.get("Filter")}); the plan used {sorted(map(str, used))}'
        for n in nodes
        if n['Node Type'] == 'Seq Scan'
        and n.get('Relation Name') in LARGE
        and n.get('Relation Name') not in allowed
    ]
    return problems


async def test_every_memory_statement_names_its_index_and_scans_no_large_table(library) -> None:
    conn, project = library
    captured: list[tuple[str, str, Any]] = []
    label = {'name': ''}

    def capture(
        _conn: Any, _cursor: Any, statement: str, parameters: Any, _context: Any, _many: Any
    ) -> None:
        verb = statement.lstrip().upper().split(' ', 1)[0]
        if (
            label['name']
            and verb in ('SELECT', 'WITH', 'UPDATE', 'DELETE')
            and not binds_settings(statement)
        ):
            captured.append((label['name'], statement, parameters))

    expected: dict[str, str | None] = {}

    async def step(name: str, index: str | None, call: Any) -> Any:
        label['name'] = name
        expected[name] = index
        try:
            return await call
        finally:
            label['name'] = ''

    event.listen(Engine, 'before_cursor_execute', capture)
    try:
        ((slug,),) = conn.execute('SELECT slug FROM projects WHERE id = %s', (project,)).fetchall()
        # eligibility reads the library's meanings document, a config-store read of the bound project
        with bind_project(record_from_row(await get_row(slug))):
            async with async_session_factory()() as session:
                e = await eligibility(session, project)
        photos = list(range(1_000, 1_100))
        first = dt.datetime.combine(dt.date(2020, 3, 1), dt.time.min)
        window = [(first, first + dt.timedelta(days=7))]
        async with async_session_factory()() as session, project_tx(session, project):
            keys = [
                r[0]
                for r in conn.execute(
                    "SELECT entity_key FROM entities WHERE project_id = %s AND kind = 'memory' "
                    'ORDER BY entity_key LIMIT 20',
                    (project,),
                ).fetchall()
            ]
            events = [
                r[0]
                for r in conn.execute(
                    "SELECT entity_key FROM entities WHERE project_id = %s AND kind = 'event' "
                    'ORDER BY entity_key LIMIT 20',
                    (project,),
                ).fetchall()
            ]
            memory_id = conn.execute(
                'SELECT entity_id FROM entities WHERE entity_key = %s', (keys[0],)
            ).fetchone()[0]
            where, params = e.where, e.params
            members_where = e.member_where  # how every read of a memory's members applies the rules
            await step(
                'eligible counts',
                MEMBERS_OF_ENTITY,
                reads.eligible_counts(session, project, keys, members_where, params),
            )
            await step(
                'utility counts',
                MEMBERS_OF_ENTITY,
                reads.utility_counts(session, project, events),
            )
            await step(
                'eligible members',
                MEMBERS_OF_ENTITY,
                reads.eligible_members(session, project, events[:1], where, params, 5_000),
            )
            await step(
                'photos in ranges',
                'ix_photo_state_taken',
                reads.photos_in_ranges(session, project, window, where, params, 5_000),
            )
            await step('month counts', None, reads.month_counts(session, project, where, params))
            await step('taken bounds', 'ix_photo_state_taken', reads.taken_bounds(session, project))
            page = await step(
                'event rows',
                'ix_event_details_range|pk_event_details',
                reads.event_rows(session, project, 'event', None, 500),
            )
            await step(
                'event rows after a key',
                'ix_event_details_range',
                reads.event_rows(
                    session, project, 'event', (page[-1].start_local, page[-1].entity_key), 500
                ),
            )
            await step('taken years', 'pk_photo_state', reads.taken_years(session, project, photos))
            await step('median event size', None, reads.median_event_size(session, project))
            await step(
                'photo facts',
                'pk_photos|pk_photo_state|pk_photo_signals',
                reads.photo_facts(session, project, photos),
            )
            await step(
                'face traits',
                'pk_photo_face_traits',
                reads.face_traits(session, project, photos),
            )
            await step(
                'photo weights',
                'pk_photo_state|ix_photo_state_added',
                reads.photo_weights(session, project, e.weight_sql, params, photos),
            )
            await step(
                'eligible among',
                # equality on both columns is served by pk_photo_state and by ix_photo_state_added
                # (project_id, photo_key DESC); the planner picks either, as for 'photo weights'
                'pk_photo_state|ix_photo_state_added',
                reads.eligible_among(session, project, photos, where, params),
            )
            await step(
                "eligible among a memory's members",
                'pk_photo_state|ix_photo_state_added',
                reads.eligible_among(
                    session, project, photos, members_where, params, memory_key=keys[0]
                ),
            )
            await step(
                'eligible render members',
                None,
                reads.eligible_render_members(session, project, [1, 2], members_where, params),
            )
            await step(
                'people of photos',
                'ix_faces_photo_key',
                reads.people_of_photos(session, project, photos),
            )
            important = await step(
                'important people',
                'ix_entity_state_list',
                person_reads.important_people(session, project, 200, 3),
            )
            await step(
                'person photos',
                'ix_face_state_person_entity_key',
                person_reads.person_photos(
                    session, project, important[0].person_key, where, params, 5_000
                ),
            )
            await step(
                'person photos at an event',
                'ix_faces_photo_key',
                person_reads.person_photos_at(
                    session, project, important[0].person_key, events[0], where, params, 5_000
                ),
            )
            # the fixture holds no gathering, so no index is named: the statement is held to scanning no
            # large table (the gathered_at rows of a group, then the faces of their photos by photo)
            await step(
                'group photos',
                None,
                person_reads.group_photos(
                    session,
                    project,
                    events[0],
                    [important[0].person_key, important[0].person_key + 1],
                    where,
                    params,
                    5_000,
                ),
            )
            await step(
                'events spanned',
                'ix_membership_state_subject',
                person_reads.events_spanned(session, project, photos),
            )
            every_event = [
                r[0]
                for r in conn.execute(
                    "SELECT entity_key FROM entities WHERE project_id = %s AND kind = 'event'",
                    (project,),
                ).fetchall()
            ]
            await step(
                'people of events',
                None,
                person_reads.people_of_events(session, project, every_event, 2),
            )
            # G1: a chunk of the graph build's presence read; five events are about 1.6% of the photos, so the
            # faces are read through their photo index, not by a scan
            await step(
                'presence chunk',
                'ix_faces_photo_key',
                graph_reads.presence_chunk(session, project, 0, 5),
            )
            stored = await step(
                'stored page',
                'ix_memory_details_period',
                writes.stored_page(session, project, 'period', None, 500),
            )
            await step(
                'stored page after a key',
                'ix_memory_details_period',
                writes.stored_page(
                    session,
                    project,
                    'period',
                    (stored[-1].period_start, stored[-1].entity_key),
                    500,
                ),
            )
            now = dt.datetime.now(dt.UTC)
            await step('kind history', None, writes.kind_history(session, project, 'period'))
            await step('kept photo sets', None, writes.kept_photo_sets(session, project, now))
            await step(
                'mark seen', 'pk_memory_details', writes.mark_seen(session, project, keys, now)
            )
            await step('edge photos', 'pk_entity_edges', writes.edge_photos(session, keys[0]))
            await step(
                'delete edges except',
                'pk_entity_edges',
                writes.delete_edges_except(session, keys[0], 1, {1, 2}),
            )
            await step(
                'rename machine',
                'entities_pkey|pk_entities',
                writes.rename_machine(session, keys[0], 'x'),
            )
            await step(
                'replace chapters',
                'pk_memory_chapters',
                writes.replace_chapters(session, project, keys[:1], []),
            )
            await step(
                'replace members',
                'pk_memory_member_details',
                writes.replace_members(session, project, keys[:1], []),
            )
            await step(
                'list page',
                'ix_memory_details_period',
                views.list_page(
                    session,
                    project,
                    state='suggested',
                    kind='period',
                    stage='ready',
                    after=None,
                    limit=51,
                    excluded=EXCLUDED,
                ),
            )
            # a title query: the keys come from the word index through ``op_collections_matching``
            await step(
                'list page by title',
                'ix_memory_details_period|pk_entity_state',
                views.list_page(
                    session,
                    project,
                    state=None,
                    kind=None,
                    stage='ready',
                    after=None,
                    limit=51,
                    excluded=EXCLUDED,
                    title_q=title_prefix_query('n1'),
                ),
            )
            # memory_details holds only this project's memories in the fixture, so its project predicate
            # keeps every row and the plan reads them up to the cap of the LIMIT (no index to name on it);
            # the index the statement is held to is the probe per memory for an eligible photo
            await step(
                'list total',
                MEMBERS_OF_ENTITY,
                views.total(
                    session,
                    project,
                    state=None,
                    kind=None,
                    stage='ready',
                    where=members_where,
                    params=params,
                    excluded=EXCLUDED,
                ),
            )
            await step(
                'list total by title',
                MEMBERS_OF_ENTITY,
                views.total(
                    session,
                    project,
                    state=None,
                    kind=None,
                    stage='ready',
                    where=members_where,
                    params=params,
                    excluded=EXCLUDED,
                    title_q=title_prefix_query('n1'),
                ),
            )
            await step(
                'list kinds',
                MEMBERS_OF_ENTITY,
                views.kind_counts(
                    session,
                    project,
                    state=None,
                    stage='ready',
                    where=members_where,
                    params=params,
                    excluded=EXCLUDED,
                ),
            )
            await step(
                'list total of a state',
                MEMBERS_OF_ENTITY,
                views.total(
                    session,
                    project,
                    state='suggested',
                    kind='period',
                    stage='draft',
                    where=members_where,
                    params=params,
                    excluded=EXCLUDED,
                ),
            )
            await step(
                'memory by its id',
                'uq_entities_entity_id',
                views.memory_row(session, project, memory_id, EXCLUDED),
            )
            await step('chapters', 'pk_memory_chapters', views.chapters(session, keys[0]))
            await step(
                'member page',
                'pk_membership_state',
                views.member_page(session, project, keys[0], members_where, params, 500),
            )
            await step(
                'members among',
                MEMBERS_OF_ENTITY,
                views.members_among(session, keys[0], photos),
            )
            await step(
                'eligible covers',
                'pk_membership_state',
                views.eligible_covers(session, project, keys, members_where, params),
            )
            await step(
                'added count',
                MEMBERS_OF_ENTITY,
                views.added_count(session, project, keys[0], e.added_where, params),
            )
            await step(
                'member days',
                MEMBERS_OF_ENTITY,
                views.member_days(session, project, keys[0]),
            )
            candidates = await step(
                'candidate page',
                'ix_photo_state_taken',
                views.candidate_page(
                    session,
                    project,
                    keys[0],
                    window,
                    where=e.where_added,
                    utility=e.utility,
                    params=params,
                    after=None,
                    limit=201,
                ),
            )
            await step(
                'candidate page after a key',
                'ix_photo_state_taken',
                views.candidate_page(
                    session,
                    project,
                    keys[0],
                    window,
                    where=e.where_added,
                    utility=e.utility,
                    params=params,
                    after=(candidates[-1].taken_local, candidates[-1].photo_key)
                    if candidates
                    else (first, 1),
                    limit=201,
                ),
            )
            await step(
                'mark ready',
                'pk_memory_details',
                writes.mark_ready(session, project, keys[0], dt.datetime.now(dt.UTC)),
            )
            await step(
                'set new photo count',
                'pk_memory_details',
                writes.set_new_photo_count(session, project, keys[0], 3),
            )
            await step(
                'photos that arrived after a build',
                'pk_photos|ix_photos_project_photo',
                reads.arrived_after(
                    session, project, photos, dt.datetime.now(dt.UTC) - dt.timedelta(days=1)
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


async def test_a_memory_read_never_returns_another_projects_rows(library) -> None:
    _conn, project = library
    async with async_session_factory()() as session, project_tx(session, project):
        mine = await writes.stored_page(session, project, 'period', None, 500)
        other = await writes.stored_page(session, uuid.uuid4(), 'period', None, 500)
    assert mine
    assert other == []
