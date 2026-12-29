"""Plans of the library's people routes and of the person-count writers (pending the wave run:
PostgreSQL 18, the 100,000-face library of ``_library_people_seed`` beside a 200,000-photo neighbour).

Each case explains the statement the module sends (read from the module, so a changed query is the one
planned), names the index it must use and requires that no large table is scanned in full. The people
list pages on ``ix_entity_state_list`` (``member_count`` is the photo count, ruling K4); the sorts by name
and by change read the project's persons through the same index prefix. A person's faces read
``ix_face_state_person_entity_key`` and sort the person's rows (a composite ``(person, face_key)`` index
would remove that sort: a migration, so an open item of the gate, not a change here). The planner keeps
its defaults.

Step 3 adds the reads of the library: a person's photos, their count and the people facet of a
person-filtered list (built by ``query.build``, so the statement planned is the one the route sends: the
photos are read through ``ix_face_state_person_entity_key`` and ``ix_faces_photo_key``, or by the
timeline index with a probe per photo), the people suggestions (``ix_entity_state_list``) and the three
reads of the grouping status. The person is one of the seed's persons (25 faces); a person with
thousands of faces is planned with the wave's 500,000-photo set.
"""

from __future__ import annotations

import re
import uuid
from typing import Any

import psycopg
import pytest
from _people_handle import PEOPLE_SEED, PROJECT_FACES, people_from_handle
from _site_plan import capturing, check_captured, explain, undone_session
from fixtures.seed_cache import Seed, seed_handle
from sqlalchemy import text

from src.db.queries.keyset import keyset_clause
from src.db.queries.library_filter import capped_count_sql, facet_sql
from src.db.queries.library_filter.objects import LibraryScope
from src.db.repos import (
    face_cut_reads,
    gallery_state as gs,
    library_people_reads as reads,
    library_search_reads,
    person_faces,
)
from src.db.repos.video_face_tracks import UNHELD_FACES
from src.domain.library_filter import LibraryFilterSpec
from src.services.library import query


pytestmark = pytest.mark.db

# The predicate the people reads used before ``VISIBLE_FACES`` (a still's face, or a video face with a face_state
# row, as an EXISTS under an OR): the reference the left-join form must name the same faces as.
_EXISTS_VISIBLE = 'f.video_frame_key IS NULL OR EXISTS (SELECT 1 FROM face_state pv WHERE pv.face_key = f.face_key)'


def _psycopg(statement: Any) -> str:
    return re.sub(r'(?<!:):(\w+)', r'%(\1)s', str(statement))


def _page(sort_name: str, after: list[Any] | None, *, titled: bool = False) -> str:
    sort = reads.PEOPLE_SORTS[sort_name]
    clause = keyset_clause(sort, after)
    return _psycopg(
        reads.people_page_statement(
            sort, include_hidden=False, named=None, keyset_sql=clause.sql, titled=titled
        )
    )


def _faces(sort: Any, after: list[Any] | None) -> str:
    return _psycopg(reads.faces_page_statement(sort, keyset_sql=keyset_clause(sort, after).sql))


# (case, index that must appear, large tables never scanned, statement)
CASES: tuple[tuple[str, str, tuple[str, ...], str], ...] = (
    ('people by photos', 'ix_entity_state_list', ('entity_state',), _page('photos', None)),
    ('people by photos after', 'ix_entity_state_list', ('entity_state',), _page('photos', [5, 0])),
    ('people by name', 'ix_entity_state_list', ('entity_state',), _page('name', None)),
    ('people by change', 'ix_entity_state_list', ('entity_state',), _page('recent', None)),
    ('people by photos searched', 'ix_entity_state_list', ('entity_state',), _page('photos', None, titled=True)),
    ('persons by wire id', 'uq_entities_entity_id', ('entities',), _psycopg(reads._PERSON_KEYS)),
    ('merge chains', 'pk_entity_state', ('entity_state',), _psycopg(reads._CHAIN_ENDS)),
    ('person cards', 'pk_entity_state', ('entity_state',), _psycopg(reads._PERSONS)),
    ('face of a person', 'uq_faces_face_id', ('faces',), _psycopg(reads._OWNED_FACE)),
    ('face counts', 'ix_face_state_person_entity_key', ('face_state',), _psycopg(reads.face_counts_statement())),
    ('a person faces', 'ix_face_state_person_entity_key', ('face_state',), _faces(reads.FACE_SORT, None)),
    ('a person faces after', 'ix_face_state_person_entity_key', ('face_state',), _faces(reads.FACE_SORT, [1])),
    ('suggestions', 'ix_face_state_person_entity_key', ('face_state',), _faces(reads.SUGGESTION_SORT, None)),
    ('face keys of a list', 'ix_face_state_person_entity_key', ('face_state',), _psycopg(reads.face_keys_statement())),
    ('face keys of a list on kept photos', 'ix_face_state_person_entity_key', ('face_state',), _psycopg(reads.face_keys_statement(('NOT s.hidden',)))),
    ('face crop', 'uq_faces_face_id', ('faces',), _psycopg(reads._FACE_FOR_CROP)),
    ('person recount', 'ix_face_state_person_entity_key', ('face_state',), _psycopg(gs._RECOUNT)),
    ('person recount over some photos', 'ix_faces_photo_key', ('faces',), _psycopg(gs._RECOUNT_OF_PHOTOS)),
    ('person only in the locked folder', 'ix_face_state_person_entity_key', ('face_state',), _psycopg(reads.ONLY_IN_LOCKED_SQL)),
    ('persons merged', 'ix_entity_state_list', ('entity_state',), _psycopg(gs._PERSON_MERGES)),
    ('faces of persons', 'ix_face_state_person_entity_key', ('face_state',), _psycopg(gs._FACES_OF_PERSONS)),
    ('persons of erased photos', 'ix_faces_photo_key', ('faces',), _psycopg(gs._PERSONS_OF_PHOTOS)),
)  # fmt: skip


_PERSON = str(uuid.UUID(int=1))
_SENTINEL_PROJECT, _SENTINEL_KEY = uuid.UUID(int=2), 987_654_321


def _person_list() -> query.BuiltList:
    """The library list of one person's photos, its values bound to sentinels the case rebinds."""
    scope = LibraryScope(
        project_id=_SENTINEL_PROJECT, location_policy='store', person_keys={_PERSON: _SENTINEL_KEY}
    )
    return query.build(scope, query.ListSpec(LibraryFilterSpec(person=(_PERSON,))))


def _rebound(params: dict[str, Any], project: uuid.UUID, key: int) -> dict[str, Any]:
    swap = {_SENTINEL_PROJECT: project, _SENTINEL_KEY: key}
    return {name: swap.get(value, value) for name, value in params.items()}


def _photos_of_a_person(segment: Any) -> tuple[str, dict[str, Any]]:
    sql, params = _person_list().statement(segment, None, 101)
    return _psycopg(sql), params


# (case, index alternatives, large tables never scanned in full, statement and its bound values)
LIST_CASES: tuple[tuple[str, str, tuple[str, ...], tuple[str, dict[str, Any]]], ...] = (
    (
        'a person photos, dated',
        'ix_face_state_person_entity_key|ix_photo_state_taken',
        ('photo_state', 'faces', 'face_state'),
        _photos_of_a_person('v'),
    ),
    (
        'a person photos, undated',
        'ix_face_state_person_entity_key|ix_photo_state_taken',
        ('photo_state', 'faces', 'face_state'),
        _photos_of_a_person('n'),
    ),
    (
        'a person photo count',
        'ix_face_state_person_entity_key|ix_photo_state_taken',
        ('photo_state', 'faces', 'face_state'),
        (
            _psycopg(capped_count_sql(_person_list().where, cap_param='cap')),
            {**_person_list().params, 'cap': 10_001},
        ),
    ),
    (
        'the people facet of a person list',
        'ix_face_state_person_entity_key|ix_photo_state_taken',
        ('photo_state', 'faces', 'face_state'),
        (
            _psycopg(facet_sql('person', _person_list().where, limit_param='lim')),
            {**_person_list().params, 'lim': 20},
        ),
    ),
)  # fmt: skip

# the people suggestions and the grouping status: bound with the seed's own names
STATUS_CASES: tuple[tuple[str, str, tuple[str, ...], str, dict[str, Any]], ...] = (
    (
        'people suggestions',
        'ix_entity_state_list',
        ('entity_state',),
        _psycopg(
            library_search_reads.kept_sql(
                library_search_reads._PEOPLE, library_search_reads.PERSON_IN_VIEW, ()
            )
        ),
        {'project': None, 'pattern': 'a%', 'n': 8, 'exclude': []},
    ),
    ('faces of the library', PROJECT_FACES, ('faces',), _psycopg(reads._FACES_TOTAL), {}),
    (
        'faces no person holds',
        'ix_faces_project_key|uq_faces_face_id|pk_face_state',
        ('face_state', 'faces'),
        _psycopg(reads._FACES_UNASSIGNED),
        {},
    ),
    (
        'last grouping finish',
        'ix_jobs_project_recent',
        ('jobs',),
        _psycopg(reads._LAST_RUN),
        {'group_kind': 'library_people_group', 'assign_kind': 'library_people_assign'},
    ),
    (
        'persons of the project and whether a person acted on each',
        'ix_entity_state_list',
        ('entity_state',),
        _psycopg(person_faces._PERSONS),
        {},
    ),
    (
        'documents a person saved',
        'ix_smart_albums_state|ix_print_documents_recent|uq_config_documents_project_id_kind_name',
        (),
        _psycopg(reads._SAVED_DOCUMENTS),
        {},
    ),
    (
        'last full run mark and grouping digest',
        'ix_jobs_project_recent',
        ('jobs',),
        _psycopg(person_faces._LAST_FULL_RUN),
        {'kind': 'library_people_group'},
    ),
    (
        'faces to cut a tile for',
        'pk_face_state',
        ('face_state', 'faces', 'photos'),
        _psycopg(face_cut_reads._FACES_TO_CUT),
        {'after': 0},
    ),
    (
        'every face the people service sees',
        'ix_face_state_project_id',
        ('face_state', 'faces'),
        _psycopg(person_faces._FACES),
        {},
    ),
    (
        'faces the people service sees, counted to the cap',
        'ix_face_state_project_id',
        ('face_state', 'faces'),
        _psycopg(person_faces._COUNT_FACES),
        {},
    ),
    (
        'visible faces of some photos',
        'ix_faces_photo_key',
        ('face_state', 'faces'),
        _psycopg(person_faces._FACES_OF_PHOTOS),
        {},
    ),
    (
        'faces no person holds since the mark',
        'ix_faces_project_key|pk_faces',
        ('face_state', 'faces'),
        _psycopg(person_faces._UNHELD_SINCE),
        {},
    ),
)  # fmt: skip


def _entity_id(conn: Any, key: int) -> Any:
    row = conn.execute('SELECT entity_id FROM entities WHERE entity_key = %s', (key,)).fetchone()
    assert row is not None
    return row[0]


def _recent_mark(conn: Any, project: uuid.UUID) -> int:
    """The face key a full run read a day ago: the library's newest few thousand faces are newer."""
    row = conn.execute(
        'SELECT max(face_key) - 3000 FROM faces WHERE project_id = %s', (project,)
    ).fetchone()
    assert row is not None
    return int(row[0])


def _extras(conn: psycopg.Connection, handle: dict[str, Any]) -> dict[str, Any]:
    people = people_from_handle(handle)
    conn.execute(
        'INSERT INTO photo_state (photo_key, project_id, taken_local, revision, updated_at) '
        'SELECT photo_key, project_id, created_at, 1, now() FROM photos WHERE project_id = %s '
        'ON CONFLICT (photo_key) DO UPDATE SET taken_local = EXCLUDED.taken_local',
        (people.project,),
    )
    conn.execute(
        'UPDATE photo_state SET taken_local = NULL WHERE project_id = %s AND photo_key %% 29 = 0',
        (people.project,),
    )
    # a person's count is over the photos a person sees: their state rows exist first
    conn.execute(_psycopg(gs._RECOUNT_ALL), {'p': people.project, 'states': list(gs.OWNING)})
    conn.execute('ANALYZE entity_state')
    conn.execute('ANALYZE photo_state')
    conn.execute('VACUUM (ANALYZE) faces')  # what autovacuum does: the count reads the index alone
    return handle


PG_SEED = Seed(_extras, defer_foreign_keys=('photo_state',), on=PEOPLE_SEED)


@pytest.fixture(scope='module')
def planner(pg):
    people = people_from_handle(seed_handle(pg, PG_SEED))
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        yield (
            conn,
            {
                'p': people.project,
                'k': people.person_keys[0],
                'id': _entity_id(conn, people.person_keys[0]),
                'ids': [_entity_id(conn, k) for k in people.person_keys[:3]],
                'keys': people.person_keys[:3],
                'ks': people.person_keys[:3],
                'max_depth': reads.MERGE_CHAIN_MAX,
                'states': list(reads.OWNING),
                'limit': 101,
                'persons': people.person_keys[:100],
                'excluded': people.photo_keys[:10],
                'photos': people.photo_keys[:1000],
                'ks0': 5,
                'ks1': 0,
                'cap': 10_001,
                'title_q': 'ada:*',
                'mark': _recent_mark(conn, people.project),
            },
        )


@pytest.mark.parametrize(('case', 'index', 'tables', 'statement'), CASES, ids=[c[0] for c in CASES])
def test_each_people_statement_uses_its_index_and_never_scans_its_table(
    planner, case: str, index: str, tables: tuple[str, ...], statement: str
) -> None:
    conn, params = planner
    plan = explain(conn, statement, params)
    assert index in plan, f'{case}: {index} is not used:\n{plan}'
    for table in tables:
        assert f'Seq Scan on {table}' not in plan, f'{case}:\n{plan}'


@pytest.mark.parametrize(
    ('case', 'index', 'tables', 'built'), LIST_CASES, ids=[c[0] for c in LIST_CASES]
)
def test_each_library_read_of_a_person_uses_its_index_and_never_scans_a_large_table(
    planner, case: str, index: str, tables: tuple[str, ...], built: tuple[str, dict[str, Any]]
) -> None:
    conn, params = planner
    statement, bound = built
    plan = explain(conn, statement, _rebound(bound, params['p'], params['k']))
    assert any(i in plan for i in index.split('|')), f'{case}: none of {index} is used:\n{plan}'
    for table in tables:
        assert f'Seq Scan on {table}' not in plan, f'{case}:\n{plan}'


@pytest.mark.parametrize(
    ('case', 'index', 'tables', 'statement', 'extra'),
    STATUS_CASES,
    ids=[c[0] for c in STATUS_CASES],
)
def test_the_suggestions_and_the_grouping_status_use_their_index(
    planner, case: str, index: str, tables: tuple[str, ...], statement: str, extra: dict[str, Any]
) -> None:
    conn, params = planner
    bound = {**params, **{k: params['p'] if k == 'project' else v for k, v in extra.items()}}
    plan = explain(conn, statement, bound)
    assert any(i in plan for i in index.split('|')), f'{case}: none of {index} is used:\n{plan}'
    for table in tables:
        assert f'Seq Scan on {table}' not in plan, f'{case}:\n{plan}'
    if case.startswith('faces'):
        assert 'Limit' in plan, f'{case}: the count does not stop at its cap:\n{plan}'


def test_the_unheld_faces_are_the_visible_faces_no_person_holds(planner) -> None:
    """``UNHELD_FACES`` (one left join, so its plan reads no whole table) names the same faces as the visible
    predicate and ``NOT EXISTS`` of an owning state it replaced: ten faces, a still and a video face in each of
    the five states of a face (no row, unassigned, suggested, assigned, confirmed). A video face with no
    ``face_state`` row is not seen by the people service; a still's face with none is unheld."""
    conn, params = planner
    states = list(reads.OWNING)
    with conn.transaction(force_rollback=True):
        conn.execute('SET LOCAL session_replication_role = replica')
        first = conn.execute(
            'INSERT INTO faces (project_id, photo_key, face_id, analyser_id, bbox, landmarks, det_score, '
            'side_px, video_frame_key) SELECT %(p)s, %(photo)s, gen_random_uuid(), a.analyser_id, '
            'ARRAY[0.1, 0.1, 0.3 + g / 100.0, 0.3]::real[], array_fill(0.5::real, ARRAY[10]), 0.9, 80, '
            'CASE WHEN g >= 5 THEN 900000000 + g END FROM generate_series(0, 9) g, '
            '(SELECT min(analyser_id) AS analyser_id FROM analysers) a ORDER BY g RETURNING face_key',
            {'p': params['p'], 'photo': params['photos'][0]},
        ).fetchall()
        keys = [r[0] for r in first]
        conn.execute(
            'INSERT INTO face_state (face_key, project_id, person_entity_key, person_state) '
            "SELECT k, %(p)s, CASE WHEN s = 'unassigned' THEN NULL ELSE %(k)s END, s FROM unnest(%(keys)s::bigint[], "
            '%(kinds)s::text[]) AS t(k, s)',
            {
                'p': params['p'],
                'k': params['k'],
                'keys': [k for i, k in enumerate(keys) if i % 5],
                'kinds': [
                    ['', 'unassigned', 'suggested', 'assigned', 'confirmed'][i % 5]
                    for i in range(10)
                    if i % 5
                ],
            },
        )
        held_before = 'f.face_key = ANY(%(keys)s) AND f.project_id = %(p)s'
        old = conn.execute(
            f'SELECT f.face_key FROM faces f WHERE {held_before} AND ({_EXISTS_VISIBLE}) AND NOT EXISTS ('
            'SELECT 1 FROM face_state fs WHERE fs.face_key = f.face_key AND fs.person_state = ANY(%(states)s)) '
            'ORDER BY 1',
            {'keys': keys, 'p': params['p'], 'states': states},
        ).fetchall()
        new = conn.execute(
            _psycopg(
                f'SELECT f.face_key FROM {UNHELD_FACES} AND f.face_key = ANY(:keys) ORDER BY 1'
            ),
            {'keys': keys, 'p': params['p'], 'states': states},
        ).fetchall()
    # stills: no row, unassigned, suggested; video faces (index 5 to 9): unassigned and suggested only
    assert [r[0] for r in new] == [keys[i] for i in (0, 1, 2, 6, 7)]
    assert new == old


def test_the_visible_faces_are_the_faces_the_exists_form_named_in_every_project(planner) -> None:
    """``person_faces._FACES``, ``_COUNT_FACES`` and ``_FACES_OF_PHOTOS`` name the faces the EXISTS-under-OR
    predicate named: in the planner project and two others, still and video faces, each with no ``face_state``
    row, or a row that is unassigned, suggested, assigned (a named person) or confirmed (an unnamed one).
    Only the project's own stills and the exemplars (video faces with a row) are seen, nothing of a neighbour."""
    conn, params = planner
    states = ['', 'unassigned', 'suggested', 'assigned', 'confirmed']
    mine, others = params['p'], [uuid.uuid4(), uuid.uuid4()]
    with conn.transaction(force_rollback=True):
        conn.execute('SET LOCAL session_replication_role = replica')
        analyser = conn.execute('SELECT min(analyser_id) FROM analysers').fetchone()[0]
        photo = params['photos'][0]
        for project in (mine, *others):
            keys = [
                r[0]
                for r in conn.execute(
                    'INSERT INTO faces (project_id, photo_key, face_id, analyser_id, bbox, landmarks, '
                    'det_score, side_px, video_frame_key) SELECT %(p)s, %(photo)s, gen_random_uuid(), '
                    '%(a)s, ARRAY[0.1, 0.1, 0.3, 0.3]::real[], array_fill(0.5::real, ARRAY[10]), 0.9, 80, '
                    'CASE WHEN g >= 5 THEN 900000000 + g END FROM generate_series(0, 9) g ORDER BY g '
                    'RETURNING face_key',
                    {'p': project, 'photo': photo, 'a': analyser},
                ).fetchall()
            ]
            conn.execute(
                'INSERT INTO face_state (face_key, project_id, person_entity_key, person_state) '
                "SELECT k, %(p)s, CASE WHEN s = 'unassigned' THEN NULL ELSE %(k)s END, s "
                'FROM unnest(%(keys)s::bigint[], %(kinds)s::text[]) AS t(k, s)',
                {
                    'p': project,
                    'k': params['k'],
                    'keys': [k for i, k in enumerate(keys) if i % 5],
                    'kinds': [states[i % 5] for i in range(10) if i % 5],
                },
            )
        old = conn.execute(
            f'SELECT f.face_key FROM faces f WHERE f.project_id = %(p)s AND ({_EXISTS_VISIBLE}) ORDER BY 1',
            {'p': mine},
        ).fetchall()
        new = conn.execute(_psycopg(person_faces._FACES), {'p': mine}).fetchall()
        counted = conn.execute(
            _psycopg(person_faces._COUNT_FACES), {'p': mine, 'cap': 10**9}
        ).fetchone()
        capped = conn.execute(_psycopg(person_faces._COUNT_FACES), {'p': mine, 'cap': 7}).fetchone()
        of_photo = conn.execute(
            _psycopg(person_faces._FACES_OF_PHOTOS), {'p': mine, 'photos': [photo]}
        ).fetchall()
        neighbours = conn.execute(_psycopg(person_faces._FACES), {'p': others[0]}).fetchall()
    assert sorted(r[0] for r in new) == [r[0] for r in old]
    assert counted == (len(old),)
    assert capped == (7,)
    assert sorted(r[0] for r in of_photo) == sorted(r[0] for r in new if r[2] == photo)
    # per project: five stills and the four video faces that hold a row: 5 + 4 more than the seeded library
    assert len(neighbours) == 5 + 4


@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_the_counts_of_a_person_under_a_view_read_the_person_index_and_the_photo_key(
    planner,
) -> None:
    conn, params = planner
    view = ['NOT s.hidden']
    with capturing() as capture:
        async with undone_session(params['p']) as session:
            capture.step('photo counts under a view', 'ix_face_state_person_entity_key')
            await reads.visible_photo_counts(session, params['ks'], view, {})
            capture.step('faces total under a view', 'ix_face_state_person_entity_key')
            await reads.faces_total(session, params['p'], params['k'], list(reads.OWNING), view)
        capture.statement(
            'the kept-photo test of a face',
            'ix_face_state_person_entity_key',
            text(
                'SELECT fs.face_key FROM face_state fs WHERE fs.project_id = :p '
                f'AND fs.person_entity_key = :k{reads.on_kept_photo(view)}'
            ),
            {'p': params['p'], 'k': params['k']},
        )
    check_captured(conn, capture, project=params['p'], large={'face_state', 'faces', 'photo_state'})
