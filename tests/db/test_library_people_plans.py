"""Plans of the library's people routes and of the person-count writers (pending the wave run:
PostgreSQL 18, the 100,000-face library of ``_library_people_seed`` beside a 200,000-photo neighbour).

Each case explains the statement the module sends (read from the module, so a changed query is the one
planned), names the index it must use and requires that no large table is scanned in full. The people
list pages on ``ix_entity_state_list`` (``member_count`` is the photo count, ruling K4); the sorts by name
and by change read the project's persons through the same index prefix. A person's faces read
``ix_face_state_person_entity_key`` and sort the person's rows (a composite ``(person, face_key)`` index
would remove that sort: a migration, so an open item of the gate, not a change here). The planner keeps
its defaults.
"""

from __future__ import annotations

import re
from typing import Any

import _library_people_seed as seed
import psycopg
import pytest

from src.db.queries.keyset import keyset_clause
from src.db.repos import gallery_state as gs, library_people_reads as reads


pytestmark = pytest.mark.db


def _psycopg(statement: Any) -> str:
    return re.sub(r'(?<!:):(\w+)', r'%(\1)s', str(statement))


def _page(sort_name: str, after: list[Any] | None) -> str:
    sort = reads.PEOPLE_SORTS[sort_name]
    clause = keyset_clause(sort, after)
    return _psycopg(
        reads.people_page_statement(sort, include_hidden=False, named=None, keyset_sql=clause.sql)
    )


def _faces(sort: Any, after: list[Any] | None) -> str:
    return _psycopg(reads.faces_page_statement(sort, keyset_sql=keyset_clause(sort, after).sql))


# (case, index that must appear, large tables never scanned, statement)
CASES: tuple[tuple[str, str, tuple[str, ...], str], ...] = (
    ('people by photos', 'ix_entity_state_list', ('entity_state',), _page('photos', None)),
    ('people by photos after', 'ix_entity_state_list', ('entity_state',), _page('photos', [5, 0])),
    ('people by name', 'ix_entity_state_list', ('entity_state',), _page('name', None)),
    ('people by change', 'ix_entity_state_list', ('entity_state',), _page('recent', None)),
    ('persons by wire id', 'uq_entities_entity_id', ('entities',), _psycopg(reads._PERSON_KEYS)),
    ('merge chains', 'pk_entity_state', ('entity_state',), _psycopg(reads._CHAIN_ENDS)),
    ('person cards', 'pk_entity_state', ('entity_state',), _psycopg(reads._PERSONS)),
    ('face of a person', 'uq_faces_face_id', ('faces',), _psycopg(reads._OWNED_FACE)),
    ('face counts', 'ix_face_state_person_entity_key', ('face_state',), _psycopg(reads._FACE_COUNTS)),
    ('a person faces', 'ix_face_state_person_entity_key', ('face_state',), _faces(reads.FACE_SORT, None)),
    ('a person faces after', 'ix_face_state_person_entity_key', ('face_state',), _faces(reads.FACE_SORT, [1])),
    ('suggestions', 'ix_face_state_person_entity_key', ('face_state',), _faces(reads.SUGGESTION_SORT, None)),
    ('face crop', 'uq_faces_face_id', ('faces',), _psycopg(reads._FACE_FOR_CROP)),
    ('person recount', 'ix_face_state_person_entity_key', ('face_state',), _psycopg(gs._RECOUNT)),
    ('persons merged', 'ix_entity_state_list', ('entity_state',), _psycopg(gs._PERSON_MERGES)),
    ('faces of persons', 'ix_face_state_person_entity_key', ('face_state',), _psycopg(gs._FACES_OF_PERSONS)),
    ('persons of erased photos', 'ix_faces_photo_key', ('faces',), _psycopg(gs._PERSONS_OF_PHOTOS)),
)  # fmt: skip


def _entity_id(conn: Any, key: int) -> Any:
    row = conn.execute('SELECT entity_id FROM entities WHERE entity_key = %s', (key,)).fetchone()
    assert row is not None
    return row[0]


@pytest.fixture(scope='module')
def planner(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        people = seed.seed_people(conn, app_role=pg.settings.user('app'))
        conn.execute(_psycopg(gs._RECOUNT_ALL), {'p': people.project, 'states': list(gs.OWNING)})
        conn.execute('ANALYZE entity_state')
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
            },
        )


def explain(conn: Any, statement: str, params: dict[str, Any]) -> str:
    return '\n'.join(r[0] for r in conn.execute('EXPLAIN ' + statement, params).fetchall())


@pytest.mark.parametrize(('case', 'index', 'tables', 'statement'), CASES, ids=[c[0] for c in CASES])
def test_each_people_statement_uses_its_index_and_never_scans_its_table(
    planner, case: str, index: str, tables: tuple[str, ...], statement: str
) -> None:
    conn, params = planner
    plan = explain(conn, statement, params)
    assert index in plan, f'{case}: {index} is not used:\n{plan}'
    for table in tables:
        assert f'Seq Scan on {table}' not in plan, f'{case}:\n{plan}'
