"""Plans of the stored core routes' reads (pending the wave run: PostgreSQL 18, the 100,000-face
library of ``_library_people_seed`` beside a 200,000-photo neighbour).

Each case explains the statement the repository module sends (read from the module, so a changed
query is the one planned), names the index it must use and requires that no large table is scanned in
full. The planner keeps its defaults. The duplicate groups of ``/query/duplicates`` are planned where the
reads are kept: the group page, its deep page and the members of a group in ``test_near_dup_keys``, the
photos of a page in ``test_core_library_plans``.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING, Any

import pytest
from _app_plan import APP_ROLE, as_app
from _people_handle import PEOPLE_SEED, people_from_handle
from _site_plan import connect, plan_of
from fixtures.seed_cache import Seed, seed_handle

from src.db.repos import core_people_reads as reads, core_reads, gallery_state as gs
from src.db.repos.person_faces import OWNING


if TYPE_CHECKING:
    import psycopg


pytestmark = pytest.mark.db


def _psycopg(statement: Any) -> str:
    return re.sub(r'(?<!:):(\w+)', r'%(\1)s', str(statement))


# (case, index alternatives, large tables never scanned in full, statement)
CASES: tuple[tuple[str, str, tuple[str, ...], str], ...] = (
    (
        'faces of the persons of a page',
        'ix_face_state_person_entity_key',
        ('face_state',),
        _psycopg(reads.face_counts_statement()),
    ),
    (
        'the faces of one person',
        'ix_face_state_person_entity_key',
        ('face_state', 'faces', 'photos'),
        _psycopg(reads.person_faces_statement()),
    ),
    (
        'persons with a photo',
        'ix_entity_state_list',
        ('entity_state',),
        _psycopg(reads._PERSONS_WITH_PHOTOS),
    ),
    (
        'faces of the hits of a face search',
        'pk_faces|faces_pkey',
        ('faces', 'face_state', 'entity_state'),
        _psycopg(core_reads.FACES_SQL),
    ),
    (
        'last grouping job',
        'ix_jobs_project_recent',
        ('jobs',),
        _psycopg(reads._LAST_GROUPING),
    ),
)  # fmt: skip


def _extras(conn: psycopg.Connection, handle: dict[str, Any]) -> dict[str, Any]:
    people = people_from_handle(handle)
    conn.execute(_psycopg(gs._RECOUNT_ALL), {'p': people.project, 'states': list(OWNING)})
    conn.execute('ANALYZE entity_state')
    conn.execute('VACUUM (ANALYZE) faces')
    return handle


PG_SEED = Seed(_extras, defer_foreign_keys=('entity_state',), on=PEOPLE_SEED)


@pytest.fixture(scope='module')
def planner(pg):
    assert pg.settings.user('app') == APP_ROLE
    people = people_from_handle(seed_handle(pg, PG_SEED))
    project = people.project
    with connect(pg) as conn:
        yield (
            conn,
            {
                'p': project,
                'k': people.person_keys[0],
                'ks': people.person_keys[:100],
                'states': list(OWNING),
                'limit': 1000,
                'hidden': people.person_keys[:5],
                'project': project,
                'keys': people.face_keys[:100],
                'group_kind': 'library_people_group',
                'assign_kind': 'library_people_assign',
            },
        )


@pytest.mark.parametrize(('case', 'index', 'tables', 'statement'), CASES, ids=[c[0] for c in CASES])
def test_each_core_people_statement_uses_its_index_and_never_scans_its_table(
    planner, case: str, index: str, tables: tuple[str, ...], statement: str
) -> None:
    conn, params = planner
    plan = plan_of(conn, statement, params)
    assert any(i in plan for i in index.split('|')), f'{case}: none of {index} is used:\n{plan}'
    for table in tables:
        assert f'Seq Scan on {table}' not in plan, f'{case}:\n{plan}'


def test_a_face_of_a_merged_person_names_the_person_it_was_merged_into(planner) -> None:
    """``FACES_SQL`` follows a merge one step, read as the application; the merge is rolled back."""
    conn, params = planner
    faces = conn.execute(
        'SELECT DISTINCT ON (fs.person_entity_key) fs.face_key, fs.person_entity_key '
        'FROM face_state fs WHERE fs.project_id = %(p)s AND fs.person_entity_key IS NOT NULL '
        'ORDER BY fs.person_entity_key, fs.face_key LIMIT 2',
        params,
    ).fetchall()
    (merged_face, merged), (kept_face, kept) = faces
    want = conn.execute(
        'SELECT e.entity_id, s.name FROM entities e JOIN entity_state s USING (entity_key) '
        'WHERE e.entity_key = %(k)s',
        {'k': kept},
    ).fetchone()
    with conn.transaction(force_rollback=True):
        conn.execute(
            'UPDATE entity_state SET merged_into = %(into)s WHERE entity_key = %(k)s',
            {'into': kept, 'k': merged},
        )
        with as_app(conn, params['p']) as app:
            rows = app.execute(
                _psycopg(core_reads.FACES_SQL),
                {'project': params['p'], 'keys': [merged_face, kept_face]},
            ).fetchall()
    named = {r[0]: (r[5], r[6]) for r in rows}
    assert named[merged_face] == named[kept_face] == tuple(want)
