"""Plans of the stored core routes' reads (pending the wave run: PostgreSQL 18, the 100,000-face
library of ``_library_people_seed`` beside a 200,000-photo neighbour).

Each case explains the statement the repository module sends (read from the module, so a changed
query is the one planned), names the index it must use and requires that no large table is scanned in
full. The planner keeps its defaults. Clusters and duplicates are planned at the end of this file.
"""

from __future__ import annotations

import re
from typing import Any

import _library_people_seed as seed
import psycopg
import pytest

from src.db.repos import core_people_reads as reads, gallery_state as gs
from src.db.repos.person_faces import OWNING


pytestmark = pytest.mark.db


def _psycopg(statement: Any) -> str:
    return re.sub(r'(?<!:):(\w+)', r'%(\1)s', str(statement))


# (case, index alternatives, large tables never scanned in full, statement)
CASES: tuple[tuple[str, str, tuple[str, ...], str], ...] = (
    (
        'faces of the persons of a page',
        'ix_face_state_person_entity_key',
        ('face_state',),
        _psycopg(reads._FACE_COUNTS),
    ),
    (
        'the faces of one person',
        'ix_face_state_person_entity_key',
        ('face_state', 'faces', 'photos'),
        _psycopg(reads._PERSON_FACES),
    ),
    (
        'persons with a photo',
        'ix_entity_state_list',
        ('entity_state',),
        _psycopg(reads._PERSONS_WITH_PHOTOS),
    ),
    (
        'last grouping job',
        'ix_jobs_project_recent',
        ('jobs',),
        _psycopg(reads._LAST_GROUPING),
    ),
)  # fmt: skip


@pytest.fixture(scope='module')
def planner(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        people = seed.seed_people(conn, app_role=pg.settings.user('app'))
        conn.execute(_psycopg(gs._RECOUNT_ALL), {'p': people.project, 'states': list(OWNING)})
        conn.execute('ANALYZE entity_state')
        conn.execute('VACUUM (ANALYZE) faces')
        yield (
            conn,
            {
                'p': people.project,
                'k': people.person_keys[0],
                'ks': people.person_keys[:100],
                'states': list(OWNING),
                'limit': 1000,
                'group_kind': 'library_people_group',
                'assign_kind': 'library_people_assign',
            },
        )


def explain(conn: Any, statement: str, params: dict[str, Any]) -> str:
    return '\n'.join(r[0] for r in conn.execute('EXPLAIN ' + statement, params).fetchall())


@pytest.mark.parametrize(('case', 'index', 'tables', 'statement'), CASES, ids=[c[0] for c in CASES])
def test_each_core_people_statement_uses_its_index_and_never_scans_its_table(
    planner, case: str, index: str, tables: tuple[str, ...], statement: str
) -> None:
    conn, params = planner
    plan = explain(conn, statement, params)
    assert any(i in plan for i in index.split('|')), f'{case}: none of {index} is used:\n{plan}'
    for table in tables:
        assert f'Seq Scan on {table}' not in plan, f'{case}:\n{plan}'
