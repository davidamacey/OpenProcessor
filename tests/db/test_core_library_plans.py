"""Plans of the reads the core routes added on the library tables (pending the wave run: PostgreSQL 18,
the 100,000-face library of ``_library_people_seed`` beside a 200,000-photo neighbour).

Each case takes the statement from the module that sends it (a recording session captures the SQL, so a
changed query is the one planned), names the index it must use and requires that no large table is read
in full. The face space search joins ``face_state``, ``faces``, ``photo_state`` and the face vector
table by key; the approximate (HNSW) index is gate B's and is not in this seed.
"""

from __future__ import annotations

import asyncio
import re
from typing import Any, cast

import _library_people_seed as seed
import psycopg
import pytest

from src.db.repos import vector_search
from src.domain.embedding_spaces import Target


pytestmark = pytest.mark.db

_VECTOR = '[' + ','.join(['0.1'] * seed.FACE_DIM) + ']'


class _Recorder:
    """A session that keeps the statement and its values and answers nothing."""

    def __init__(self) -> None:
        self.seen: list[tuple[str, dict[str, Any]]] = []

    async def execute(self, statement: Any, values: dict[str, Any] | None = None) -> Any:
        self.seen.append((str(statement), values or {}))
        return type('R', (), {'all': lambda _s: [], 'scalar_one': lambda _s: 0})()


def _sql(call: Any) -> tuple[str, dict[str, Any]]:
    recorder = _Recorder()
    asyncio.run(call(cast('Any', recorder)))
    sql, values = recorder.seen[-1]
    return re.sub(r'(?<!:):(\w+)', r'%(\1)s', sql), values


def _face_kwargs(table: str) -> dict[str, Any]:
    return {'target': Target.FACE, 'table': table, 'where': '', 'params': {}}


# (case, index alternatives, large tables never read in full, builder of the statement)
FACE_CASES: tuple[tuple[str, str, tuple[str, ...], Any], ...] = (
    (
        'face search count',
        'ix_face_state_project_id|pk_face_state',
        ('face_state', 'faces', 'photo_state'),
        lambda table: (
            lambda s, p: vector_search.count_filtered(s, p, cap=200_001, **_face_kwargs(table))
        ),
    ),
    (
        'face search unembedded count',
        'ix_face_state_project_id|pk_face_state',
        ('face_state', 'faces', 'photo_state'),
        lambda table: (
            lambda s, p: vector_search.count_unembedded(s, p, cap=10_000, **_face_kwargs(table))
        ),
    ),
    (
        'face search exact',
        'ix_face_state_project_id',
        ('face_state', 'faces', 'photo_state'),
        lambda table: (
            lambda s, p: vector_search.search_exact(
                s, p, vector=_VECTOR, excluded_key=None, limit=10, **_face_kwargs(table)
            )
        ),
    ),
)


@pytest.fixture(scope='module')
def planner(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        people = seed.seed_people(conn, app_role=pg.settings.user('app'))
        conn.execute(
            'INSERT INTO photo_state (photo_key, project_id, taken_local, revision, updated_at) '
            'SELECT photo_key, project_id, created_at, 1, now() FROM photos WHERE project_id = %s '
            'ON CONFLICT (photo_key) DO UPDATE SET taken_local = EXCLUDED.taken_local',
            (people.project,),
        )
        conn.execute('ANALYZE photo_state')
        yield conn, people


def explain(conn: Any, statement: str, params: dict[str, Any]) -> str:
    return '\n'.join(r[0] for r in conn.execute('EXPLAIN ' + statement, params).fetchall())


@pytest.mark.parametrize(
    ('case', 'index', 'tables', 'build'), FACE_CASES, ids=[c[0] for c in FACE_CASES]
)
def test_each_face_search_statement_uses_its_index_and_never_scans_a_large_table(
    planner, case: str, index: str, tables: tuple[str, ...], build: Any
) -> None:
    conn, people = planner
    sql, values = _sql(lambda session: build(people.face_table)(session, people.project))
    plan = explain(conn, sql, values)
    assert any(i in plan for i in index.split('|')), f'{case}: none of {index} is used:\n{plan}'
    for table in tables:
        assert f'Seq Scan on {table}' not in plan, f'{case}:\n{plan}'
