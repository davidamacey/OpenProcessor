"""Plans of lane L-C4a's reads of one memory for its timeline (pending the wave run: needs PostgreSQL 18
and about 100,000 photos).

Each statement is the repository module's own constant (``memory_timeline_reads``), planned for one
memory of a library that holds 200 memories of about 500 photos each (100,000 ``membership_state``
rows, their member details and chapters) beside a neighbour's rows, the planner at its defaults. Each
reads by its key or its wire id, never scans a large table sequentially and is also run, so the seeded
memory answers.
"""

from __future__ import annotations

import re
import uuid
from typing import Any

import _library_photos_seed as seed
import _library_seed as base
import psycopg
import pytest
from _app_plan import app_explain
from _storage_seed import analyser
from fixtures.seed_cache import Seed, seed_handle

from src.db.repos import memory_timeline_reads as reads


pytestmark = pytest.mark.db

MEMORIES = 200
LIMIT = 500
TABLES = (
    'entities',
    'entity_state',
    'memory_details',
    'memory_timelines',
    'membership_state',
    'memory_member_details',
    'memory_chapters',
    'photos',
    'photo_state',
)
CASES: tuple[tuple[str, str], ...] = (
    ('MEMORY_SQL', 'entities'),
    ('STORED_SQL', 'memory_timelines'),
    ('REVISION_SQL', 'memory_timelines'),
    ('MEMBERS_SQL', 'membership_state'),
)


def _psycopg(statement: Any) -> str:
    return re.sub(r'(?<!:):(\w+)', r'%(\1)s', str(statement))


def _seed_memories(conn: Any, project: Any) -> None:
    gen = analyser(conn, 'memories', 'plan', '1')
    with base.unchecked_loading(conn):
        conn.execute(
            "INSERT INTO entities (project_id, kind, analyser_id) SELECT %s, 'memory', %s "
            'FROM generate_series(1, %s)',
            (project, gen, MEMORIES),
        )
        memory = "FROM entities e WHERE e.project_id = %s AND e.kind = 'memory'"
        conn.execute(
            'INSERT INTO entity_state (entity_key, project_id, kind, name, state, revision, '
            "updated_at) SELECT e.entity_key, e.project_id, 'memory', 'm' || e.entity_key, "
            f"'suggested', 1, now() {memory}",
            (project,),
        )
        conn.execute(
            'INSERT INTO memory_details (entity_key, project_id, kind, period_start, period_end, '
            'score, title_source, reasons, generator_version, analyser_id) SELECT e.entity_key, '
            "e.project_id, 'period', DATE '2026-01-01', DATE '2026-01-08', 1.0, 'template', '[]', "
            f"'plan', %s {memory}",
            (gen, project),
        )
        conn.execute(
            'INSERT INTO memory_chapters (entity_key, project_id, idx, title) SELECT e.entity_key, '
            "e.project_id, g, 'chapter ' || g FROM entities e, generate_series(0, 3) g "
            "WHERE e.project_id = %s AND e.kind = 'memory'",
            (project,),
        )
        conn.execute(
            'INSERT INTO memory_timelines (entity_key, project_id, timeline, revision) '
            f"SELECT e.entity_key, e.project_id, '{{}}'::jsonb, 1 {memory}",
            (project,),
        )
        conn.execute(
            'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, source) '
            "SELECT m.entity_key, p.project_id, 'photo', p.photo_key, 'machine' FROM photos p "
            'JOIN (SELECT e.entity_key, row_number() OVER (ORDER BY e.entity_key) - 1 AS n '
            f'{memory}) m ON p.photo_key %% {MEMORIES} = m.n WHERE p.project_id = %s',
            (project, project),
        )
        conn.execute(
            'INSERT INTO memory_member_details (entity_key, project_id, photo_key, chapter_idx, '
            'position, role, reasons) SELECT s.entity_key, s.project_id, s.subject_key, '
            "s.subject_key %% 4, s.subject_key, 'member', '[]' FROM membership_state s "
            "JOIN entities e ON e.entity_key = s.entity_key AND e.kind = 'memory' "
            "WHERE s.project_id = %s AND s.subject_kind = 'photo'",
            (project,),
        )
    base.vacuum(
        conn,
        'entities',
        'entity_state',
        'memory_details',
        'memory_timelines',
        'membership_state',
        'memory_member_details',
        'memory_chapters',
    )


def _seed(conn: psycopg.Connection) -> dict[str, str]:
    project = seed.seed_library_photos(conn)
    _seed_memories(conn, project)
    return {'project': str(project)}


PG_SEED = Seed(_seed)


@pytest.fixture(scope='module')
def planner(pg):
    handle = seed_handle(pg, PG_SEED)
    project = uuid.UUID(handle['project'])
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        chosen = conn.execute(
            "SELECT entity_key, entity_id FROM entities WHERE project_id = %s AND kind = 'memory' "
            'ORDER BY entity_key LIMIT 1 OFFSET 17',
            (project,),
        ).fetchone()
        assert chosen is not None
        entity, memory_id = chosen
        shown = [
            r[0]
            for r in conn.execute(
                'SELECT photo_key FROM photo_state WHERE project_id = %s ORDER BY photo_key LIMIT 50',
                (project,),
            ).fetchall()
        ]
        yield (
            conn,
            {
                'project': project,
                'entity': entity,
                'memory_id': memory_id,
                'limit': LIMIT,
                'keys': shown,
                'excluded_persons': [],
            },
        )


@pytest.mark.parametrize(('name', 'table'), CASES, ids=[c[0] for c in CASES])
def test_each_read_uses_an_index_and_never_scans_a_large_table(
    planner, name: str, table: str
) -> None:
    conn, params = planner
    plan = '\n'.join(
        r[0]
        for r in app_explain(conn, 'EXPLAIN ' + _psycopg(getattr(reads, name)), params).fetchall()
    )
    assert re.search(rf'Index (Only )?Scan using \S+ on {table}\b', plan), plan
    for scanned in TABLES:
        assert f'Seq Scan on {scanned}' not in plan, plan
        assert f'Parallel Seq Scan on {scanned}' not in plan, plan


def test_the_statements_answer_for_the_seeded_memory(planner) -> None:
    conn, params = planner
    memory = conn.execute(_psycopg(reads.MEMORY_SQL), params).fetchall()
    assert [r[0] for r in memory] == [params['entity']]
    assert conn.execute(_psycopg(reads.REVISION_SQL), params).fetchone() == (1,)
    assert len(conn.execute(_psycopg(reads.STORED_SQL), params).fetchall()) == 1
    members = conn.execute(_psycopg(reads.MEMBERS_SQL), params).fetchall()
    assert 400 <= len(members) <= LIMIT
    assert [m[2] for m in members] == sorted(m[2] for m in members)


def test_every_statement_of_the_module_has_a_case() -> None:
    constants = {n for n in dir(reads) if n.endswith('_SQL')}
    assert constants == {c[0] for c in CASES}
