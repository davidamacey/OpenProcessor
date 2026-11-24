"""Plans of the reads the core routes added on the library tables (pending the wave run: PostgreSQL 18,
the 100,000-face library of ``_library_people_seed`` beside a 200,000-photo neighbour).

Each case takes the statement from the module that sends it (a recording session captures the SQL, so a
changed query is the one planned), names the index it must use and requires that no large table is read
in full. The face space search joins ``face_state``, ``faces``, ``photo_state`` and the face vector
table by key; the fixture adds the face table's HNSW index (the product's ``vector_ddl`` builds it with
the engine, not with the table) so the approximate read is planned too. The core reads of ``/query``
and ``/search/ocr`` run over the same library with a search copy and one text line per photo.
"""

from __future__ import annotations

import asyncio
import re
import uuid
from typing import Any, cast

import _library_people_seed as seed
import psycopg
import pytest
from _research_seed import make_project

from src.db.repos import core_reads, project_sizes, vector_search
from src.domain.embedding_spaces import Target


pytestmark = pytest.mark.db

OTHER_ROWS = 2_000_000
_VECTOR = '[' + ','.join(['0.1'] * seed.FACE_DIM) + ']'


class _Recorder:
    """A session that keeps the statement and its values and answers nothing."""

    def __init__(self) -> None:
        self.seen: list[tuple[str, dict[str, Any]]] = []

    async def execute(self, statement: Any, values: dict[str, Any] | None = None) -> Any:
        self.seen.append((str(statement), values or {}))
        return type(
            'R', (), {'all': lambda _s: [], 'scalar_one': lambda _s: 0, 'one': lambda _s: (0, 0)}
        )()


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
        'face search indexed (HNSW)',
        'ix_face_plan_hnsw',
        ('face_state', 'faces', 'photo_state'),
        lambda table: (
            lambda s, p: vector_search.search_indexed(
                s, p, vector=_VECTOR, excluded_key=None, limit=10, **_face_kwargs(table)
            )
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


def _text_world(conn: Any, people: Any) -> None:
    """A search copy and one whole-photo text line for every photo of the library (a thousand
    different words), and a client identifier on one photo in ten."""
    conn.execute(
        'INSERT INTO photo_search (photo_key, project_id, doc) SELECT photo_key, project_id, '
        "to_tsvector('simple', 'word' || (photo_key %% 1000) || ' sign') FROM photos "
        'WHERE project_id = %s ON CONFLICT (photo_key) DO NOTHING',
        (people.project,),
    )
    conn.execute(
        'INSERT INTO text_lines (project_id, photo_key, analyser_id, seq, text, box_norm) '
        "SELECT project_id, photo_key, %s, 0, 'word' || (photo_key %% 1000) || ' sign', "
        "'{0.1,0.1,0.2,0.2}' FROM photos WHERE project_id = %s",
        (people.analysers['detector'], people.project),
    )
    conn.execute(
        "UPDATE photos SET source_identifier = 'client-' || photo_key WHERE project_id = %s "
        'AND photo_key %% 10 = 0',
        (people.project,),
    )
    conn.execute('ANALYZE photo_search')
    conn.execute('ANALYZE text_lines')
    conn.execute('ANALYZE photos')


# (table, table of the keys it follows, key column, column list, values after the key)
_OTHER_STATES = (
    (
        'photo_state',
        'photos',
        'photo_key',
        '(photo_key, project_id, revision, updated_at)',
        '%s, 1, now()',
    ),
    ('face_state', 'faces', 'face_key', '(face_key, project_id, person_state)', "%s, 'unassigned'"),
)


def _other_projects_world(conn: Any) -> None:
    """The state rows of a deployment's other projects: the library's 100,000 faces and photos are
    about 5% of ``face_state`` and ``photo_state`` tables of two million rows, as one project is a
    share of a deployment's tables. A project's keys are not the whole key range: half of the
    other rows are keyed before the library's, half after, so reading a table in key order
    cannot stop early at the library's rows. Written as the sizes world is, past the foreign keys
    (the rows name no face or photo), so only these two tables grow."""
    other = make_project(conn, f'others-{uuid.uuid4().hex[:8]}')
    half = OTHER_ROWS // 2
    conn.execute('SET session_replication_role = replica')
    try:
        for table, source, key, columns, values in _OTHER_STATES:
            for place in (f'(SELECT max({key}) FROM {source}) + n', '-n'):
                conn.execute(
                    f'INSERT INTO {table} {columns} '  # nosec B608  fixed names
                    f'SELECT {place}, {values} FROM generate_series(1, %s) n',
                    (other, half),
                )
    finally:
        conn.execute('RESET session_replication_role')
    conn.execute('ANALYZE photo_state')
    conn.execute('ANALYZE face_state')


def _sizes_world(conn: Any) -> None:
    """The kept sizes of a deployment of 400 more projects (three counted tables, sixteen slot rows
    each), so the counter table is no longer a handful of rows."""
    conn.execute(
        "INSERT INTO project_slugs (slug) SELECT 'sz-' || n FROM generate_series(1, 400) n"
    )
    conn.execute(
        'INSERT INTO projects (id, slug, display_name, status, storage_prefix, model_prefix, '
        "mlflow_experiment, created_by) SELECT gen_random_uuid(), 'sz-' || n, 'sz-' || n, 'active', "
        "'projects/sz-' || n, 'sz-' || n || '__', 'sz-' || n, 'test' FROM generate_series(1, 400) n"
    )
    conn.execute(
        'INSERT INTO project_data_sizes (project_id, kind, slot, bytes, rows) '
        "SELECT p.id, k.kind, s.slot, 1000, 10 FROM projects p, (VALUES ('items'), ('text_lines'), "
        "('v1_f_sizes')) k(kind), generate_series(0, 15) s(slot) WHERE p.slug LIKE 'sz-%%'"
    )
    conn.execute('ANALYZE project_data_sizes')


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
        _other_projects_world(conn)
        conn.execute(
            f'CREATE INDEX ix_face_plan_hnsw ON {people.face_table} '
            'USING hnsw (embedding halfvec_cosine_ops)'
        )
        conn.execute(f'ANALYZE {people.face_table}')
        _text_world(conn, people)
        _sizes_world(conn)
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


def _prepared(statement: Any, values: dict[str, Any]) -> tuple[str, dict[str, Any]]:
    return re.sub(r'(?<!:):(\w+)', r'%(\1)s', str(statement)), values


def _core_cases(people: Any) -> list[tuple[str, str, tuple[str, ...], str, dict[str, Any]]]:
    project, photo, face = people.project, people.photo_keys[0], people.face_keys[0]
    word = {'project': project, 'ocr_query': 'word7:*', 'min_score': 0.0}
    return [
        (
            'image id to photo key',
            'ix_photos_source_identifier|uq_photos_image_id',
            ('photos',),
            str(core_reads.PHOTO_KEY_SQL),
            {'project': project, 'wire': 'client-10', 'content': uuid.uuid4()},
        ),
        (
            'photos by keys',
            'ix_photos_project_photo|pk_photos',
            ('photos',),
            str(core_reads.PHOTOS_SQL),
            {'project': project, 'keys': [photo]},
        ),
        (
            'faces by keys',
            'pk_faces|faces_pkey',
            ('faces',),
            str(core_reads.FACES_SQL),
            {'project': project, 'keys': [face]},
        ),
        (
            'counts of one photo',
            'ix_faces_photo_key',
            ('faces', 'text_lines', 'items'),
            str(core_reads.IMAGE_COUNTS_SQL),
            {'photo': photo},
        ),
        (
            'library totals',
            'ix_face_state_project_id',
            ('face_state', 'faces'),
            str(core_reads.STATS_SQL),
            {'project': project},
        ),
        (
            'kept sizes of the stats kinds',
            'pk_project_data_sizes',
            ('project_data_sizes',),
            str(project_sizes.SUMS_SQL),
            {'project': project, 'kinds': ['items', 'text_lines', 'v1_f_sizes']},
        ),
        (
            'kept kinds of a project',
            'pk_project_data_sizes',
            ('project_data_sizes',),
            str(project_sizes.KINDS_SQL),
            {'project': project},
        ),
        (
            'word search ranking',
            'ix_photo_search_doc',
            ('photo_search',),
            core_reads._ocr_hits_sql(False, ()),
            {**word, 'limit': 100},
        ),
        (
            'word search total',
            'ix_photo_search_doc',
            ('photo_search',),
            core_reads._ocr_total_sql(False, ()),
            {**word, 'cap': 10_100},
        ),
        (
            'word search best lines of a page',
            'ix_text_lines_photo_key',
            ('text_lines',),
            core_reads._ocr_lines_sql(False),
            {'project': project, 'ocr_query': 'word7:*', 'keys': [photo]},
        ),
    ]


CORE_CASE_IDS = [
    'image id to photo key',
    'photos by keys',
    'faces by keys',
    'counts of one photo',
    'library totals',
    'kept sizes of the stats kinds',
    'kept kinds of a project',
    'word search ranking',
    'word search total',
    'word search best lines of a page',
]


@pytest.mark.parametrize('case', CORE_CASE_IDS)
def test_each_core_read_uses_its_index_and_never_scans_a_large_table(planner, case: str) -> None:
    conn, people = planner
    name, index, tables, statement, values = next(c for c in _core_cases(people) if c[0] == case)
    sql, bound = _prepared(statement, values)
    plan = explain(conn, sql, bound)
    assert any(i in plan for i in index.split('|')), f'{name}: none of {index} is used:\n{plan}'
    for table in tables:
        assert f'Seq Scan on {table}' not in plan, f'{name}:\n{plan}'


def test_the_reconcile_recount_reads_a_range_of_the_key_and_the_key_span_two_index_probes(
    planner,
) -> None:
    """The reconcile job's reads of a shared table: a window of the primary key (the project filter is
    applied to the rows of the range) and the smallest and largest key."""
    conn, people = planner
    for case, call, index in (
        (
            'recount window',
            lambda s, p: project_sizes.recount_window(s, p, 'text_lines', low=100, high=50_100),
            'pk_text_lines|text_lines_pkey',
        ),
        (
            'key span',
            lambda s, _p: project_sizes.key_span(s, 'text_lines'),
            'pk_text_lines|text_lines_pkey',
        ),
    ):
        sql, values = _sql(lambda session, call=call: call(session, people.project))
        plan = explain(conn, sql, values)
        assert any(i in plan for i in index.split('|')), f'{case}: none of {index} is used:\n{plan}'
        assert 'Seq Scan on text_lines' not in plan, f'{case}:\n{plan}'
