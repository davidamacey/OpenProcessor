"""Plans of lane L-A3's library reads (pending the wave run: needs PostgreSQL 18 and 100,000 photos).

Every statement is the one the builder compiles (``query.build`` and the SQL builders of
``src/db/queries/library_filter``), never a copy: each case names the index its plan must use, and no
plan holds a sequential scan of ``photo_state``. The planner keeps its defaults (ruling 8). As in
``test_state_plans.py``: when ``OP_CH2_SEED_PROJECT`` names a project the plans are read against it;
otherwise ``_library_query_seed`` builds a library of 100,000 photos beside a neighbour's 200,000.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import os
import re
import uuid
from collections.abc import Callable
from typing import Any

import _library_query_seed as seed
import psycopg
import pytest
from _app_plan import app_explain
from _research_seed import make_profile, make_project
from fixtures.seed_cache import Seed, seed_handle

from src.db.queries.keyset import before_clause, before_segments
from src.db.queries.library_filter import (
    ORDERS,
    LibraryScope,
    capped_count_sql,
    exact_count_sql,
    facet_sql,
    row_sql,
    smart_album_page_sql,
)
from src.db.queries.library_filter.time import bucket_bounds_sql, grouped_buckets_sql
from src.db.repos import library_statistics
from src.domain.library_filter import LibraryFilterSpec, parse_bucket
from src.services.library import query, timeline
from src.services.library.tiles import TILES_SQL


pytestmark = pytest.mark.db

SEED_PROJECT = os.environ.get('OP_CH2_SEED_PROJECT', '')
MONTHS = 600
JUNE = dt.datetime.combine(dt.date(2022, 6, 14), dt.time(12))
Statement = tuple[str, dict[str, Any]]
Maker = Callable[[Any, int], Statement]  # (bound project, a photo key in the middle of its library)


def _psycopg(sql: str) -> str:
    """The text of a bound statement with psycopg placeholders."""
    return re.sub(r'(?<!:):(\w+)', r'%(\1)s', sql)


def _built(
    project: Any,
    order: str = 'taken',
    buckets: str | None = None,
    max_key: int | None = None,
    scope: LibraryScope | None = None,
    **f: Any,
) -> query.BuiltList:
    scope = scope or LibraryScope(project_id=project, location_policy='store')
    spec = query.ListSpec(
        LibraryFilterSpec(**f),
        order,
        None if buckets is None else (parse_bucket(buckets),),
        max_key,
    )
    return query.build(scope, spec)


def _page(
    order: str = 'taken', seg: Any = 'v', after: Any = None, limit: int = 201, **f: Any
) -> Maker:
    return lambda p, _mid: _built(p, order, **f).statement(seg, after, limit)


REACH = 25  # the most photos the viewer's neighbours read asks for each side
# A neighbours read asks for the photos before a row that exists: the key sits in the middle of the
# library, so the rows before it are many and a plan that walks the primary key cannot look cheap
# because the bound is past every key.
MID = object()


def _before(order: str, values: list[Any], read: int = 0) -> Maker:
    """The ``REACH`` photos before the row holding ``values``: the ``read``-th segment read."""

    def make(p: Any, mid: int) -> Statement:
        built = _built(p, order=order)
        _seg, keyset = before_segments(built.sort, [mid if v is MID else v for v in values])[read]
        sql = row_sql([*built.where, keyset.sql], built.sort, reverse=True, limit_param='reach')
        return sql, {**built.params, **keyset.params, 'reach': REACH}

    return make


def _position_added(p: Any, mid: int) -> Statement:
    built = _built(p, order='added')
    before = before_clause(built.sort, [mid])
    sql = capped_count_sql([*built.where, before.sql], cap_param='cap')
    return sql, {**built.params, **before.params, 'cap': 10_001}


def _locate(p: Any, _mid: int) -> Statement:
    built = _built(p, buckets='2022-06')
    before = before_clause(built.sort, [JUNE, 10**12])
    return exact_count_sql([*built.where, before.sql]), {**built.params, **before.params}


def _position(p: Any, mid: int) -> Statement:
    built = _built(p)
    before = before_clause(built.sort, [JUNE, mid])
    sql = capped_count_sql([*built.where, before.sql], cap_param='cap')
    return sql, {**built.params, **before.params, 'cap': 10_001}


def _count(p: Any, _mid: int) -> Statement:
    built = _built(p, favourite=True)
    return capped_count_sql(built.where, cap_param='cap'), {**built.params, 'cap': 10_001}


def _grouped(p: Any, _mid: int) -> Statement:
    built = _built(p, visibility='favourites')
    return grouped_buckets_sql(built.where, 'month'), dict(built.params)


def _bounds(p: Any, _mid: int) -> Statement:
    built = _built(p)
    starts = [
        dt.datetime.combine(dt.date(1980 + m // 12, m % 12 + 1, 1), dt.time())
        for m in range(MONTHS)
    ]
    return bucket_bounds_sql(built.where, 'month', starts_param='starts'), {
        **built.params,
        'starts': starts,
    }


def _event_count(p: Any, _mid: int) -> Statement:
    built = _built(p, event=(str(seed.EVENT_ID),))
    return capped_count_sql(built.where, cap_param='cap'), {**built.params, 'cap': 10_001}


def _expressions(**f: Any) -> Maker:
    """A page of the photos the ``eyes`` or ``smiling`` filter keeps, the scope serving expressions."""
    return lambda p, _mid: _built(
        p, scope=LibraryScope(project_id=p, location_policy='store', expressions_served=True), **f
    ).statement('v', None, 201)


def _hidden_low_quality(buckets: str | None) -> Maker:
    """The summary's grouped count while ``hide_low_quality`` is on: the default list (``timeline.defaulted``),
    whole or its ``undated`` bucket, counted as ``query.count`` does."""

    def make(p: Any, _mid: int) -> Statement:
        scope = LibraryScope(
            project_id=p, location_policy='store', blur_max=seed.BLUR_MAX, hide_low_quality=True
        )
        plain = timeline.defaulted(scope, LibraryFilterSpec())
        built = query.build(
            scope,
            query.ListSpec(plain, buckets=None if buckets is None else (parse_bucket(buckets),)),
        )
        sql = capped_count_sql(built.where, cap_param='cap', joins=built.joins)
        return sql, {**built.params, 'cap': 10_001}

    return make


class _NoRows:
    def __iter__(self) -> Any:
        return iter(())


class _Recorder:
    """The session ``shown_photos_per_month`` runs on here: it keeps what the function sends."""

    def __init__(self) -> None:
        self.sent: list[Statement] = []

    async def execute(self, statement: Any, params: dict[str, Any]) -> _NoRows:
        self.sent.append((str(statement), dict(params)))
        return _NoRows()


def _summary(p: Any, _mid: int) -> Statement:
    """The month tallies of ``sum_timeline_now`` as the repository reads them (the statistics and the
    ``library.changed`` revision), never a copy of its text."""
    session = _Recorder()
    asyncio.run(library_statistics.shown_photos_per_month(session, p))  # type: ignore[arg-type]
    assert len(session.sent) == 1, session.sent
    return session.sent[0]


# the rules of a page of smart albums: a favourite one, a summer, a keyword with no photo
SMART_RULES = (
    {'match': 'all', 'rules': [{'field': 'favourite', 'op': 'is', 'value': True}]},
    {'match': 'all', 'rules': [{'field': 'taken_at', 'op': 'between', 'value': ['2022-06-01', '2022-08-31']}]},
    {'match': 'any', 'rules': [{'field': 'keyword', 'op': 'contains_any', 'value': ['nowhere']}]},
)  # fmt: skip


def _smart_page(p: Any, _mid: int) -> Statement:
    scope = LibraryScope(project_id=p, location_policy='store')
    branches, params = [], {'cap': 10_001}
    for i, rule in enumerate(SMART_RULES):
        spec = query.ListSpec(LibraryFilterSpec(), rule=rule)
        built = query.build(scope, spec, prefix=f'sa{i}p')
        branches.append(built.where)
        params.update(built.params)
    return smart_album_page_sql(branches, ORDERS['taken'].sort, cap_param='cap'), params


def _facet(name: str) -> Maker:
    """A facet over the favourites (the grouped path's list: a facet reads every photo it counts)."""

    def make(p: Any, _mid: int) -> Statement:
        built = _built(p, visibility='favourites')
        return facet_sql(name, built.where, limit_param='lim'), {**built.params, 'lim': 20}

    return make


def _tiles(keys: list[int]) -> Maker:
    return lambda p, _mid: (TILES_SQL, {'keys': keys, 'project': p})


# (case, index the plan must use (``a|b``: either), statement of the bound project)
CASES: tuple[tuple[str, str, Maker], ...] = (
    ('taken page', 'ix_photo_state_taken', _page()),
    ('taken page after a cursor', 'ix_photo_state_taken', _page(after=[JUNE, 10**12])),
    ('undated segment', 'ix_photo_state_taken', _page(seg='n')),
    ('one month', 'ix_photo_state_taken', _page(buckets='2022-06')),
    ('favourites', 'ix_photo_state_favourite', _page(visibility='favourites')),
    ('hidden', 'ix_photo_state_hidden_archived', _page(visibility='hidden')),
    ('archived', 'ix_photo_state_hidden_archived', _page(visibility='archived')),
    ('added', 'ix_photo_state_added', _page(order='added')),
    ('trashed', 'ix_photo_state_trashed', _page(order='trashed', visibility='trash')),
    ('selection walk', 'ix_photo_state_taken', _page(limit=1001, max_key=10**12)),
    ('photos before a dated one', 'ix_photo_state_taken', _before('taken', [JUNE, MID])),
    ('photos before an undated one', 'ix_photo_state_taken', _before('taken', [None, MID])),
    ('dated photos before an undated one', 'ix_photo_state_taken', _before('taken', [None, MID], 1)),
    ('photos after, one window', 'ix_photo_state_taken', _page(after=[JUNE, 10**12], limit=REACH)),
    ('locate in a month', 'ix_photo_state_taken', _locate),
    ('neighbor position', 'ix_photo_state_taken', _position),
    ('photos before, added order', 'ix_photo_state_added', _before('added', [MID])),
    ('photos after, added order, one window', 'ix_photo_state_added', _page(order='added', after=[10**12], limit=REACH)),
    ('neighbor position, added order', 'ix_photo_state_added', _position_added),
    ('favorite count', 'ix_photo_state_favourite', _count),
    ('grouped buckets', 'ix_photo_state_favourite', _grouped),
    ('bucket bounds at 600 months', 'ix_photo_state_taken', _bounds),
    ('summary buckets', 'sum_timeline', _summary),
    ('photos of one event', 'ix_photo_state_taken', _page(event=(str(seed.EVENT_ID),))),
    ('count of one event', 'ix_membership_state_weight', _event_count),
    ('eyes closed page', 'ix_photo_face_traits_closed', _expressions(eyes='closed')),
    ('eyes open page', 'ix_photo_face_traits_open|ix_photo_state_taken', _expressions(eyes='open')),
    ('smiling page', 'ix_photo_face_traits_smiling', _expressions(smiling=True)),
    ('count with low quality hidden', 'ix_photo_state_added', _hidden_low_quality(None)),
    ('undated count with low quality hidden', 'ix_photo_state_taken', _hidden_low_quality('undated')),
    ('smart album page counts and covers', 'ix_photo_state_taken', _smart_page),
    ('year facet', 'ix_photo_state_favourite', _facet('year')),
    # a facet whose rows are few (classes, keywords) may be read from its own side, each photo
    # then by its key (``pk_photo_state``, or ``ix_photo_state_added`` on project and key, the same
    # one-row probe): either way photo_state is never scanned
    ('class facet', 'ix_photo_state_favourite|pk_photo_state|ix_photo_state_added', _facet('class_name')),
    ('camera facet', 'ix_photo_state_favourite', _facet('camera_model')),
    ('lens facet', 'ix_photo_state_favourite', _facet('lens_model')),
    ('keyword facet', 'ix_photo_state_favourite|pk_photo_state', _facet('keyword')),
)  # fmt: skip


def _seed(conn: psycopg.Connection) -> dict[str, Any]:
    project = seed.seed_library_query(conn)
    seed.events_and_sharpness(conn, project)
    seed.face_traits(conn, project)
    return {'project': str(project), 'keys': _first_keys(conn, project)}


def _first_keys(conn: psycopg.Connection, project: Any) -> list[int]:
    return [
        r[0]
        for r in conn.execute(
            'SELECT photo_key FROM photo_state WHERE project_id = %s ORDER BY photo_key LIMIT 500',
            (project,),
        )
    ]


PG_SEED = Seed(_seed)


@pytest.fixture(scope='module')
def planner(pg):
    """``(connection, project, photo keys)``: the harness project of the gate, or a library of our own."""
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        if SEED_PROJECT:
            row = conn.execute(
                'SELECT id FROM projects WHERE slug = %s', (SEED_PROJECT,)
            ).fetchone()
            assert row, f'OP_CH2_SEED_PROJECT names no project: {SEED_PROJECT}'
            yield conn, row[0], _first_keys(conn, row[0])
            return
        handle = seed_handle(pg, PG_SEED)
        project = uuid.UUID(handle['project'])
        yield conn, project, handle['keys']


def explain(conn: Any, statement: Statement) -> str:
    sql, params = statement
    plan = app_explain(conn, 'EXPLAIN ' + _psycopg(sql), params)
    return '\n'.join(r[0] for r in plan.fetchall())


def _middle_key(conn: Any, project: Any) -> int:
    """The photo key halfway through the project's photos."""
    row = conn.execute(
        'SELECT photo_key FROM photo_state WHERE project_id = %s ORDER BY photo_key '
        'OFFSET (SELECT count(*) / 2 FROM photo_state WHERE project_id = %s) LIMIT 1',
        (project, project),
    ).fetchone()
    assert row, 'the project holds no photo'
    return int(row[0])


@pytest.mark.parametrize(('case', 'index', 'make'), CASES, ids=[c[0] for c in CASES])
def test_each_builder_statement_uses_its_index(planner, case: str, index: str, make: Any) -> None:
    conn, project, _keys = planner
    plan = explain(conn, make(project, _middle_key(conn, project)))
    assert any(name in plan for name in index.split('|')), f'{case}: {index} is not used:\n{plan}'
    assert 'Seq Scan on photo_state' not in plan, plan


def test_a13_the_locked_list_walks_its_partial_index_in_the_timeline_order(planner) -> None:
    """The folder's list (statement A13 of chapter 13): ``ix_photo_state_locked`` serves ``locked AND
    trashed_at IS NULL`` in the order of the timeline, with no sort and no scan of ``photo_state``. A few
    hundred photos are locked for the plan and put back after (the planner reads real statistics)."""
    conn, project, _keys = planner
    marked = conn.execute(
        'UPDATE photo_state SET locked = true, hidden = true WHERE project_id = %s AND NOT hidden '
        'AND trashed_at IS NULL AND photo_key %% 250 = 0 RETURNING photo_key',
        (project,),
    ).fetchall()
    try:
        conn.execute('ANALYZE photo_state')
        plan = explain(conn, _page(visibility='locked')(project, 0))
    finally:
        conn.execute(
            'UPDATE photo_state SET locked = false, hidden = false WHERE photo_key = ANY(%s)',
            ([r[0] for r in marked],),
        )
        conn.execute('ANALYZE photo_state')
    assert marked, 'the seed holds no photo to lock'
    assert 'ix_photo_state_locked' in plan, plan
    assert 'Seq Scan on photo_state' not in plan, plan
    assert not re.search(r'(?<!Incremental )Sort  ', plan), plan


def test_the_trash_order_walks_its_index_with_no_full_sort(planner) -> None:
    conn, project, _keys = planner
    plan = explain(conn, _page(order='trashed', visibility='trash')(project, 0))
    assert 'ix_photo_state_trashed' in plan, plan
    assert not re.search(r'(?<!Incremental )Sort  ', plan), plan


def test_a_page_of_tiles_reads_photo_state_by_its_key(planner) -> None:
    conn, project, keys = planner
    plan = explain(conn, _tiles(keys)(project, 0))
    assert 'pk_photo_state' in plan, plan
    assert 'Seq Scan on photo_state' not in plan, plan
    # the hover preview of a video: its copy by the photo's own key, never a scan of the copies
    assert 'uq_video_playables_photo_mode' in plan, plan
    assert 'Seq Scan on video_playables' not in plan, plan


_RUN = (
    'INSERT INTO near_dup_runs (project_id, level, mode, status, params, space, algorithm_version, '
    'profile_config_id, profile_revision, finished_at) VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, '
    "CASE WHEN %s = 'building' THEN NULL ELSE now() END) RETURNING id"
)


def _stack_world(conn: Any, project: Any, keys: list[int]) -> None:
    """The current image run of ``project``, twenty superseded ones and another project's current
    run, each holding every key as a dedup member: a walk of the runs of the index shows."""
    other = make_project(conn, 'tiles-other')
    runs = [(project, 'current')] + [(project, 'superseded')] * 20 + [(other, 'current')]
    profiles = {p: make_profile(conn, p, 'near_dup_profile') for p in (project, other)}
    for owner, status in runs:
        run = conn.execute(
            _RUN,
            (
                owner,
                'image',
                'full',
                status,
                '{}',
                'pe@abc:pe_embedding',
                'nd-1',
                *profiles[owner],
                status,
            ),
        ).fetchone()[0]
        group = conn.execute(
            'INSERT INTO near_dup_groups (run_id, purpose, lineage_id, representative_id, '
            "member_count, min_edge_cosine, min_cosine_to_rep) VALUES (%s, 'dedup', gen_random_uuid(), "
            '%s, %s, 1, 1) RETURNING id',
            (run, keys[0], len(keys)),
        ).fetchone()[0]
        conn.execute(
            'INSERT INTO near_dup_members (run_id, purpose, member_id, group_id, is_representative, '
            "cosine_to_rep) SELECT %s, 'dedup', k, %s, k = %s, 1 FROM unnest(%s::bigint[]) k",
            (run, group, keys[0], keys),
        )
    conn.execute('ANALYZE near_dup_runs, near_dup_groups, near_dup_members')


def test_a_tile_finds_its_stack_by_the_run_of_the_index(planner) -> None:
    """The stack lookup is an index condition on ``run_id`` of ``near_dup_members``: a qual the planner
    holds leaky (a subquery) cannot be one under row-level security, and the index is then walked for
    every run of every project, once per tile."""
    conn, project, keys = planner
    _stack_world(conn, project, keys)
    plan = explain(conn, _tiles(keys)(project, 0))
    members = [line for line in plan.splitlines() if 'near_dup_members' in line]
    assert members, plan
    index_cond = [line for line in plan.splitlines() if 'Index Cond' in line and 'run_id' in line]
    assert index_cond, plan
