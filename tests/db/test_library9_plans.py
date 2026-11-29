"""Plans of chapter 9's library statements (pending the wave run: needs PostgreSQL 18).

Two frames share this file. Statements that read an index of revision 0031 use the ``planner`` frame: a
project beside a neighbour that holds as many rows, each table loaded by a function registered with
``@seeded`` (one ``generate_series`` statement per table, with the foreign-key triggers off, the rows
consistent), every table analysed, the planner on its defaults. A lane that adds such a statement appends a
loader for the rows it needs and one test function that explains the statement and asserts the index it names
and no sequential scan of its table; it edits nothing above its own lines. Statement PP1 (lane L-PP), the
pinned people first, is B9's.

Statements the library query builder compiles use the ``library_planner`` frame: each is the one the builder
compiles (``query.build``), never a copy. When ``OP_CH2_SEED_PROJECT`` names a project the plans are read
against it (the gate fills it with 500,000 photos); otherwise ``_library_query_seed`` builds a library of
100,000.

Every plan runs as the application role (``_app_plan.app_explain``: under row-level security, as the product
runs a statement).


Statement PP1 (lane L-PP), the pinned people first, is B9's. Statements J1 (lane L-JB): the claim and the
reaper's rules c and d with the held-queue test, the status counts of the queues page, the stage's open
ledger rows and the narrowed retention delete.


Statement PP1 (lane L-PP), the pinned people first, is planned twice: its shape on the frame's 30,000 people (B9),
and the statement the people list sends (``reads.pinned_people_statement``) on the library of ``seed_people``.
"""

from __future__ import annotations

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
from _library_people_seed import seed_people
from _plan_seed import analyse
from _research_seed import make_project
from _storage_seed import analyser

from src.db.queries.library_filter import LibraryScope
from src.db.repos import (
    jobs,
    jobs_reaper,
    library_people_reads as reads,
    library_stage_runs,
    queue_controls,
)
from src.domain.library_filter import LibraryFilterSpec
from src.services.library import query


pytestmark = pytest.mark.db

SEED_PROJECT = os.environ.get('OP_CH2_SEED_PROJECT', '')
PERSONS = 30_000
PINNED_EVERY = 300
"""One person in 300 is pinned: a library pins a handful of people, not a tenth of them."""
SEEDED: list[tuple[str, Callable[[Any, uuid.UUID, int], None]]] = []
"""``(table, loader)``: ``loader(conn, project, base)`` writes the project's rows, keys above ``base``."""


def seeded(table: str) -> Callable[[Callable[[Any, uuid.UUID, int], None]], Callable[..., None]]:
    def register(loader: Callable[[Any, uuid.UUID, int], None]) -> Callable[..., None]:
        SEEDED.append((table, loader))
        return loader

    return register


def explain(conn: Any, statement: str, params: dict[str, Any], *, project: uuid.UUID) -> str:
    rows = app_explain(conn, 'EXPLAIN ' + statement, params, project=project)
    return '\n'.join(r[0] for r in rows.fetchall())


def assert_plan(conn: Any, params: dict[str, Any], statement: str, table: str, index: str) -> None:
    found = explain(conn, statement, params, project=params['p'])
    assert index in found, f'{index} is not used:\n{found}'
    assert f'Seq Scan on {table}' not in found, found
    assert f'Parallel Seq Scan on {table}' not in found, found


@seeded('person_details')
def _persons(conn: Any, project: uuid.UUID, base: int) -> None:
    """30,000 people with a birth date; one in 300 is pinned, the pin times spread over a year."""
    conn.execute(
        'INSERT INTO person_details (entity_key, project_id, birth_month, birth_day, pinned_at) '
        'SELECT %(base)s + g, %(p)s, 1 + mod(g, 12), 1 + mod(g, 28), '
        "CASE WHEN mod(g, %(every)s) = 0 THEN now() - g * interval '17 minutes' END "
        'FROM generate_series(1, %(n)s) g',
        {'p': project, 'base': base, 'n': PERSONS, 'every': PINNED_EVERY},
    )


STATS_PHOTOS = 20_000
"""Photos of the library the statistics read; the neighbour holds nine times as many (a library is a small part of the table)."""


@seeded('photos')
def _photos(conn: Any, project: uuid.UUID, base: int) -> None:
    """Photos two hours apart (a library spans years, so the last 365 days are a small part), uploaded and on folders."""
    n = STATS_PHOTOS if base == 0 else 9 * STATS_PHOTOS
    conn.execute(
        'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, height, frame, '
        "decode_route, source, created_at) SELECT %(p)s, gen_random_uuid(), decode(repeat('00', 16), 'hex'), "
        "CASE WHEN g %% 2 = 0 THEN 'store/projects/1/originals/' || g ELSE 'source_root/k/' || g END, 10, 640, 480, "
        "1, 'gpu', 'test', now() - (%(n)s - g) * interval '2 hours' FROM generate_series(1, %(n)s) g",
        {'p': project, 'n': n},
    )


@seeded('photo_files')
def _photo_files(conn: Any, project: uuid.UUID, base: int) -> None:
    n = STATS_PHOTOS if base == 0 else 9 * STATS_PHOTOS
    conn.execute(
        'INSERT INTO photo_files (photo_key, project_id, role, storage_key, size_bytes) '
        "SELECT %(base)s + g, %(p)s, CASE WHEN g %% 2 = 0 THEN 'motion' ELSE 'raw' END, 'x/' || g, 1 "
        'FROM generate_series(1, %(n)s / 10) g',
        {'p': project, 'base': base, 'n': n},
    )


@seeded('library_videos')
def _videos(conn: Any, project: uuid.UUID, base: int) -> None:
    n = 2_000 if base == 0 else 18_000
    conn.execute(
        'INSERT INTO library_videos (project_id, content_key, path, size_bytes, trashed_at) '
        "SELECT %(p)s, %(base)s || '-' || g, 'v' || g || '.mp4', 1000 + g, CASE WHEN g %% 20 = 0 THEN now() END "
        'FROM generate_series(1, %(n)s) g',
        {'p': project, 'base': base, 'n': n},
    )


@seeded('library_statistics')
def _statistics(conn: Any, project: uuid.UUID, base: int) -> None:
    conn.execute(
        "INSERT INTO library_statistics (project_id, body) VALUES (%(p)s, '{}'::jsonb)",
        {'p': project},
    )


@pytest.fixture(scope='module')
def planner(pg):
    """``(connection, params)``: a project beside a neighbour that holds as many rows."""
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = make_project(conn, f'l9-{uuid.uuid4().hex[:8]}')
        other = make_project(conn, f'l9-{uuid.uuid4().hex[:8]}')
        conn.execute('SET session_replication_role = replica')
        for _table, loader in SEEDED:
            loader(conn, project, 0)
            loader(conn, other, 1_000_000)
        conn.execute('RESET session_replication_role')
        analyse(conn, *sorted({table for table, _ in SEEDED}))
        yield conn, {'p': project}


PINNED_PEOPLE = (
    'SELECT d.entity_key, d.pinned_at FROM person_details d '
    'WHERE d.project_id = %(p)s AND d.pinned_at IS NOT NULL ORDER BY d.pinned_at'
)
"""The shape of the read the people list makes for the pinned people (lane L-PP's statement names the same
predicate and order, so it reads ``ix_person_details_pinned``)."""


def test_pp1_the_pinned_people_use_the_pinned_index(planner) -> None:
    conn, params = planner
    assert_plan(conn, params, PINNED_PEOPLE, 'person_details', 'ix_person_details_pinned')


MAP_PHOTOS = 100_000


@seeded('photo_state')
def _located_photos(conn: Any, project: uuid.UUID, base: int) -> None:
    """100,000 photos with a time every three minutes and a position on 60 percent of them (the shape of
    G0a's library: a map area is a few percent of the located photos)."""
    conn.execute(
        'INSERT INTO photo_state (photo_key, project_id, taken_local, time_source, lat, lon, '
        'location_source, favourite, hidden, archived, revision, updated_at) '
        "SELECT %(base)s + g, %(p)s, TIMESTAMP '2019-01-01' + g * interval '3 minutes', 'exif', "
        'CASE WHEN g %% 5 < 3 THEN 30 + (g %% 3000) / 100.0 END, '
        'CASE WHEN g %% 5 < 3 THEN -10 + (g %% 4000) / 100.0 END, '
        "CASE WHEN g %% 5 < 3 THEN 'exif' END, false, false, false, 1, now() "
        'FROM generate_series(1, %(n)s) g',
        {'p': project, 'base': base, 'n': MAP_PHOTOS},
    )


def test_ft_the_list_of_a_map_area_with_a_date_range_reads_an_index(planner) -> None:
    """Lane L-FT: the timeline follows the map area and a date range (INTERFACE section 6, row E9). The
    statement is the one ``query.build`` compiles for ``geo_bbox`` with ``taken_from`` and ``taken_to``."""
    import re

    from src.db.queries.library_filter import LibraryScope
    from src.domain.library_filter import LibraryFilterSpec
    from src.services.library import query

    conn, params = planner
    scope = LibraryScope(project_id=params['p'], location_policy='store')
    spec = LibraryFilterSpec(
        geo_bbox=(5.0, 38.0, 12.0, 41.0), taken_from='2019-03-01', taken_to='2019-06-01'
    )
    sql, bound = query.build(scope, query.ListSpec(spec)).statement('v', None, 100)
    found = explain(conn, re.sub(r'(?<!:):(\w+)', r'%(\1)s', sql), {**bound}, project=params['p'])
    assert 'ix_photo_state_location' in found or 'ix_photo_state_taken' in found, found
    assert 'Seq Scan on photo_state' not in found, found


def test_s1_the_snapshot_is_read_by_its_primary_key(planner) -> None:
    from src.db.repos.library_statistics import SNAPSHOT_SQL

    conn, params = planner
    statement = SNAPSHOT_SQL.text.replace(':project', '%(p)s')
    assert_plan(conn, params, statement, 'library_statistics', 'library_statistics_pkey')


def test_s1_the_photo_bytes_use_the_project_index_and_no_sequential_scan(planner) -> None:
    from src.db.repos.library_statistics import PHOTO_BYTES_SQL

    conn, params = planner
    statement = (
        PHOTO_BYTES_SQL.text.replace(':project', '%(p)s')
        .replace(':uploaded', "'store/%%'")
        .replace(':folders', "'source_root/%%'")
    )
    assert_plan(conn, params, statement, 'photos', 'ix_photos_')


def test_s1_the_heatmap_reads_the_last_365_days_through_an_index(planner) -> None:
    from src.db.repos.library_statistics import ADDED_DAYS_SQL

    conn, params = planner
    statement = (
        ADDED_DAYS_SQL.text.replace(':project', '%(p)s')
        .replace(':since', "now() - interval '365 days'")
        .replace(':zone', "'Europe/Lisbon'")
    )
    assert_plan(conn, params, statement, 'photos', 'ix_photos_')


def test_s1_the_motion_and_raw_counts_use_the_project_index(planner) -> None:
    from src.db.repos.library_statistics import FILE_ROLES_SQL

    conn, params = planner
    statement = FILE_ROLES_SQL.text.replace(':project', '%(p)s')
    assert_plan(conn, params, statement, 'photo_files', 'ix_photo_files_project_id')


def test_s1_the_video_totals_are_an_index_only_scan_of_the_size_index(planner) -> None:
    from src.db.repos.library_statistics import VIDEOS_SQL

    conn, params = planner
    statement = VIDEOS_SQL.text.replace(':project', '%(p)s')
    assert_plan(conn, params, statement, 'library_videos', 'ix_library_videos_size')


@pytest.fixture(scope='module')
def library_planner(pg):
    """``(connection, project)``: the harness project of the gate, or a library of our own."""
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        if SEED_PROJECT:
            row = conn.execute(
                'SELECT id FROM projects WHERE slug = %s', (SEED_PROJECT,)
            ).fetchone()
            assert row, f'OP_CH2_SEED_PROJECT names no project: {SEED_PROJECT}'
            project = row[0]
        else:
            project = seed.seed_library_query(conn)
        yield conn, project


def _psycopg(statement: Any) -> str:
    return re.sub(r'(?<!:):(\w+)', r'%(\1)s', str(statement))


def _explain(conn: Any, sql: str, params: dict[str, Any]) -> str:
    plan = app_explain(conn, 'EXPLAIN ' + _psycopg(sql), params)
    return '\n'.join(r[0] for r in plan.fetchall())


def test_a_size_range_walks_the_timeline_index_and_probes_photos_by_key(library_planner) -> None:
    conn, project = library_planner
    scope = LibraryScope(project_id=project, location_policy='store')
    built = query.build(
        scope, query.ListSpec(LibraryFilterSpec(size_min_bytes=1_000_000, size_max_bytes=4_000_000))
    )
    sql, params = built.statement('v', None, 201)
    plan = _explain(conn, sql, params)
    assert 'ix_photo_state_taken' in plan, plan
    assert 'Seq Scan on photo_state' not in plan, plan
    assert 'Seq Scan on photos' not in plan, plan
    assert re.search(r'photos_pkey|pk_photos', plan), plan


UTILITY_MEANINGS = 10
UTILITY_MEMBER_EVERY = 20
"""One photo in 20 is a member of each utility meaning (the shape ``test_meanings_plans`` seeds)."""


def _rule_plan(conn: Any, project: Any, field: str, value: bool) -> str:
    rule = {'match': 'all', 'rules': [{'field': field, 'op': 'is', 'value': value}]}
    scope = LibraryScope(project_id=project, location_policy='store')
    built = query.build(scope, query.ListSpec(LibraryFilterSpec(), rule=rule))
    sql, params = built.statement('v', None, 201)
    return _explain(conn, sql, params)


def _assert_probes_by_index(plan: str, index: str) -> None:
    assert re.search(index, plan), plan
    assert 'Seq Scan on photo_state' not in plan, plan
    assert 'Seq Scan on membership_state' not in plan, plan


@pytest.mark.parametrize('value', [True, False])
def test_not_in_album_probes_the_photos_memberships_by_the_subject_index(
    library_planner, value: bool
) -> None:
    conn, project = library_planner
    plan = _rule_plan(conn, project, 'not_in_album', value)
    assert 'ix_photo_state_taken' in plan, plan
    _assert_probes_by_index(plan, 'ix_membership_state_subject')


@pytest.mark.parametrize('value', [True, False])
def test_has_keyword_probes_the_photos_memberships_by_the_subject_index(
    library_planner, value: bool
) -> None:
    conn, project = library_planner
    plan = _rule_plan(conn, project, 'has_keyword', value)
    assert 'ix_photo_state_taken' in plan, plan
    _assert_probes_by_index(plan, 'ix_membership_state_subject')


@pytest.fixture(scope='module')
def utility_library(pg):
    """``(connection, project)``: a library of 100,000 photos holding ten active utility meanings."""
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = seed.seed_library_query(conn)
        det = analyser(conn, 'meanings', 'meaning_set', '1')
        with seed.seed.unchecked_loading(conn):
            conn.execute(
                'INSERT INTO entities (project_id, kind, analyser_id) '
                "SELECT %s, 'meaning', %s FROM generate_series(1, %s)",
                (project, det, UTILITY_MEANINGS),
            )
            conn.execute(
                'INSERT INTO entity_state (entity_key, project_id, kind, name, name_key, state, '
                'member_count, revision, updated_at) SELECT entity_key, project_id, kind, '
                "'m' || entity_key, 'm' || entity_key, 'active', 0, 1, now() FROM entities "
                "WHERE project_id = %s AND kind = 'meaning'",
                (project,),
            )
            conn.execute(
                'INSERT INTO meaning_details (entity_key, project_id, meaning_kind, mode, active, '
                "document_revision) SELECT entity_key, project_id, 'utility', 'photo', true, 1 "
                "FROM entities WHERE project_id = %s AND kind = 'meaning'",
                (project,),
            )
            conn.execute(
                'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, '
                "source, weight) SELECT m.entity_key, p.project_id, 'photo', p.photo_key, 'machine', 0.9 "
                'FROM (SELECT entity_key, row_number() OVER (ORDER BY entity_key) AS i FROM entities '
                "WHERE project_id = %s AND kind = 'meaning') m "
                'JOIN photos p ON p.project_id = %s AND (p.photo_key + m.i) %% %s = 0',
                (project, project, UTILITY_MEMBER_EVERY),
            )
        analyse(conn, 'entity_state', 'meaning_details', 'membership_state')
        yield conn, project


@pytest.mark.parametrize('value', [True, False])
def test_utility_probes_the_photos_memberships_by_the_subject_index(
    utility_library, value: bool
) -> None:
    conn, project = utility_library
    plan = _rule_plan(conn, project, 'utility', value)
    assert 'ix_photo_state_taken' in plan, plan
    _assert_probes_by_index(plan, 'ix_membership_state_subject|pk_membership_state')


# --- J1: the queues page, the claim and the reaper (lane L-JB) ---------------------------------

JOB_ROWS = 40_000
LEDGER_ROWS = 100_000


@seeded('jobs')
def _jobs(conn: Any, project: uuid.UUID, base: int) -> None:
    """40,000 jobs over three kinds on two queues: one in 50 failed, one in 1,000 still queued, the rest done."""
    conn.execute(
        'INSERT INTO jobs (project_id, kind, queue, status, max_queue_wait, requested_by, queued_at, '
        'finished_at, created_at) '
        "SELECT %(p)s, (ARRAY['library_places','library_render','library_people_assign'])[1 + mod(g, 3)], "
        "(ARRAY['library','media_render','library'])[1 + mod(g, 3)], "
        "CASE WHEN mod(g, 1000) = 0 THEN 'queued' WHEN mod(g, 50) = 0 THEN 'failed' ELSE 'completed' END, "
        "interval '1 hour', CASE WHEN mod(g, 1000) = 0 THEN now() - interval '2 days' END, "
        "CASE WHEN mod(g, 1000) <> 0 THEN now() - g * interval '1 minute' END, "
        "now() - g * interval '1 minute' FROM generate_series(1, %(n)s) g",
        {'p': project, 'n': JOB_ROWS},
    )


@seeded('analysis_ledger')
def _ledger(conn: Any, project: uuid.UUID, base: int) -> None:
    """100,000 photos with a ``geocoder`` row: one in 100 pending, one in 150 failed, the rest done."""
    conn.execute(
        'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
        "SELECT %(base)s + g, %(p)s, 'geocoder', 1, "
        "CASE WHEN mod(g, 100) = 0 THEN 'pending' WHEN mod(g, 150) = 0 THEN 'failed' ELSE 'done' END "
        'FROM generate_series(1, %(n)s) g',
        {'p': project, 'base': base, 'n': LEDGER_ROWS},
    )


def _named(statement: Any) -> str:
    """A SQLAlchemy ``text`` as the driver's ``%(name)s`` style."""
    return re.sub(r'(?<![:\w]):(\w+)', r'%(\1)s', statement.text)


def test_j1_the_status_counts_use_the_project_and_kind_index(planner) -> None:
    conn, params = planner
    kinds = ['library_places', 'library_render', 'library_people_assign']
    named = {**params, 'project': params['p'], 'kinds': kinds, 'statuses': ['queued', 'failed']}
    assert_plan(conn, named, _named(queue_controls._COUNTS), 'jobs', 'ix_jobs_project_recent')


def test_j1_the_open_ledger_rows_of_a_stage_use_the_open_index(planner) -> None:
    conn, params = planner
    named = {**params, 'project': params['p'], 'kinds': ['geocoder']}
    assert_plan(
        conn, named, _named(library_stage_runs._OPEN), 'analysis_ledger', 'ix_analysis_ledger_open'
    )


def test_j1_the_claim_reads_the_row_by_key_and_the_hold_by_its_key(planner) -> None:
    conn, params = planner
    named = {**params, 'id': uuid.uuid4(), 'owner': 'w:1', 'ttl': 60, 'exempt': ['library_erasure']}
    found = explain(conn, _named(jobs._CLAIM), named, project=params['p'])
    assert 'jobs_pkey' in found, found
    assert 'queue_controls' in found, found
    assert 'Seq Scan on jobs' not in found, found


@pytest.mark.parametrize('rule', ['_SELECT_UNDISPATCHED', '_FAIL_QUEUE_WAIT'])
def test_j1_the_reaper_rules_c_and_d_read_the_queued_index(planner, rule: str) -> None:
    conn, params = planner
    named = {**params, 'after': 120, 'batch': 200, 'exempt': ['library_erasure']}
    rows = app_explain(conn, 'EXPLAIN ' + _named(getattr(jobs_reaper, rule)), named, project=None)
    found = '\n'.join(r[0] for r in rows.fetchall())  # the reaper runs in deployment scope
    assert 'ix_jobs_queued' in found, found
    assert 'Seq Scan on jobs' not in found, found


def test_j1_clear_failed_reads_the_project_and_kind_index(planner, pg) -> None:
    """The delete ``clear_failed`` sends: the reaper's retention delete narrowed to the project, the kinds
    and ``failed``, with the ``NOT EXISTS`` probe of every table that keeps its job (read from the catalog)."""
    from sqlalchemy import delete
    from sqlalchemy.dialects.postgresql import psycopg as pg_dialect
    from sqlalchemy.orm import Session

    from src.db.models.jobs import Job

    conn, params = planner
    engine = pg.engine('super')
    with Session(engine) as session:
        conditions = jobs_reaper._unreferenced_jobs_conditions(session)
    engine.dispose()
    assert conditions, 'the catalog names tables that keep their job'
    ids = jobs_reaper.oldest_terminal_ids(
        conditions,
        dt.timedelta(0),
        200,
        project_id=params['p'],
        kinds=['library_places', 'library_people_assign'],
        statuses=['failed'],
    )
    compiled = delete(Job).where(Job.id.in_(ids)).compile(dialect=pg_dialect.dialect())
    found = explain(conn, str(compiled), compiled.params, project=params['p'])
    assert 'ix_jobs_project_recent' in found, found
    assert 'Seq Scan on jobs' not in found, found
    assert found.count('SubPlan') + found.count('Anti Join') >= len(conditions), found


def test_j1_a_resume_restarts_the_waits_of_the_queued_jobs_by_the_queued_index(planner) -> None:
    conn, _params = planner
    rows = app_explain(
        conn, 'EXPLAIN ' + _named(queue_controls._RESTART_WAITS), {'queue': 'library'}, project=None
    )  # a resume acts for every library: deployment scope
    found = '\n'.join(r[0] for r in rows.fetchall())
    assert 'ix_jobs_queued' in found, found
    assert 'Seq Scan on jobs' not in found, found


def test_j1_a_hold_reads_the_running_jobs_of_a_queue_by_the_live_index(planner) -> None:
    conn, _params = planner
    rows = app_explain(
        conn,
        'EXPLAIN ' + _named(queue_controls._RUNNING),
        {'queue': 'library', 'cap': queue_controls.RUNNING_CAP},
        project=None,
    )
    found = '\n'.join(r[0] for r in rows.fetchall())
    assert 'ix_jobs_live' in found, found
    assert 'Seq Scan on jobs' not in found, found


# --- lane L-PP: what waits for the person (the library of ``seed_people``) -----------------------------


@pytest.fixture(scope='module')
def people_planner(pg):
    """``(connection, params)``: the 100,000-face library of ``seed_people``, 2,000 people, beside a
    neighbour of 200,000 photos."""
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        people = seed_people(conn, app_role=pg.settings.user('app'))
        conn.execute(
            'INSERT INTO person_details (entity_key, project_id, pinned_at) '
            'SELECT entity_key, project_id, CASE WHEN entity_key % 100 = 0 THEN now() END '
            "FROM entities WHERE kind = 'person' ON CONFLICT DO NOTHING"
        )
        conn.execute('ANALYZE person_details')
        yield (
            conn,
            {
                'p': people.project,
                'states': list(reads.OWNING),
                'cap': 10_001,
            },
        )


def _assert_bounded(plan: str, *, probes: str) -> None:
    assert probes in plan, f'{probes} is not used:\n{plan}'
    assert 'Seq Scan on entity_state' not in plan, plan
    assert 'Limit' in plan, f'the count does not stop at its cap:\n{plan}'


def test_the_unnamed_people_count_uses_the_people_list_index(people_planner) -> None:
    conn, params = people_planner
    statement = _psycopg(reads.people_total_statement(include_hidden=False, named=False))
    _assert_bounded(
        explain(conn, statement, params, project=params['p']), probes='ix_entity_state_list'
    )


def test_the_review_faces_count_probes_each_person_by_its_key_and_stops_at_the_cap(
    people_planner,
) -> None:
    """The count walks the partial review index (the faces in review only) and stops at its cap."""
    conn, params = people_planner
    statement = _psycopg(reads.review_faces_statement())
    plan = explain(conn, statement, params, project=params['p'])
    _assert_bounded(plan, probes='ix_face_state_review')
    assert 'pk_entity_state' in plan, plan
    assert 'Seq Scan on face_state' not in plan, plan


def test_the_unassigned_faces_count_stops_at_its_cap(people_planner) -> None:
    conn, params = people_planner
    plan = explain(conn, _psycopg(reads._FACES_UNASSIGNED), params, project=params['p'])
    assert 'uq_faces_face_id' in plan or 'pk_face_state' in plan, plan
    assert 'Limit' in plan, plan


def test_the_review_person_walks_the_people_list_in_order_and_probes_each_person(
    people_planner,
) -> None:
    conn, params = people_planner
    plan = explain(conn, _psycopg(reads.review_person_statement()), params, project=params['p'])
    assert 'ix_entity_state_list' in plan, plan
    assert 'ix_face_state_review' in plan, plan
    assert 'Seq Scan on entity_state' not in plan, plan
    assert 'Seq Scan on face_state' not in plan, plan


def test_the_faces_held_count_of_a_purge_reads_the_face_indexes_only(people_planner) -> None:
    conn, params = people_planner
    plan = explain(conn, _psycopg(reads._FACES_HELD), params, project=params['p'])
    assert 'uq_faces_face_id' in plan, plan
    assert 'ix_faces_photo_key' in plan, plan
    assert 'Seq Scan on faces' not in plan, plan


def test_pp1_the_pinned_block_of_the_people_list_reads_the_pinned_index_and_each_person_by_key(
    people_planner,
) -> None:
    conn, params = people_planner
    statement = _psycopg(reads.pinned_people_statement(include_hidden=False, named=None))
    plan = explain(conn, statement, {**params, 'pinned_max': reads.PINNED_MAX}, project=params['p'])
    assert 'ix_person_details_pinned' in plan, plan
    assert 'pk_entity_state' in plan, plan
    assert 'Seq Scan on entity_state' not in plan, plan
    assert 'Seq Scan on person_details' not in plan, plan


def test_the_running_faces_purge_probe_reads_the_project_and_kind_index(planner) -> None:
    from src.db.repos import erasure_purges

    conn, params = planner
    named = {
        **params,
        'project': params['p'],
        'active': ['queued', 'running', 'paused', 'cancelling'],
    }
    found = explain(conn, _named(erasure_purges._PURGE_RUNNING), named, project=params['p'])
    assert 'ix_jobs_project_recent' in found, found
    assert 'Seq Scan on jobs' not in found, found


# --- lane L-EC: the edited-copy pass --------------------------------------------------------------------

EC_PHOTOS = 100_000


@seeded('photo_capture')
def _capture_rows(conn: Any, project: uuid.UUID, base: int) -> None:
    """The capture rows of the 100,000 photos of ``_located_photos``: one photo in three carries a software
    tag (a phone's version, an editor's name), one camera model in eight."""
    conn.execute(
        'INSERT INTO photo_capture (photo_key, project_id, analyser_id, exif_status, taken_local, '
        'camera_make, camera_model, software) '
        "SELECT %(base)s + g, %(p)s, 1, 'ok', TIMESTAMP '2019-01-01' + g * interval '3 minutes', 'SONY', "
        "'ILCE-' || (g %% 8), CASE WHEN g %% 3 = 0 THEN 'Snapseed 2.0' END "
        'FROM generate_series(1, %(n)s) g',
        {'p': project, 'base': base, 'n': EC_PHOTOS},
    )


def test_ec2_the_edit_keys_page_walks_the_added_index_by_key(planner) -> None:
    from src.db.repos.library_edited_copies import EDIT_KEYS_SQL

    conn, params = planner
    named = {**params, 'project': params['p'], 'after': 1 << 62, 'lim': 200}
    found = explain(conn, _named(EDIT_KEYS_SQL), named, project=params['p'])
    assert 'ix_photo_state_added' in found, found
    assert 'Seq Scan on photo_state' not in found, found
    assert 'Seq Scan on photo_capture' not in found, found


def test_ec1_the_candidates_of_a_page_probe_the_taken_index_of_the_window(planner) -> None:
    from src.db.repos.library_edited_copies import CANDIDATES_SQL
    from src.domain.edited_copies import WINDOW_SECONDS

    conn, params = planner
    named = {
        **params,
        'project': params['p'],
        'keys': list(range(40_000, 40_200)),
        'window': WINDOW_SECONDS,
    }
    found = explain(conn, _named(CANDIDATES_SQL), named, project=params['p'])
    assert 'ix_photo_state_taken' in found, found
    assert 'Seq Scan on photo_state' not in found, found
    assert 'Seq Scan on photo_capture' not in found, found


def test_zx_the_zip_reads_take_their_photos_by_primary_key(planner) -> None:
    """Statements of lane L-ZX: the totals, the capture order and the file facts of a zip's photos, each a
    set read on ``photo_key = ANY(:keys)`` (``photos`` and ``photo_state`` primary keys)."""
    from src.db.repos import library_zip

    conn, params = planner
    keys = [
        r[0]
        for r in conn.execute(
            'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT 2000',
            (params['p'],),
        ).fetchall()
    ]
    for statement in (library_zip._TOTALS, library_zip._ORDER, library_zip._FILES):
        found = explain(conn, _named(statement), {**params, 'keys': keys}, project=params['p'])
        assert 'Seq Scan on photos' not in found, found
        assert 'Seq Scan on photo_state' not in found, found
        assert 'photos_pkey' in found or 'pk_photos' in found, found


KEYWORDS = 2_000
RENAMED_EVERY = 100
KEYWORD_EDGES = 40_000
"""A library's keywords and edges; the neighbour holds nine times as many (a library is a small part of the table)."""


def _scaled(base: int, n: int) -> int:
    return n if base == 0 else 9 * n


@seeded('entity_state')
def _keywords(conn: Any, project: uuid.UUID, base: int) -> None:
    """Keywords, one in ten a child of an earlier one."""
    conn.execute(
        'INSERT INTO entity_state (entity_key, project_id, kind, name, name_key, parent_key, path, '
        "state, revision, updated_at) SELECT %(base)s + g, %(p)s, 'keyword', 'k' || g, 'k' || g, "
        "CASE WHEN g > 10 AND mod(g, 10) = 0 THEN %(base)s + g / 10 END, 'k' || g, 'active', 1, now() "
        'FROM generate_series(1, %(n)s) g',
        {'p': project, 'base': base, 'n': _scaled(base, KEYWORDS)},
    )


@seeded('claims')
def _keyword_claims(conn: Any, project: uuid.UUID, base: int) -> None:
    """Every keyword was created (one operation each); one in a hundred was also renamed by a person
    in an operation of its own."""
    n = _scaled(base, KEYWORDS)
    conn.execute(
        'INSERT INTO claims (project_id, actor_kind, actor, op_id, kind, subject_kind, subject_entity_key, '
        "payload) SELECT %(p)s, 'human', 'api', gen_random_uuid(), 'entity_created', 'entity', %(base)s + g, "
        "'{}' FROM generate_series(1, %(n)s) g",
        {'p': project, 'base': base, 'n': n},
    )
    conn.execute(
        'INSERT INTO claims (project_id, actor_kind, actor, op_id, kind, subject_kind, subject_entity_key, '
        "payload) SELECT %(p)s, 'human', 'api', gen_random_uuid(), 'entity_named', 'entity', %(base)s + g, "
        "'{}' FROM generate_series(1, %(n)s) g WHERE mod(g, %(every)s) = 0",
        {'p': project, 'base': base, 'n': n, 'every': RENAMED_EVERY},
    )


@seeded('membership_state')
def _keyword_edges(conn: Any, project: uuid.UUID, base: int) -> None:
    conn.execute(
        'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, source) '
        "SELECT %(base)s + 1 + mod(g, %(k)s), %(p)s, 'photo', %(base)s + g, 'machine' "
        'FROM generate_series(1, %(n)s) g',
        {
            'p': project,
            'base': base,
            'k': _scaled(base, KEYWORDS),
            'n': _scaled(base, KEYWORD_EDGES),
        },
    )


def test_st1_the_export_choice_probes_the_keywords_claims_and_edges_by_index(planner) -> None:
    """The renamed branch of the sidecar export's choice (lane L-ST, part 1): the project's keywords,
    each one's claims by ``ix_claims_entity_fields``, the subtree by its parent key, and one probe of the
    membership primary key per keyword; no sequential scan of a large table."""
    from src.db.repos import library_sidecars

    conn, params = planner
    plan = explain(
        conn,
        _named(library_sidecars._EDITED),
        {**params, 'after': 0, 'n': 512},
        project=params['p'],
    )
    for index in ('ix_entity_state_list', 'ix_claims_entity_fields', 'pk_membership_state'):
        assert index in plan, f'{index} is not used:\n{plan}'
    for table in ('claims', 'membership_state', 'entity_state'):
        assert f'Seq Scan on {table}' not in plan, plan


TREE_LINKS = 10_000


@seeded('storage_tree_links')
def _tree_links(conn: Any, project: uuid.UUID, base: int) -> None:
    """The links of a library's uploaded photos; the neighbour holds nine times as many, on other photo keys."""
    n = TREE_LINKS if base == 0 else 9 * TREE_LINKS
    conn.execute(
        'INSERT INTO storage_tree_links (photo_key, project_id, link_path, template_rev) '
        "SELECT %(base)s + g * 2, %(p)s, 'y/' || %(base)s || '/' || g || '.jpg', mod(g, 5) FROM generate_series(1, %(n)s) g",
        {'p': project, 'base': base, 'n': n},
    )


def test_t1_the_holders_of_a_list_of_paths_use_the_unique_path_index(planner) -> None:
    from src.db.repos import storage_tree_links as links

    conn, params = planner
    paths = [f'y/0/{g}.jpg' for g in range(1, 200)]
    plan = explain(
        conn,
        _named(links.HOLDERS_SQL).replace('ANY(%(paths)s)', 'ANY(%(paths)s::text[])'),
        {**params, 'paths': paths},
        project=params['p'],
    )
    assert 'uq_storage_tree_links_link_path' in plan, plan
    assert 'Seq Scan on storage_tree_links' not in plan, plan


def test_t1_the_stale_links_walk_the_unique_path_index_in_path_order(planner) -> None:
    from src.db.repos import storage_tree_links as links

    conn, params = planner
    plan = explain(
        conn,
        _named(links.STALE_SQL),
        {**params, 'rev': 1, 'after': '', 'n': 500},
        project=params['p'],
    )
    assert 'uq_storage_tree_links_link_path' in plan, plan
    assert 'Seq Scan on storage_tree_links' not in plan, plan


def test_t1_the_links_count_reads_the_project_through_the_unique_path_index(planner) -> None:
    from src.db.repos import storage_tree_links as links

    conn, params = planner
    plan = explain(conn, _named(links.LINKS_COUNT_SQL), {**params, 'rev': 1}, project=params['p'])
    assert 'uq_storage_tree_links_link_path' in plan, plan
    assert 'Seq Scan on storage_tree_links' not in plan, plan


def test_t1_the_uploads_count_is_a_range_count_of_the_collated_storage_key_index(planner) -> None:
    from src.db.repos import storage_tree_links as links

    conn, params = planner
    plan = explain(
        conn,
        _named(links.UPLOADS_COUNT_SQL),
        {**params, 'low': links.UPLOADED_FROM, 'high': links.UPLOADED_BELOW},
        project=params['p'],
    )
    assert 'ix_photos_storage_key_c' in plan, plan
    assert 'Seq Scan on photos' not in plan, plan


def test_t1_the_next_uploaded_photos_walk_the_project_photo_index_and_probe_by_key(planner) -> None:
    from src.db.repos import storage_tree_links as links

    conn, params = planner
    plan = explain(
        conn,
        _named(links.FACTS_SQL),
        {**params, 'after': 0, 'n': 500, 'album': False, 'uploads': 'store/%'},
        project=params['p'],
    )
    assert 'ix_photos_project_photo' in plan, plan
    assert 'Seq Scan on photos' not in plan, plan
    assert 'Seq Scan on photo_state' not in plan, plan


def test_t1_the_links_of_erased_photos_are_read_by_the_key_inside_the_project(planner) -> None:
    from src.db.repos import storage_tree_links as links

    conn, params = planner
    statement = _named(links.PATHS_OF_SQL).replace('ANY(%(keys)s)', 'ANY(%(keys)s::bigint[])')
    plan = explain(conn, statement, {**params, 'keys': [2, 4, 6, 8]}, project=params['p'])
    assert 'Seq Scan on storage_tree_links' not in plan, plan
    assert 'storage_tree_links_pkey' in plan or 'pk_storage_tree_links' in plan, plan


def test_t1_the_upsert_locks_the_photos_it_joins_by_their_primary_key(planner) -> None:
    from src.db.repos import storage_tree_links as links

    conn, params = planner
    statement = _named(links.UPSERT_SQL).replace(
        'unnest(%(keys)s, %(paths)s)', 'unnest(%(keys)s::bigint[], %(paths)s::text[])'
    )
    plan = explain(
        conn,
        statement,
        {**params, 'rev': 1, 'keys': [2, 4], 'paths': ['a', 'b']},
        project=params['p'],
    )
    assert 'LockRows' in plan, plan
    assert 'Seq Scan on photos' not in plan, plan


def test_t1_the_last_build_reads_the_project_and_kind_index_newest_first(planner) -> None:
    from src.db.repos import storage_tree_links as links

    conn, params = planner
    plan = explain(
        conn,
        _named(links.LAST_BUILT_SQL),
        {**params, 'kind': 'library_storage_tree'},
        project=params['p'],
    )
    assert 'ix_jobs_project_recent' in plan, plan
    assert 'Seq Scan on jobs' not in plan, plan


TOMBSTONES = 20_000


@seeded('erased_originals')
def _tombstones(conn: Any, project: uuid.UUID, base: int) -> None:
    """Statements Q1, R1 and T1 (lane L-QR). 20,000 tombstones: one in ten sits in quarantine (the times
    spread over days), one in a hundred was refused (the file stayed where it was), the rest were erased
    and left alone, the neighbour as many."""
    conn.execute(
        'INSERT INTO erased_originals (project_id, content_sha256, size_bytes, erased_at, source_key, '
        'quarantine_key, quarantined_at) '
        "SELECT %(p)s, decode(md5(%(base)s::text || '-' || g::text) || md5(g::text || %(base)s::text), 'hex'), "
        "1000, now() - g * interval '3 minutes', "
        "CASE WHEN g %% 10 = 0 OR g %% 100 = 1 THEN 'source/root/' || g END, "
        "CASE WHEN g %% 10 = 0 THEN 'source/root/.op-quarantine/s/' || g END, "
        "CASE WHEN g %% 10 = 0 THEN now() - g * interval '3 minutes' END "
        'FROM generate_series(1, %(n)s) g',
        {'p': project, 'base': base, 'n': TOMBSTONES},
    )


def test_q1_the_quarantine_list_walks_the_quarantine_index_newest_first(planner) -> None:
    from src.db.repos import erased_originals as repo

    conn, params = planner
    first = {**params, 'n': 201}
    assert_plan(
        conn,
        first,
        _named(repo._QUARANTINE_FIRST),
        'erased_originals',
        'ix_erased_originals_quarantine',
    )
    after = {**params, 'n': 201, 'at': dt.datetime.now(dt.UTC), 'sha': b'\xff' * 32}
    assert_plan(
        conn,
        after,
        _named(repo._QUARANTINE_AFTER),
        'erased_originals',
        'ix_erased_originals_quarantine',
    )


def test_q1_the_capped_count_reads_the_quarantine_index_only(planner) -> None:
    from src.db.repos import erased_originals as repo

    conn, params = planner
    assert_plan(
        conn,
        {**params, 'cap': 10_001},
        _named(repo._QUARANTINE_COUNT),
        'erased_originals',
        'ix_erased_originals_quarantine',
    )


def test_r1_the_refused_moves_use_the_refused_index(planner) -> None:
    from src.db.repos import erased_originals as repo

    conn, params = planner
    assert_plan(
        conn,
        {**params, 'n': 20},
        _named(repo._REFUSED),
        'erased_originals',
        'ix_erased_originals_refused',
    )


def test_q1_the_restore_read_and_the_two_marks_go_by_the_primary_key(planner) -> None:
    from src.db.repos import erased_originals as repo

    conn, params = planner
    shas = [bytes([i]) * 32 for i in range(1, 4)]
    found = explain(
        conn, _named(repo._QUARANTINE_BY_SHA), {**params, 'shas': shas}, project=params['p']
    )
    assert 'Seq Scan on erased_originals' not in found, found
    marked = {
        **params,
        'shas': shas,
        'source_keys': ['a', 'b', 'c'],
        'quarantine_keys': ['x', 'y', 'z'],
    }
    for statement in (repo._MARK_QUARANTINED, repo._MARK_REFUSED):
        found = explain(conn, _named(statement), marked, project=params['p'])
        assert 'Seq Scan on erased_originals' not in found, found


def test_t1_the_files_emptying_the_trash_would_move_walk_the_trashed_index(planner) -> None:
    from src.db.repos import erased_originals as repo

    conn, params = planner
    named = {
        **params,
        'watermark': dt.datetime.now(dt.UTC),
        'project_state': 'source/project_state/',
    }
    found = explain(conn, _named(repo._QUARANTINABLE_TRASHED), named, project=params['p'])
    assert 'ix_photo_state_trashed' in found, found
    assert 'Seq Scan on photos' not in found, found


# --- lane L-HR: the health report (H1 to H5) ---------------------------------------------------------------

HEALTH_FINDINGS = 20_000
"""Findings of a library: half open, a quarter dismissed, a quarter resolved."""
HEALTH_FILES = 20_000


@seeded('photos')
def _checked_photos(conn: Any, project: uuid.UUID, base: int) -> None:
    """Half the photos were checked, over the last 60 days; the rest never (the first run of a library)."""
    conn.execute(
        "UPDATE photos SET checked_at = now() - (photo_key %% 60) * interval '1 day' "
        'WHERE project_id = %(p)s AND photo_key %% 2 = 0',
        {'p': project},
    )


@seeded('library_health_findings')
def _health_findings(conn: Any, project: uuid.UUID, base: int) -> None:
    conn.execute(
        'INSERT INTO library_health_findings (project_id, kind, path, dismissed_at, resolved_at) '
        "SELECT %(p)s, 'unknown_file', 'source/photos/' || g, "
        'CASE WHEN g %% 4 = 1 THEN now() END, CASE WHEN g %% 4 = 2 THEN now() END '
        'FROM generate_series(1, %(n)s) g',
        {'p': project, 'n': HEALTH_FINDINGS},
    )


@seeded('ingest_source_files')
def _ingest_files(conn: Any, project: uuid.UUID, base: int) -> None:
    source = conn.execute(
        'INSERT INTO ingest_sources (project_id, name, kind, config, schedule) '
        "VALUES (%(p)s, 'l9-health', 'folder', '{}', '{}') RETURNING id",
        {'p': project},
    ).fetchone()[0]
    conn.execute(
        'INSERT INTO ingest_source_files (source_id, file_key, status) '
        "SELECT %(s)s, '/photos/' || g || E'\\x1f1:1', 'done' FROM generate_series(1, %(n)s) g",
        {'s': source, 'n': HEALTH_FILES},
    )


def _health(statement: Any, **values: str) -> str:
    """A statement of ``library_health`` with its bound values written in."""
    sql = statement.text
    for name, literal in sorted(values.items(), key=lambda kv: -len(kv[0])):
        sql = sql.replace(f':{name}', literal)
    return sql.replace(':project', '%(p)s')


def test_h1_the_next_photos_to_check_walk_the_checked_index_in_its_own_order(planner) -> None:
    from src.db.repos.library_health import H1_NEXT_TO_CHECK_SQL

    conn, params = planner
    for away in ("'{}'", "'{source/archive/Trips/}'"):
        statement = _health(H1_NEXT_TO_CHECK_SQL, skip="'{}'", n='500', away=away)
        assert_plan(conn, params, statement, 'photos', 'ix_photos_checked')
        assert 'Sort' not in explain(conn, statement, params, project=params['p'])


def test_h3_the_open_paths_of_one_kind_read_the_target_index(planner) -> None:
    from src.db.repos.library_health import H3_OPEN_PATHS_SQL

    conn, params = planner
    statement = _health(H3_OPEN_PATHS_SQL, kind="'root_unmounted'")
    assert_plan(
        conn, params, statement, 'library_health_findings', 'uq_library_health_findings_target'
    )


def test_h1_the_photos_checked_lately_are_a_range_of_the_checked_index(planner) -> None:
    from src.db.repos.library_health import H1_CHECKED_SINCE_SQL

    conn, params = planner
    statement = _health(H1_CHECKED_SINCE_SQL, since="now() - interval '30 days'")
    assert_plan(conn, params, statement, 'photos', 'ix_photos_checked')


def test_h1_the_photo_count_uses_the_project_index(planner) -> None:
    from src.db.repos.library_health import H1_COUNT_SQL

    conn, params = planner
    assert_plan(conn, params, _health(H1_COUNT_SQL), 'photos', 'ix_photos_')


def test_h2_the_open_findings_page_reads_the_open_index_newest_first(planner) -> None:
    from src.db.repos.library_health import H2_OPEN_SQL

    conn, params = planner
    statement = _health(H2_OPEN_SQL, after='9223372036854775807', n='51')
    assert_plan(conn, params, statement, 'library_health_findings', 'ix_library_health_open')
    assert 'Sort' not in explain(conn, statement, params, project=params['p']).split('Subquery')[0]


def test_h2b_the_all_findings_page_merges_the_open_and_the_closed_index(planner) -> None:
    from src.db.repos.library_health import H2B_CLOSED_SQL

    conn, params = planner
    statement = _health(H2B_CLOSED_SQL, after='9223372036854775807', n='51')
    found = explain(conn, statement, params, project=params['p'])
    assert 'ix_library_health_open' in found, found
    assert 'ix_library_health_closed' in found, found
    assert 'Seq Scan on library_health_findings' not in found, found


def test_h2_the_capped_counts_stop_at_the_cap_through_their_index(planner) -> None:
    from src.db.repos.library_health import H2_COUNT_CLOSED_SQL, H2_COUNT_OPEN_SQL

    conn, params = planner
    for statement, index in (
        (H2_COUNT_OPEN_SQL, 'ix_library_health_open'),
        (H2_COUNT_CLOSED_SQL, 'ix_library_health_closed'),
    ):
        assert_plan(conn, params, _health(statement, cap='10001'), 'library_health_findings', index)


def test_h2_a_dismiss_is_a_primary_key_update(planner) -> None:
    from src.db.repos.library_health import H2_DISMISS_SQL

    conn, params = planner
    statement = _health(H2_DISMISS_SQL, dismissed='true', key='1')
    assert_plan(conn, params, statement, 'library_health_findings', 'pk_library_health_findings')


def test_h3_the_upsert_arbitrates_on_the_target_index(planner) -> None:
    from src.db.repos.library_health import H3_UPSERT_SQL

    conn, params = planner
    statement = _health(
        H3_UPSERT_SQL,
        job='NULL', kinds="ARRAY['unknown_file']", photo_keys='ARRAY[NULL]::bigint[]',
        paths="ARRAY['source/photos/1']", details="ARRAY['{}']",
    )  # fmt: skip
    found = explain(
        conn, statement.replace('CAST(%(p)s AS uuid)', '%(p)s'), params, project=params['p']
    )
    assert 'uq_library_health_findings_target' in found, found


def test_h3_the_resolves_read_the_target_index_or_the_photo_index(planner) -> None:
    from src.db.repos.library_health import (
        H3_RESOLVE_PATHS_SQL,
        H3_RESOLVE_PHOTOS_SQL,
        H3_RESOLVE_UNSEEN_SQL,
    )

    conn, params = planner
    for statement in (
        _health(
            H3_RESOLVE_UNSEEN_SQL, kind="'unknown_file'", prefix="'source/photos/'", job='NULL'
        ),
        _health(H3_RESOLVE_PATHS_SQL, kind="'root_unmounted'", paths="'{photos}'"),
        _health(H3_RESOLVE_PHOTOS_SQL, kinds="'{missing_original}'", keys="'{1,2,3}'"),
    ):
        found = explain(conn, statement, params, project=params['p'])
        assert 'Seq Scan on library_health_findings' not in found, found
        assert 'uq_library_health_findings_target' in found or 'photo_key' in found, found


def test_h4_the_kept_originals_page_by_the_project_photo_index(planner) -> None:
    from src.db.repos.library_health import H4_UPLOADED_SQL

    conn, params = planner
    assert_plan(
        conn,
        params,
        _health(H4_UPLOADED_SQL, after='0', n='500'),
        'photos',
        'ix_photos_project_photo',
    )


def test_h5_the_ingest_records_of_listed_files_are_read_by_the_primary_key(planner) -> None:
    from src.db.repos.library_health import H5_INGEST_KNOWN_SQL

    conn, params = planner
    source = conn.execute(
        'SELECT id FROM ingest_sources WHERE project_id = %(p)s AND name = %(n)s',
        {'p': params['p'], 'n': 'l9-health'},
    ).fetchone()[0]
    statement = _health(H5_INGEST_KNOWN_SQL, source=f"'{source}'", keys="'{/photos/1\\x1f1:1}'")
    assert_plan(conn, params, statement, 'ingest_source_files', 'pk_ingest_source_files')


# --- lane L-FR: face regions of files (the library of ``seed_people``) -------------------------------


def _photo_keys(conn: Any, project: uuid.UUID, n: int = 200) -> list[int]:
    rows = conn.execute(
        'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT %s',
        (project, n),
    ).fetchall()
    return [r[0] for r in rows]


def test_f1_the_regions_walk_reads_the_next_photos_by_key_and_probes_each_ledger_row(
    people_planner,
) -> None:
    from src.db.repos import face_regions

    conn, params = people_planner
    named = {'project': params['p'], 'after': 0, 'limit': 200}
    plan = explain(conn, _named(face_regions.PHOTOS_PAGE), named, project=params['p'])
    assert 'Seq Scan on photos' not in plan, plan
    assert 'Seq Scan on analysis_ledger' not in plan, plan
    assert 'Limit' in plan, plan


def test_f2_the_faces_of_a_page_of_photos_use_the_photo_index(people_planner) -> None:
    from src.db.repos import face_regions

    conn, params = people_planner
    named = {'project': params['p'], 'keys': _photo_keys(conn, params['p'])}
    plan = explain(conn, _named(face_regions.FACES), named, project=params['p'])
    assert 'ix_faces_photo_key' in plan, plan
    assert 'Seq Scan on faces' not in plan, plan


def test_f3_the_people_of_a_page_of_names_read_the_people_list_index_not_the_table(
    people_planner,
) -> None:
    from src.db.repos import face_regions

    conn, params = people_planner
    named = {'project': params['p'], 'names': ['ada', 'bea', 'cyd']}
    plan = explain(conn, _named(face_regions.PEOPLE_BY_NAME), named, project=params['p'])
    assert 'ix_entity_state_list' in plan, plan
    assert 'Seq Scan on entity_state' not in plan, plan


def test_f4_the_walk_of_named_photos_pages_by_key_over_the_photo_index(people_planner) -> None:
    from src.db.repos import face_regions

    conn, params = people_planner
    named = {'project': params['p'], 'after': 0, 'limit': 512}
    plan = explain(conn, _named(face_regions.NAMED_PHOTOS), named, project=params['p'])
    assert 'ix_faces_photo_key' in plan, plan
    assert 'Seq Scan on faces' not in plan, plan


def test_f5_the_named_faces_of_a_chunk_of_photos_use_the_photo_index(people_planner) -> None:
    from src.db.repos import face_regions

    conn, params = people_planner
    named = {'project': params['p'], 'keys': _photo_keys(conn, params['p'], 512)}
    plan = explain(conn, _named(face_regions.NAMED_FACES), named, project=params['p'])
    assert 'ix_faces_photo_key' in plan, plan
    assert 'Seq Scan on faces' not in plan, plan


def test_f6_the_sizes_of_a_chunk_of_photos_are_read_by_primary_key(people_planner) -> None:
    from src.db.repos import face_regions

    conn, params = people_planner
    named = {'project': params['p'], 'keys': _photo_keys(conn, params['p'], 512)}
    plan = explain(conn, _named(face_regions.SIZES), named, project=params['p'])
    assert 'Seq Scan on photos' not in plan, plan


IMPORT_ITEMS = 30_000
IMPORT_BATCH = 500
"""Items of one import batch share an operation: the last operation of a batch is a few hundred rows."""


@seeded('library_import_items')
def _import_items(conn: Any, project: uuid.UUID, base: int) -> None:
    """30,000 imported photos in batches of 500, one minute apart (a Takeout of a decade)."""
    conn.execute(
        'INSERT INTO library_import_items (project_id, source_kind, subject_kind, source_ref, photo_key, '
        'fields, op_id, imported_at) '
        "SELECT %(p)s, 'takeout', 'photo', 'Google Photos/IMG_' || g || '.JPG', %(base)s + g, "
        "'{}'::jsonb, md5(%(base)s || '-' || (g / %(batch)s))::uuid, now() - g * interval '1 minute' "
        'FROM generate_series(1, %(n)s) g',
        {'p': project, 'base': base, 'n': IMPORT_ITEMS, 'batch': IMPORT_BATCH},
    )


def test_i1_the_items_of_a_batch_are_locked_by_the_primary_key(planner) -> None:
    """The statement is ``library_imports.LOCK_SQL`` with its recordset of keys written out (the planner needs
    the shape, not 500 literals)."""
    from src.db.repos.library_imports import LOCK_SQL

    conn, params = planner
    keys = ', '.join(f"('photo', 'Google Photos/IMG_{g}.JPG')" for g in range(1, 400))
    statement = (
        _named(LOCK_SQL)
        .replace('jsonb_to_recordset(%(rows)s) AS t(s text, r text)', f'(VALUES {keys}) AS t(s, r)')
        .replace('%(source)s', "'takeout'")
        .replace('%(project)s', '%(p)s')
    )
    plan = explain(conn, statement, params, project=params['p'])
    assert 'pk_library_import_items' in plan, plan
    assert 'Seq Scan on library_import_items' not in plan, plan


def test_i1_the_undo_of_a_batch_finds_its_items_by_operation(planner) -> None:
    from src.db.repos.library_imports import FORGET_SQL

    conn, params = planner
    named = {**params, 'project': params['p'], 'op': uuid.uuid4()}
    assert_plan(
        conn, named, _named(FORGET_SQL), 'library_import_items', 'ix_library_import_items_op'
    )


def test_i2_the_first_page_walks_the_recent_index_backward_and_stops_at_the_limit(planner) -> None:
    from src.db.repos.library_imports import PAGE_FIRST_SQL

    conn, params = planner
    named = {**params, 'project': params['p'], 'n': 101}
    plan = explain(conn, _named(PAGE_FIRST_SQL), named, project=params['p'])
    assert 'ix_library_import_items_recent' in plan, plan
    assert 'Seq Scan on library_import_items' not in plan, plan
    assert 'Sort' not in plan, plan


def test_i2_a_later_page_starts_after_the_keyset_in_the_same_index(planner) -> None:
    from src.db.repos.library_imports import PAGE_AFTER_SQL

    conn, params = planner
    named = {
        **params,
        'project': params['p'],
        'at': dt.datetime.now(dt.UTC) - dt.timedelta(minutes=900),
        'source': 'takeout',
        'subject': 'photo',
        'ref': 'Google Photos/IMG_900.JPG',
        'n': 101,
    }
    plan = explain(conn, _named(PAGE_AFTER_SQL), named, project=params['p'])
    assert 'ix_library_import_items_recent' in plan, plan
    assert 'Seq Scan on library_import_items' not in plan, plan


def test_i2_the_capped_count_reads_the_project_through_an_index(planner) -> None:
    from src.db.repos.library_imports import COUNT_SQL

    conn, params = planner
    named = {**params, 'project': params['p'], 'cap': 10_001}
    plan = explain(conn, _named(COUNT_SQL), named, project=params['p'])
    assert 'library_import_items' in plan
    assert 'Seq Scan on library_import_items' not in plan, plan


@seeded('membership_state')
def _album_members(conn: Any, project: uuid.UUID, base: int) -> None:
    """20,000 album members over 100 albums (entities need no row: the foreign keys are off)."""
    conn.execute(
        'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, source) '
        "SELECT %(base)s + 1 + mod(g, 100), %(p)s, 'photo', %(base)s + g, 'human' "
        'FROM generate_series(1, 20000) g',
        {'p': project, 'base': base},
    )


def test_i1_the_albums_of_a_batch_are_probed_by_the_membership_primary_key(planner) -> None:
    from src.db.repos.library_imports import MEMBERS_SQL

    conn, params = planner
    named = {**params, 'albums': list(range(1, 40)), 'photos': list(range(1, 400))}
    plan = explain(conn, _named(MEMBERS_SQL), named, project=params['p'])
    assert 'Seq Scan on membership_state' not in plan, plan


def test_i1_what_the_library_serves_is_read_by_the_photo_state_primary_key(planner) -> None:
    from src.db.repos.library_imports import SERVED_SQL

    conn, params = planner
    named = {**params, 'keys': list(range(1, 400))}
    assert_plan(conn, named, _named(SERVED_SQL), 'photo_state', 'pk_photo_state')


# --- lane L-RU: rules with actions (statements A1, A2, A3 and the runs list) --------------------

AUTOMATION_RULE = uuid.UUID('3d5f7a91-4b6c-4e80-9a2e-6c8d0f1b3a45')
AUTOMATION_ROWS = 100_000


@seeded('automation_runs')
def _automation_runs(conn: Any, project: uuid.UUID, base: int) -> None:
    """Half the photos acted on by one action of one rule (the "acted once" rows of a busy rule)."""
    conn.execute(
        'INSERT INTO automation_runs (project_id, rule_id, action_id, action, photo_key, op_id) '
        "SELECT %(p)s, %(rule)s, 'act-1', 'set_favourite', %(base)s + g, gen_random_uuid() "
        'FROM generate_series(2, %(n)s, 2) g',
        {'p': project, 'rule': AUTOMATION_RULE, 'base': base, 'n': AUTOMATION_ROWS},
    )


@seeded('automation_cursors')
def _automation_cursors(conn: Any, project: uuid.UUID, base: int) -> None:
    conn.execute(
        'INSERT INTO automation_cursors (rule_id, project_id, rule_revision, after_key) '
        'VALUES (%(rule)s, %(p)s, 1, %(after)s)',
        {'rule': uuid.uuid4() if base else AUTOMATION_RULE, 'p': project, 'after': base + 50_000},
    )


@seeded('analysis_ledger')
def _text_ledger(conn: Any, project: uuid.UUID, base: int) -> None:
    """The text reader has settled every photo but one in ten."""
    conn.execute(
        'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
        "SELECT %(base)s + g, %(p)s, 'text_reader', 1, CASE WHEN g %% 10 = 0 THEN 'pending' ELSE 'done' END "
        'FROM generate_series(1, %(n)s) g',
        {'p': project, 'base': base, 'n': AUTOMATION_ROWS},
    )


@seeded('claims')
def _confirmed_faces(conn: Any, project: uuid.UUID, base: int) -> None:
    conn.execute(
        'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, photo_key, '
        "subject_face_id, subject_entity_key) SELECT %(p)s, 'human', 'human', 'face_confirmed', 'face', "
        '%(base)s + g, gen_random_uuid(), %(base)s + 1 FROM generate_series(1, %(n)s) g',
        {'p': project, 'base': base, 'n': AUTOMATION_ROWS},
    )


@seeded('label_operations')
def _automation_operations(conn: Any, project: uuid.UUID, base: int) -> None:
    """The library keeps at most 6,000 operations; a rule's runs are a few of them."""
    conn.execute(
        'INSERT INTO label_operations (project_id, kind, status, params, created_by, created_at) '
        "SELECT %(p)s, CASE WHEN g %% 6 = 0 THEN 'automation_run' ELSE 'annotate' END, 'written', "
        "jsonb_build_object('rule_id', %(rule)s::text, 'action', 'archive'), 'human:library', "
        "now() - g * interval '1 minute' FROM generate_series(1, 6000) g",
        {'p': project, 'rule': str(AUTOMATION_RULE)},
    )


def _automation_params(conn: Any, project: uuid.UUID, keys: list[int]) -> dict[str, Any]:
    return {
        'project': project,
        'keys': keys,
        'lim': 1000,
        'rule': str(AUTOMATION_RULE),
        'action_id': 'act-1',
        'after': 50_000,
        'last': 60_000,
        'kind': 'text_reader',
        'n': 10_000,
    }


def _automation_plan(planner: Any, sql: Any, keys: list[int] | None = None) -> str:
    conn, params = planner
    project = params['p']
    found = app_explain(
        conn,
        'EXPLAIN ' + _psycopg(sql),
        _automation_params(conn, project, keys or list(range(50_001, 51_001))),
        project=project,
    )
    return '\n'.join(r[0] for r in found.fetchall())


def test_a1_the_candidates_probe_the_acted_rows_by_the_primary_key(planner) -> None:
    from src.db.repos import automation_runs as repo

    sql = repo.candidate_statement(
        ('s.project_id = :project',), trigger='text_read', action='set_favourite', entity_param=None
    )
    plan = _automation_plan(planner, sql)
    assert 'pk_automation_runs' in plan, plan
    for table in ('automation_runs', 'photo_state', 'analysis_ledger'):
        assert f'Seq Scan on {table}' not in plan, plan


def test_a2_the_cursor_is_read_by_its_primary_key(planner) -> None:
    from src.db.repos import automation_runs as repo

    plan = _automation_plan(planner, repo.READ_CURSOR_SQL.text)
    assert 'pk_automation_cursors' in plan, plan


def test_a3_the_window_reads_the_added_index_and_stops_at_its_limit(planner) -> None:
    from src.db.repos import automation_runs as repo

    plan = _automation_plan(planner, repo.KEYS_AFTER_SQL.text)
    assert 'ix_photo_state_added' in plan, plan
    assert 'Limit' in plan, plan
    assert 'Seq Scan on photo_state' not in plan, plan


def test_a3_the_first_open_ledger_row_uses_the_open_index(planner) -> None:
    from src.db.repos import automation_runs as repo

    plan = _automation_plan(planner, repo.FIRST_OPEN_SQL.text)
    assert 'ix_analysis_ledger_open' in plan, plan
    assert 'Seq Scan on analysis_ledger' not in plan, plan


def test_a3_the_confirmed_faces_walk_their_partial_index_in_order(planner) -> None:
    from src.db.repos import automation_runs as repo

    plan = _automation_plan(planner, repo.CONFIRMED_AFTER_SQL.text)
    assert 'ix_claims_face_confirmed' in plan, plan
    assert 'Limit' in plan, plan
    assert 'Seq Scan on claims' not in plan, plan


def test_ru_the_runs_of_a_rule_walk_the_recent_operations_index(planner) -> None:
    from src.db.repos import automation_runs as repo

    plan = _automation_plan(planner, repo.RUNS_SQL.text)
    assert 'ix_label_operations_recent' in plan or 'ix_label_operations_project_kind' in plan, plan
    assert 'Seq Scan on label_operations' not in plan, plan
