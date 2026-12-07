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
import re
import uuid
from typing import Any

import _library_query_seed as seed
import psycopg
import pytest
from _app_plan import app_explain
from _library9_frame import (
    assert_plan,
    explain,
    explain_sql as _explain,
    library_planner as _library_planner,
    make_planner,
    named as _named,
    psycopg_style as _psycopg,
    seeded_registry,
)
from _library_people_seed import seed_people
from _plan_seed import analyse
from _storage_seed import analyser

from src.db.queries.library_filter import LibraryScope
from src.db.repos import (
    jobs,
    jobs_reaper,
    library_people_reads as reads,
    library_photo_reads as reads_photo,
    library_stage_runs,
    queue_controls,
)
from src.domain.library_filter import LibraryFilterSpec
from src.services.library import query


# Measured seeds at -n 1, load 25-30: people_planner 430 s, planner 138 s, library_planner 118 s;
# 1,200 s is about three times the heaviest, so load cannot fake a red and a hung seed still ends.
SETUP_TIMEOUT_S = 1200
pytestmark = [pytest.mark.db, pytest.mark.timeout(SETUP_TIMEOUT_S)]

PERSONS = 30_000
PINNED_EVERY = 300
"""One person in 300 is pinned: a library pins a handful of people, not a tenth of them."""
SEEDED, seeded = seeded_registry()
_make_planner = make_planner(SEEDED)


@pytest.fixture(scope='module', name='planner')
def _planner(pg_module_own: Any) -> Any:
    """The frame in a database of its own: its hand-written keys (1..N and 1,000,001..) cannot meet the keys
    the people library or ``library_planner`` draw from the sequences in the module's ``pg``."""
    yield from _make_planner(pg_module_own)


library_planner = pytest.fixture(scope='module', name='library_planner')(_library_planner)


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


OTHER_LIBRARIES = 20_000
"""The libraries of a deployment besides the two of the frame: each keeps one snapshot row, so the table is
read by its key and never in sequence."""


@seeded('library_statistics')
def _statistics(conn: Any, project: uuid.UUID, base: int) -> None:
    conn.execute(
        "INSERT INTO library_statistics (project_id, body) VALUES (%(p)s, '{}'::jsonb)",
        {'p': project},
    )
    if base:
        conn.execute(
            "INSERT INTO library_statistics (project_id, body) SELECT gen_random_uuid(), '{}'::jsonb "
            'FROM generate_series(1, %(n)s)',
            {'n': OTHER_LIBRARIES},
        )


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


def assert_project_led_index_scan(
    conn: Any, params: dict[str, Any], statement: str, table: str, *, or_index: str = ''
) -> None:
    """The plan property, not an index name: ``table`` is read by an index scan whose condition leads with
    ``project_id`` (``uq_photos_image_id`` and ``ix_photos_project_photo`` both do, and the planner may pick
    either), or by ``or_index`` where the statement has a second good path (a BRIN on a date), and never by
    a sequential scan."""
    found = explain(conn, statement, params, project=params['p'])
    scans = rf'Index (Only )?Scan using \S+ on {table}\b|Bitmap Index Scan on \S+'
    led = re.search(scans, found) and re.search(r'Index Cond: \(project_id = ', found)
    assert led or (or_index and or_index in found), (
        f'no project-led index scan on {table}:\n{found}'
    )
    assert f'Seq Scan on {table}' not in found, found
    assert f'Parallel Seq Scan on {table}' not in found, found


def test_s1_the_snapshot_is_read_by_its_primary_key(planner) -> None:
    from src.db.repos.library_statistics import SNAPSHOT_SQL

    conn, params = planner
    statement = SNAPSHOT_SQL.text.replace(':project', '%(p)s')
    assert_plan(conn, params, statement, 'library_statistics', 'pk_library_statistics')


def test_s1_the_photo_bytes_use_the_project_index_and_no_sequential_scan(planner) -> None:
    from src.db.repos.library_statistics import PHOTO_BYTES_SQL

    conn, params = planner
    statement = (
        PHOTO_BYTES_SQL.text.replace(':project', '%(p)s')
        .replace(':uploaded', "'store/%%'")
        .replace(':folders', "'source_root/%%'")
    )
    assert_project_led_index_scan(conn, params, statement, 'photos')


def test_s1_the_heatmap_reads_the_last_365_days_through_an_index(planner) -> None:
    from src.db.repos.library_statistics import ADDED_DAYS_SQL

    conn, params = planner
    statement = (
        ADDED_DAYS_SQL.text.replace(':project', '%(p)s')
        .replace(':since', "now() - interval '365 days'")
        .replace(':zone', "'Europe/Lisbon'")
    )
    assert_project_led_index_scan(
        conn, params, statement, 'photos', or_index='ix_photos_created_brin'
    )


def test_s1_the_motion_and_raw_counts_use_the_project_index(planner) -> None:
    from src.db.repos.library_statistics import FILE_ROLES_SQL

    conn, params = planner
    statement = FILE_ROLES_SQL.text.replace(':project', '%(p)s')
    assert_plan(conn, params, statement, 'photo_files', 'ix_photo_files_project_id')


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
UTILITY_MEMBER_EVERY = 200
"""One photo in 200 is a member of each of the ten utility meanings (a screenshot, a document, a receipt...): five
photos in a hundred are utility photos, as in a library people shoot rather than scan."""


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


def test_an_album_rule_reads_the_albums_by_their_ids_and_the_memberships_through_an_index(
    library_planner,
) -> None:
    """The ``album`` rule field of the sentence parser's "keyword or album" rule (H026). The work is bounded,
    not the join shape: an ``or`` of two membership tests cannot be driven by one index, so the planner hashes
    each side once (the memberships of the named albums and of the keyword, read by ``entity_key``) and walks
    the timeline index under the ``Limit``; probing the memberships once per photo is the dearer plan here."""
    conn, project = library_planner
    rule = {
        'match': 'any',
        'rules': [
            {'field': 'album', 'op': 'in', 'value': [str(uuid.uuid4()), str(uuid.uuid4())]},
            {'field': 'keyword', 'op': 'contains_any', 'value': ['market']},
        ],
    }
    scope = LibraryScope(project_id=project, location_policy='store')
    built = query.build(scope, query.ListSpec(LibraryFilterSpec(), rule=rule))
    sql, params = built.statement('v', None, 201)
    plan = _explain(conn, sql, params)
    assert 'uq_entities_entity_id' in plan, plan
    assert 'ix_photo_state_taken' in plan, plan
    assert re.search(r'ix_membership_state_(subject|weight)', plan), plan
    assert 'Seq Scan on photo_state' not in plan, plan
    assert 'Seq Scan on membership_state' not in plan, plan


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
def test_utility_reads_the_memberships_of_the_utility_meanings_by_index(
    utility_library, value: bool
) -> None:
    """The utility test is one sub-plan of the rule (an ``OR`` with the metadata flag keeps it from becoming a
    join). The planner hashes it: the memberships of the few utility meanings are read once through an index
    of ``membership_state`` instead of being probed photo by photo. Either way the work is bounded by the
    utility members and the page walks the timeline index; nothing is read in sequence."""
    conn, project = utility_library
    plan = _rule_plan(conn, project, 'utility', value)
    assert 'ix_photo_state_taken' in plan, plan
    assert re.search(
        r'Index (Only )?Scan using (ix_membership_state_\w+|pk_membership_state)', plan
    ), plan
    assert 'Seq Scan on photo_state' not in plan, plan
    assert 'Seq Scan on membership_state' not in plan, plan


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
        "interval '1 hour', 'test', CASE WHEN mod(g, 1000) = 0 THEN now() - interval '2 days' END, "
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
    assert 'pk_jobs' in found, found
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
    compiled = (
        delete(Job)
        .where(Job.id.in_(ids))
        .compile(dialect=pg_dialect.dialect(), compile_kwargs={'render_postcompile': True})
    )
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


NAMED_EVERY = 3
"""One person in three carries a name (the people a library's owner has named); the rest are groups of faces
no one has looked at."""


def _count_and_name_people(conn: Any) -> None:
    """What the grouping job and the owner leave on a person: ``member_count`` (the faces it holds, which the
    people list filters on) and a name on one person in :data:`NAMED_EVERY`. The seed leaves both empty, so
    no person would be listed and the planner would be told so by the statistics."""
    conn.execute(
        'UPDATE entity_state e SET member_count = c.n FROM (SELECT person_entity_key, count(*) AS n '
        'FROM face_state WHERE person_entity_key IS NOT NULL GROUP BY 1) c '
        "WHERE e.entity_key = c.person_entity_key AND e.kind = 'person'"
    )
    conn.execute(
        "UPDATE entity_state SET name = 'Person ' || entity_key, name_key = 'person ' || entity_key "
        "WHERE kind = 'person' AND entity_key %% %s = 0",
        (NAMED_EVERY,),
    )


NEIGHBOUR_ENTITY_ROWS = 200_000
"""Rows of the neighbour's in ``entity_state``: a library is a small part of the table, as it is in a deployment."""


def _settle_entity_state(conn: Any, project: uuid.UUID) -> None:
    """Make ``entity_state`` the table a deployment reads: the library's 2,000 people are about one row in a
    hundred of it, stored in the people list's order, and the statistics describe that.

    The seed's two updates rewrite every person's row, so the library's rows end up scattered through a table
    of 6,000 rows, where a sequential scan costs about what the index does and the plan the test asserts
    depends on the statistics of the run (it flipped under ``-n 3``). The neighbour's padding makes the index
    the cheaper plan by cost, ``CLUSTER`` puts the rows in index order, and ``VACUUM ANALYZE`` writes the
    statistics and the visibility map the planner reads."""
    conn.execute('SET session_replication_role = replica')
    conn.execute(
        'INSERT INTO entity_state (entity_key, project_id, kind, state, revision, updated_at) '
        "SELECT 1000000000 + g, n.project_id, 'person', 'active', 1, now() "
        'FROM generate_series(1, %s) g CROSS JOIN '
        '(SELECT DISTINCT project_id FROM entity_state WHERE project_id <> %s LIMIT 1) n',
        (NEIGHBOUR_ENTITY_ROWS, project),
    )
    conn.execute('RESET session_replication_role')
    conn.execute('CLUSTER entity_state USING ix_entity_state_list')
    conn.execute('VACUUM ANALYZE entity_state')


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
        _count_and_name_people(conn)
        _settle_entity_state(conn, people.project)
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


def test_the_review_faces_count_reads_the_review_index_and_the_listed_people_by_index(
    people_planner,
) -> None:
    """The count walks the partial review index (the faces in review only) and stops at its cap. The listed
    people are read through an index too: the planner merges them with the faces in review (people sorted by
    key) or probes each by its key, whichever it prices lower; neither reads a table in sequence."""
    conn, params = people_planner
    statement = _psycopg(reads.review_faces_statement())
    plan = explain(conn, statement, params, project=params['p'])
    _assert_bounded(plan, probes='ix_face_state_review')
    assert 'pk_entity_state' in plan or 'ix_entity_state_list' in plan, plan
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


def test_the_faces_held_count_of_a_purge_reads_the_project_face_range_once(people_planner) -> None:
    """Both counts are one pass over the project's range of ``ix_faces_project_key`` (revision 0055); no
    other library's face is read. The neighbour holds twice the faces, so a walk of ``ix_faces_photo_key`` in
    full (the order ``count(DISTINCT photo_key)`` wants) or a scan of ``faces`` would read them."""
    conn, params = people_planner
    plan = explain(conn, _psycopg(reads._FACES_HELD), params, project=params['p'])
    assert 'ix_faces_project_key' in plan, plan
    assert plan.count('on faces') == 1, plan
    assert 'ix_faces_photo_key' not in plan, plan
    assert 'Seq Scan on faces' not in plan, plan
    assert 'Seq Scan on photos' not in plan, plan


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
    from src.db.repos.library_edited_copies import CANDIDATES_PER_PHOTO, CANDIDATES_SQL
    from src.domain.edited_copies import WINDOW_SECONDS

    conn, params = planner
    named = {
        **params,
        'project': params['p'],
        'keys': list(range(40_000, 40_200)),
        'window': WINDOW_SECONDS,
        'per_photo': CANDIDATES_PER_PHOTO,
    }
    found = explain(conn, _named(CANDIDATES_SQL), named, project=params['p'])
    assert 'ix_photo_state_taken' in found, found
    assert 'Seq Scan on photo_state' not in found, found
    assert 'Seq Scan on photo_capture' not in found, found


def _photos_index_cond(plan: str) -> str:
    """The ``Index Cond`` line of the scan of ``photos`` (the line after the scan node, the node's own)."""
    lines = plan.splitlines()
    for number, line in enumerate(lines):
        if re.search(r'Index (Only )?Scan using \w+ on photos p\b', line) or re.search(
            r'Bitmap Index Scan on (ix_photos_project_photo|pk_photos)\b', line
        ):
            conds = [x for x in lines[number + 1 : number + 4] if 'Index Cond:' in x]
            if conds:
                return conds[0]
    raise AssertionError(f'no index condition on photos:\n{plan}')


def test_zx_the_zip_reads_take_their_photos_by_primary_key(planner) -> None:
    """Statements of lane L-ZX: the totals, the capture order and the file facts of a zip's photos, each a
    set read on ``photo_key = ANY(:keys)`` (the photos' key probe). Row-level security's own filter is an ``OR`` the planner cannot
    turn into an index condition, so each statement names its project: the probe holds ``project_id`` and
    ``photo_key`` in its index condition (``ix_photos_project_photo``), not the key alone."""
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
        found = explain(
            conn,
            _named(statement),
            {**params, 'project': params['p'], 'keys': keys},
            project=params['p'],
        )
        assert 'Seq Scan on photos' not in found, found
        assert 'Seq Scan on photo_state' not in found, found
        cond = _photos_index_cond(found)
        assert 'project_id' in cond, f'the probe does not hold the project:\n{cond}\n{found}'
        assert 'photo_key' in cond, f'the probe does not hold the key:\n{cond}\n{found}'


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
    """Findings of a library: three in five are files that are not in it, one in five an original gone missing,
    one in five a leftover generated file; they lie under four roots. Half are open, a quarter dismissed, a
    quarter resolved. A run that sees one root again resolves that root's findings of one kind, a part of the
    table."""
    conn.execute(
        'INSERT INTO library_health_findings (project_id, kind, path, dismissed_at, resolved_at) '
        "SELECT %(p)s, (ARRAY['unknown_file', 'unknown_file', 'unknown_file', 'missing_original', "
        "'orphan_derived'])[1 + g %% 5], "
        "'source/' || (ARRAY['photos', 'archive', 'phone', 'scans'])[1 + (g / 4) %% 4] || '/' || g, "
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
    assert_project_led_index_scan(conn, params, _health(H1_COUNT_SQL), 'photos')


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


def test_f4_the_walk_of_named_photos_reaches_the_faces_by_index(people_planner) -> None:
    """The export's walk: the next photos with a confirmed named face, a page by key. The planner reads the
    cheaper side: the faces in photo order when many are named, the named people's faces first (then sorted)
    when few are; both reach ``faces`` by an index and never scan it."""
    from src.db.repos import face_regions

    conn, params = people_planner
    named = {'project': params['p'], 'after': 0, 'limit': 512}
    plan = explain(conn, _named(face_regions.NAMED_PHOTOS), named, project=params['p'])
    assert 'ix_faces_photo_key' in plan or 'pk_faces' in plan, plan
    assert 'Seq Scan on faces' not in plan, plan
    assert 'Seq Scan on face_state' not in plan, plan
    assert 'Limit' in plan, plan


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


COLOUR_PHOTOS = 100_000
BLUE = 7
"""The palette index of blue (``src.domain.colours``). The seeded colours: brown (10) on one photo in 200, red (3)
with blue on one in ten, blue alone on one more in three, grey (2) on the rest."""


@seeded('photo_signals')
def _coloured_photos(conn: Any, project: uuid.UUID, base: int) -> None:
    """A signals row for each of the 100,000 photos ``_located_photos`` writes (keys ``base + g``); every
    5,000th is not read yet (20 a project: the rare set the count walks)."""
    conn.execute(
        'INSERT INTO photo_signals (photo_key, project_id, analyser_id, sharpness, colours_read) '
        'SELECT %(base)s + g, %(p)s, %(a)s, 30, g %% 5000 <> 0 FROM generate_series(1, %(n)s) g',
        {'p': project, 'base': base, 'n': COLOUR_PHOTOS, 'a': analyser(conn)},
    )


@seeded('photo_colours')
def _colour_rows(conn: Any, project: uuid.UUID, base: int) -> None:
    """The colour rows of the photos that are read: the strengths repeat every 997 photos, so the list of a
    colour has ties for its keyset to break."""
    conn.execute(
        'INSERT INTO photo_colours (project_id, photo_key, colour, strength) '
        'SELECT %(p)s, %(base)s + g, c, ((g %% 997) + 1) / 1000.0 FROM generate_series(1, %(n)s) g, '
        'LATERAL unnest(CASE WHEN g %% 200 = 0 THEN ARRAY[10] WHEN g %% 10 = 0 THEN ARRAY[3, 7] '
        'WHEN g %% 3 = 0 THEN ARRAY[7] ELSE ARRAY[2] END) AS c WHERE g %% 5000 <> 0',
        {'p': project, 'base': base, 'n': COLOUR_PHOTOS},
    )


def _compiled(
    project: uuid.UUID, spec: query.ListSpec, after: Any = None
) -> tuple[str, dict[str, Any]]:
    """The first segment of ``spec``'s page after ``after``, as the driver binds it."""
    scope = LibraryScope(project_id=project, location_policy='store')
    sql, bound = query.build(scope, spec).statement('v', after, 100)
    return re.sub(r'(?<!:):(\w+)', r'%(\1)s', sql), bound


def test_c1_the_colour_filter_reads_the_colour_rows_by_index_never_by_scan(planner) -> None:
    """Statement C1: the filter ``colour`` compiles to ``photo_id IN (SELECT ... FROM photo_colours WHERE
    project_id = :p AND colour = ANY(:wanted))``. As the application role (``colour = ANY`` is an ``int2``
    equality, leakproof) it reads ``photo_colours`` through its project-and-colour index or primary key, for
    a rare colour and a common one, and never scans it."""
    conn, params = planner
    for names in (('brown',), ('red',), ('red', 'blue')):
        sql, bound = _compiled(params['p'], query.ListSpec(LibraryFilterSpec(colour=names)))
        found = explain(conn, sql, bound, project=params['p'])
        assert 'photo_colours' in found, found
        assert 'ix_photo_colours_strength' in found or 'pk_photo_colours' in found, found
        assert 'Seq Scan on photo_colours' not in found, found
        assert 'Parallel Seq Scan on photo_colours' not in found, found


def test_c1b_the_ranked_list_of_a_colour_walks_the_strength_index_with_no_sort(planner) -> None:
    """Statement C1b: the list of one colour joins ``photo_colours`` on its project and colour and orders by
    ``strength DESC, photo_key DESC``, which is ``ix_photo_colours_strength`` read forwards: no sort node,
    the first page, a page after a cursor and one deep in the list alike (a keyset, never an OFFSET)."""
    conn, params = planner
    spec = query.ListSpec(LibraryFilterSpec(), 'colour', order_key=BLUE)
    for after in (None, [0.5, 40_000], [0.001, 3]):
        sql, bound = _compiled(params['p'], spec, after)
        found = explain(conn, sql, bound, project=params['p'])
        assert 'ix_photo_colours_strength' in found, found
        assert 'Sort' not in found, found
        assert 'Seq Scan on photo_colours' not in found, found
        assert 'Seq Scan on photo_state' not in found, found


def test_c1b_the_count_of_a_colour_list_stops_at_the_cap_on_the_same_index(planner) -> None:
    """The first page counts the list to the cap (``capped_count_sql`` over the order's join). The work is
    bounded, not the join shape: the colour side is read through ``ix_photo_colours_strength`` (never a scan
    of ``photo_colours``) and a ``Limit`` stops the count at the cap. At the 100,000-photo seed the planner
    hashes the colour rows (29,614 read, cost 7,311) against one scan of ``photo_state`` (74,840 rows), which
    is cheaper than 10,001 primary-key probes there; the switch to a nested loop is estimated at about
    300,000 photos. So the total rows read are bounded by the project's photos, not by a walk per photo."""
    from src.db.queries.library_filter import capped_count_sql
    from src.domain.list_totals import TOTAL_CAP

    conn, params = planner
    scope = LibraryScope(project_id=params['p'], location_policy='store')
    built = query.build(scope, query.ListSpec(LibraryFilterSpec(), 'colour', order_key=BLUE))
    sql = capped_count_sql(built.where, cap_param='cap_plus', joins=built.joins)
    found = explain(
        conn,
        re.sub(r'(?<!:):(\w+)', r'%(\1)s', sql),
        {**built.params, 'cap_plus': TOTAL_CAP + 1},
        project=params['p'],
    )
    assert 'ix_photo_colours_strength' in found, found
    assert 'Seq Scan on photo_colours' not in found, found
    limit = re.search(r'Limit[^\n]*rows=(\d+)', found)
    assert limit, found
    assert int(limit.group(1)) == TOTAL_CAP + 1, found
    read = re.findall(r'Scan [^\n]* on (?:photo_state|photo_colours)\b[^\n]*rows=(\d+)', found)
    assert read, found
    assert sum(int(n) for n in read) <= 2 * COLOUR_PHOTOS, found


def test_c1_the_photos_without_colours_are_counted_from_the_project_index(planner) -> None:
    """The count behind ``GET {L}/colours`` at the cap production sends (100,001): it walks
    ``ix_photo_signals_no_colours`` (the rare NULL rows) and probes ``photo_state`` by primary key. The rows
    it reads are the handful that lack colours, never the project's 100,000 photos (audit F1, F2)."""
    import re as _re

    from src.db.repos import library_colours
    from src.services.library.colours import WITHOUT_COLOURS_CAP

    conn, params = planner
    statement = re.sub(r'(?<!:):(\w+)', r'%(\1)s', library_colours.WITHOUT_COLOURS_SQL)
    found = explain(
        conn,
        statement,
        {'col_project': params['p'], 'col_cap': WITHOUT_COLOURS_CAP + 1},
        project=params['p'],
    )
    assert 'ix_photo_signals_no_colours' in found, found
    assert 'Seq Scan on photo_signals' not in found, found
    assert 'Seq Scan on photo_state' not in found, found
    assert 'pk_photo_signals' not in found, found
    read = _re.search(r'ix_photo_signals_no_colours[^\n]*rows=(\d+)', found)
    assert read, found
    assert int(read.group(1)) <= 1_000, found


# --- lane L-MP, part 1: the lines of a photo -----------------------------------------------------------

TEXT_PHOTOS = 20_000


@seeded('text_lines')
def _text_lines(conn: Any, project: uuid.UUID, base: int) -> None:
    """Three whole-photo lines on each of 20,000 photos (keys ``base + 1`` up)."""
    conn.execute(
        'INSERT INTO text_lines (project_id, photo_key, item_key, analyser_id, seq, text, box_norm) '
        "SELECT %(p)s, %(base)s + g, NULL, 1, s, 'line ' || s, ARRAY[0.1, 0.1 + s * 0.2, 0.5, 0.2 + s * 0.2]::real[] "
        'FROM generate_series(1, %(n)s) g, generate_series(0, 2) s',
        {'p': project, 'base': base, 'n': TEXT_PHOTOS},
    )


@seeded('items')
def _text_items(conn: Any, project: uuid.UUID, base: int) -> None:
    conn.execute(
        'INSERT INTO items (item_key, project_id, photo_key, crop_id) OVERRIDING SYSTEM VALUE '
        'SELECT %(base)s + 5000000 + g, %(p)s, %(base)s + g, gen_random_uuid() '
        'FROM generate_series(1, %(n)s) g',
        {'p': project, 'base': base, 'n': TEXT_PHOTOS},
    )


@seeded('box_state')
def _text_boxes(conn: Any, project: uuid.UUID, base: int) -> None:
    conn.execute(
        'INSERT INTO box_state (project_id, item_key, box_id, bbox, state, ordinal) '
        "SELECT %(p)s, %(base)s + 5000000 + g, 'b0', ARRAY[0.4, 0.4, 0.9, 0.9]::real[], 'accepted', 0 "
        'FROM generate_series(1, %(n)s) g',
        {'p': project, 'base': base, 'n': TEXT_PHOTOS},
    )


@pytest.mark.parametrize('hide', [False, True])
def test_ct1_the_lines_of_a_photo_use_the_photo_index_and_the_boxes_of_its_items(
    planner, hide: bool
) -> None:
    conn, params = planner
    named = {'key': 1234, 'project': params['p'], 'hide': hide, 'share': 0.5, 'cap': 128}
    plan = explain(conn, _named(reads_photo.TEXT_LINES_SQL), named, project=params['p'])
    assert 'ix_text_lines_photo_key' in plan, plan
    assert 'Seq Scan on text_lines' not in plan, plan
    assert 'Seq Scan on items' not in plan, plan
    assert 'Seq Scan on box_state' not in plan, plan
