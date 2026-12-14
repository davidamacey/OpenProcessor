"""Plans of lane L-C7b's statements, B2 to B7 (pending the wave run: PostgreSQL 18, a library of 100,000 photos).

Each statement is read from the module that sends it (``src/db/repos/meaning_reads.py``,
``meaning_writes.py`` and ``vector_stream.py``), so a changed query is the one planned. The library has a
frame vector table made by the product's DDL (one vector per photo), 40 meanings with their edges, 300
events of 100 photos each with a row for every meaning, and the rows the guards read: a detection and an
OCR line on every photo and a face on every second one. Every case names the index it must use (``a|b``:
either) and no plan holds a sequential scan of a large table. B1 is ``photos_needing`` (its plan test
exists) and B5 is ``record_ledger`` (the ledger's primary key).
"""

from __future__ import annotations

import datetime as dt
import re
from typing import Any

import _library_query_seed as seed
import psycopg
import pytest
from _app_plan import app_explain
from _plan_seed import analyse
from _site_plan import assert_plan, plan_of_call
from _storage_seed import analyser

from scripts.bench import _eval_keep_out as keep_out_eval
from src.db import vector_ddl
from src.db.repos import (
    event_judge_work as judging,
    meaning_reads as reads,
    meaning_writes as writes,
)
from src.db.repos.vector_stream import frame_stream_sql, vectors_by_keys_sql


pytestmark = pytest.mark.db

MEANINGS = 40
EVENTS = 300
EVENT_SIZE_EVERY = 1000
"""An event holds the photos whose key plus its number is a multiple of this: 100 of the 100,000."""
DIM = 64
BATCH = 1_000
BACKLOG_EVERY = 1
"""One photo in this many has an open judging row. Every one: the most a library can hold (the events job
opens one row per changed event, so a real backlog is the event count), 100,000 rows against the page of
:data:`BATCH` a close reads."""
MEMBERS_OF_ENTITY = 'pk_membership_state|ix_membership_state_weight|ix_membership_state_position'
"""The indexes that hold ``(entity_key, ..., subject_key)`` of a photo member: any of them answers the
members of one entity without the table."""


def _psycopg(statement: Any) -> str:
    """The text of a bound ``text()`` statement with psycopg placeholders."""
    return re.sub(r'(?<!:):(\w+)', r'%(\1)s', str(statement))


def _inner(copy: str) -> str:
    return copy[len('COPY (') : copy.rindex(') TO STDOUT')]


@pytest.fixture(scope='module')
def planner(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = seed.seed_library_query(conn)
        meaning = analyser(conn, 'meanings', 'meaning_set', '1')
        detector = analyser(conn, 'detector', 'meanings-plan')
        face = analyser(conn, 'face_detector', 'meanings-plan')
        found = conn.execute('SELECT lock_key FROM projects WHERE id = %s', (project,)).fetchone()
        assert found is not None
        lock_key = found[0]
        for statement in vector_ddl.create_statements(
            lock_key, 'frame', 'meaning_plan', DIM, app_role=pg.settings.user('app')
        ):
            conn.execute(statement)
        table = vector_ddl.qualified(lock_key, 'frame', 'meaning_plan')
        with seed.seed.unchecked_loading(conn):
            conn.execute(
                f'INSERT INTO {table} (subject_key, project_id, embedding) '  # nosec B608  built by the DDL
                'SELECT photo_key, project_id, array_fill(0.1::real, ARRAY[%s])::halfvec '
                'FROM photos WHERE project_id = %s ORDER BY photo_key',
                (DIM, project),
            )
            for kind, count in (('meaning', MEANINGS), ('event', EVENTS)):
                conn.execute(
                    'INSERT INTO entities (project_id, kind, analyser_id) '
                    'SELECT %s, %s, %s FROM generate_series(1, %s)',
                    (project, kind, meaning, count),
                )
            conn.execute(
                'INSERT INTO entity_state (entity_key, project_id, kind, name, name_key, state, '
                'member_count, revision, updated_at) SELECT entity_key, project_id, kind, '
                "'e' || entity_key, 'e' || entity_key, 'active', 100, 1, now() FROM entities "
                "WHERE project_id = %s AND kind IN ('meaning', 'event')",
                (project,),
            )
            conn.execute(
                'UPDATE entities SET machine_name = kind || entity_key WHERE project_id = %s '
                "AND kind IN ('meaning', 'event')",
                (project,),
            )
            conn.execute(
                'INSERT INTO meaning_details (entity_key, project_id, meaning_kind, mode, active, '
                "document_revision) SELECT entity_key, project_id, 'theme', 'photo', true, 1 "
                "FROM entities WHERE project_id = %s AND kind = 'meaning'",
                (project,),
            )
            for kind in ('meaning', 'event'):
                conn.execute(
                    'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, '
                    "source, weight) SELECT m.entity_key, p.project_id, 'photo', p.photo_key, "
                    "'machine', 0.3 FROM (SELECT entity_key, row_number() OVER (ORDER BY entity_key) "
                    'AS i FROM entities WHERE project_id = %s AND kind = %s) m '
                    'JOIN photos p ON p.project_id = %s AND (p.photo_key + m.i) %% %s = 0',
                    (project, kind, project, EVENT_SIZE_EVERY if kind == 'event' else 20),
                )
            conn.execute(
                'INSERT INTO entity_edges (entity_key, project_id, subject_kind, subject_key, '
                "analyser_id, weight) SELECT m.entity_key, m.project_id, 'photo', m.subject_key, %s, "
                'm.weight FROM membership_state m JOIN entities e ON e.entity_key = m.entity_key '
                "WHERE m.project_id = %s AND e.kind = 'meaning'",
                (meaning, project),
            )
            conn.execute(
                'INSERT INTO meaning_keep_out (photo_key, entity_key, project_id, score) '
                'SELECT p.photo_key, m.entity_key, p.project_id, 0.15 FROM (SELECT entity_key, '
                'row_number() OVER (ORDER BY entity_key) AS i FROM entities WHERE project_id = %s '
                "AND kind = 'meaning' ORDER BY entity_key LIMIT 5) m "
                'JOIN photos p ON p.project_id = %s AND (p.photo_key + m.i) %% 40 = 1',
                (project, project),
            )
            conn.execute(
                'INSERT INTO event_meanings (entity_key, meaning_entity_key, project_id, score, share, '
                'analyser_id) SELECT e.entity_key, m.entity_key, %s, 0.3, 0.6, %s '
                "FROM (SELECT entity_key FROM entities WHERE project_id = %s AND kind = 'event') e "
                "CROSS JOIN (SELECT entity_key FROM entities WHERE project_id = %s AND kind = 'meaning') m",
                (project, meaning, project, project),
            )
            conn.execute(
                'INSERT INTO detections (project_id, photo_key, item_key, analyser_id, bbox, class_name) '
                "SELECT project_id, photo_key, item_key, %s, '{0,0,1,1}', 'cat' FROM items "
                'WHERE project_id = %s',
                (detector, project),
            )
            conn.execute(
                'INSERT INTO text_lines (project_id, photo_key, item_key, analyser_id, seq, text, '
                "box_norm) SELECT project_id, photo_key, NULL, %s, 0, 'line', '{0.1,0.1,0.5,0.2}' "
                'FROM photos WHERE project_id = %s',
                (detector, project),
            )
            conn.execute(
                'INSERT INTO faces (project_id, photo_key, face_id, analyser_id, bbox, landmarks, '
                "det_score) SELECT project_id, photo_key, gen_random_uuid(), %s, '{0.1,0.1,0.3,0.3}', "
                "'{0,0,0,0,0,0,0,0,0,0}', 0.9 FROM photos WHERE project_id = %s AND photo_key %% 2 = 0",
                (face, project),
            )
            conn.execute(
                'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
                "SELECT photo_key, project_id, 'meanings', %s, 'done' FROM photos WHERE project_id = %s",
                (meaning, project),
            )
            conn.execute(
                'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
                "SELECT photo_key, project_id, 'event_meanings', %s, 'pending' FROM photos "
                'WHERE project_id = %s AND photo_key %% %s = 0',
                (meaning, project, BACKLOG_EVERY),
            )
        analyse(
            conn,
            'analysis_ledger',
            'entities',
            'entity_state',
            'meaning_details',
            'membership_state',
            'entity_edges',
            'event_meanings',
            'meaning_keep_out',
            'detections',
            'text_lines',
            'faces',
            'photo_capture',
            table,
        )
        photos = [
            r[0]
            for r in conn.execute(
                'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT %s',
                (project, BATCH),
            )
        ]

        def keys_of(kind: str) -> list[int]:
            found = conn.execute(
                'SELECT entity_key FROM entities WHERE project_id = %s AND kind = %s ORDER BY entity_key',
                (project, kind),
            )
            return [r[0] for r in found]

        yield (
            conn,
            {
                'project': project,
                'stream_project': project,
                'stream_after': 0,
                'stream_limit': BATCH,
                'keys': photos,
                'photos': photos,
                'kind': judging.KIND,
                'after': 0,
                'n': BATCH,
                'seen': [dt.datetime.now(dt.UTC)] * len(photos),
                'stream_keys': photos,
                'names': ['cat', 'dog', 'bird', 'horse'],
                'events': keys_of('event')[:200],
                'meanings': keys_of('meaning'),
                'entities': [keys_of('meaning')[0]] * 10,
                'analysers': [meaning] * 10,
            },
            table,
        )


def explain(conn: Any, statement: str, params: dict[str, Any]) -> str:
    return '\n'.join(r[0] for r in app_explain(conn, 'EXPLAIN ' + statement, params).fetchall())


def _cases(table: str) -> tuple[tuple[str, str, tuple[str, ...], str], ...]:
    return (
        ('B2 vectors by key', '_pkey', (table,), _psycopg(_inner(vectors_by_keys_sql(table)))),
        ('B2 frame stream', '_pkey', (table,), _psycopg(_inner(frame_stream_sql(table)))),
        ('stored meanings', 'ix_entity_state_list', ('entity_state',), _psycopg(reads._STORED)),
        ('B3 classes', 'ix_detections_photo_key', ('detections',), _psycopg(reads._GUARD_CLASSES)),
        (
            'B3 camera make',
            'pk_photo_capture|photo_capture_pkey',
            ('photo_capture',),
            _psycopg(reads._GUARD_MAKE),
        ),
        ('B3 text area', 'ix_text_lines_photo_key', ('text_lines',), _psycopg(reads._GUARD_TEXT)),
        (
            'B3 text read',
            'pk_analysis_ledger|analysis_ledger_pkey',
            ('analysis_ledger',),
            _psycopg(reads._GUARD_TEXT_READ),
        ),
        ('B3 faces', 'ix_faces_photo_key', ('faces',), _psycopg(reads._GUARD_FACES)),
        (
            'B4 existing edges',
            'ix_entity_edges_subject',
            ('entity_edges',),
            _psycopg(writes._EXISTING),
        ),
        # the join key of a delete is the whole primary key; the planner probes the subject index instead
        # (at most one edge per meaning of the photo) and filters the rest, which is as bounded
        (
            'B4 delete edges',
            'pk_entity_edges|ix_entity_edges_subject',
            ('entity_edges',),
            _psycopg(writes._DELETE),
        ),
        (
            'B4b existing keep-out rows',
            'pk_meaning_keep_out',
            ('meaning_keep_out',),
            _psycopg(writes._KEEP_OUT_EXISTING),
        ),
        (
            'B4b delete keep-out rows',
            'pk_meaning_keep_out',
            ('meaning_keep_out',),
            _psycopg(writes._KEEP_OUT_DELETE),
        ),
        (
            'B6 events of photos',
            'ix_membership_state_subject',
            ('membership_state',),
            _psycopg(reads._EVENTS_OF),
        ),
        # the members of the batch's events and of the group meanings, both read by entity key on the
        # weight index (it holds the subject key); the planner joins them by hash, never by a table scan
        (
            'B6 members that match alone',
            'pk_membership_state|ix_membership_state_subject|ix_membership_state_weight',
            ('membership_state',),
            _psycopg(reads._ALONE),
        ),
        (
            'B6 event means',
            MEMBERS_OF_ENTITY,
            ('membership_state', table),
            _psycopg(reads.event_means_sql(table)),
        ),
        (
            'judging rows waiting',
            'ix_analysis_ledger_open',
            ('analysis_ledger',),
            _psycopg(judging._WAITING),
        ),
        # the statement closes only open rows (state <> 'done'), exactly the partial index's predicate, so
        # the open-rows index is the smaller one that holds (project, kind, photo_key); the primary key
        # would also hold rows the statement never touches
        (
            'judging rows closed',
            'ix_analysis_ledger_open',
            ('analysis_ledger',),
            _psycopg(judging._CLOSE),
        ),
        (
            'B7 stored event matches',
            'pk_event_meanings',
            ('event_meanings',),
            _psycopg(writes._EVENT_EXISTING),
        ),
        (
            'B7 delete event matches',
            'pk_event_meanings',
            ('event_meanings',),
            _psycopg(writes._EVENT_DELETE),
        ),
    )


# the names of the cases, for the parametrize ids (the table is a fixture value)
NAMES = [c[0] for c in _cases('vec.v1_f_plan')]


@pytest.mark.parametrize('n', range(len(NAMES)), ids=NAMES)
def test_each_statement_uses_its_index_and_never_scans_its_large_table(planner, n: int) -> None:
    conn, params, table = planner
    case, index, tables, statement = _cases(table)[n]
    plan = explain(conn, statement, params)
    assert any(i in plan for i in index.split('|')), f'{case}: none of {index} is used:\n{plan}'
    for large in tables:
        assert f'Seq Scan on {large.split(".", 1)[-1]}' not in plan, f'{case}:\n{plan}'


def test_closing_a_page_of_judging_rows_probes_by_photo_key_whatever_the_backlog(planner) -> None:
    """With every photo open (100,000 rows) the close costs its page: one probe of the open-rows index
    per photo of the page, never a read of the backlog."""
    conn, params, _table = planner
    plan = explain(conn, _psycopg(judging._CLOSE), params)
    assert 'photo_key = s.k' in plan, plan
    assert 'Seq Scan on analysis_ledger' not in plan, plan


def test_the_short_slot_read_of_newest_waiting_photos_is_bounded_by_its_window(planner) -> None:
    """The incremental tick asks every ten minutes: the newest photos by the project key index, each
    probed in the vector table and the ledger by primary key, whatever the library holds."""
    from src.db.repos import analysers
    from src.services.library.meanings import build

    conn, params, table = planner
    given = {**params, 'kind': 'meanings', 'analyser': 1, 'n': build.NEWEST_WINDOW}
    plan = explain(conn, _psycopg(analysers.newest_waiting_sql(table)), given)
    assert 'ix_photos_project_photo' in plan, plan
    assert 'pk_analysis_ledger' in plan or 'analysis_ledger_pkey' in plan, plan
    for large in ('photos', 'analysis_ledger', table.split('.', 1)[-1]):
        assert f'Seq Scan on {large}' not in plan, plan


def test_the_class_guard_reads_the_largest_box_share_of_each_class(planner) -> None:
    """A class's share is its largest box over the frame: a dog with a big and a small box answers the big one."""
    conn, params, _table = planner
    found = conn.execute(
        'SELECT photo_key, item_key FROM items WHERE project_id = %s ORDER BY photo_key LIMIT 1',
        (params['project'],),
    ).fetchone()
    assert found is not None
    photo, item = found
    for name, box in (('guard-big', '{0.1,0.1,0.3,0.4}'), ('guard-small', '{0.0,0.0,0.1,0.1}')):
        conn.execute(
            'INSERT INTO detections (project_id, photo_key, item_key, analyser_id, bbox, class_name) '
            "VALUES (%s, %s, %s, %s, %s, 'dog')",
            (params['project'], photo, item, analyser(conn, 'detector', name), box),
        )
    rows = conn.execute(_psycopg(reads._GUARD_CLASSES), {**params, 'keys': [photo]}).fetchall()
    shares = {r[1]: r[2] for r in rows}
    assert shares['cat'] == 1.0
    assert shares['dog'] == pytest.approx(0.06, abs=1e-5)  # 0.2 x 0.3, not the 0.01 box
    assert len(rows) == 2


def test_the_text_read_guard_returns_only_photos_whose_text_reader_row_is_done(planner) -> None:
    """The ledger row of the text branch is what tells "read, no text" from "not read"."""
    conn, params, _table = planner
    photos = [
        r[0]
        for r in conn.execute(
            'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT 3',
            (params['project'],),
        )
    ]
    reader = analyser(conn, 'text_reader', 'text-read-plan')
    for photo, state in zip(photos[:2], ('done', 'failed'), strict=True):
        conn.execute(
            'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
            "VALUES (%s, %s, 'text_reader', %s, %s)",
            (photo, params['project'], reader, state),
        )
    rows = conn.execute(_psycopg(reads._GUARD_TEXT_READ), {**params, 'keys': photos}).fetchall()
    assert [r[0] for r in rows] == [photos[0]]


def test_the_keep_out_union_row_reads_the_photos_by_index_and_the_keep_out_table_once_as_the_app_role(
    planner,
) -> None:
    """``keep_out_union`` (lane L-MF) reads 5,000 photos of the judged truth per statement: the photos by
    their project and image id, ``photo_state`` by its key, the membership, keep-out and ledger tables by
    their keys. It answers every photo asked for, with the keep-out the created-output rule gives.

    The planner runs the ``NOT EXISTS`` over ``meaning_keep_out`` as one hashed subplan per statement (a scan
    of its 12,500 rows, cost about 300 of the plan's 6,782) rather than a probe per photo (about 15,000): the
    work is one read of the table per 5,000-photo batch. So the test asserts what bounds the work: the photos
    and the other large tables by index, and ``meaning_keep_out`` read at most once in the statement."""
    conn, params, _table = planner
    ids = [
        r[0].hex
        for r in conn.execute(
            'SELECT image_id FROM photos WHERE project_id = %s ORDER BY photo_key LIMIT %s',
            (params['project'], keep_out_eval.BATCH),
        )
    ]
    given = {'project': str(params['project']), 'ids': ids}
    plan = explain(conn, keep_out_eval.STATEMENT, given)
    assert 'uq_photos_image_id' in plan, plan
    for large in ('photos', 'photo_state', 'membership_state', 'analysis_ledger'):
        assert f'Seq Scan on {large}' not in plan, plan
    assert len(re.findall(r'on meaning_keep_out\b', plan)) <= 1, plan
    rows = conn.execute(keep_out_eval.STATEMENT, given).fetchall()
    assert len(rows) == len(ids)
    assert all(analysed for _, analysed, _ in rows)
    assert {kept for _, _, kept in rows} == {True, False}


def test_the_event_means_function_reads_the_members_by_entity_key_and_each_vector_by_key(
    planner,
) -> None:
    conn, params, table = planner
    plan = plan_of_call(
        conn,
        lambda s: reads.event_means(s, params['project'], table, [1, 2, 3]),
        project=params['project'],
    )
    assert_plan(
        plan, (MEMBERS_OF_ENTITY,), never_scanned=('membership_state', table.split('.', 1)[-1])
    )
