"""Plan tests of the statements of chapter 12 (prints and books), run as the application role.

Each lane appends one function per statement it adds, with its own imports
(``tests/db/_app_plan.py``; the pattern of ``tests/db/test_events_cursor.py``).

The frame (pending the wave run: PostgreSQL 18): a project beside a neighbour that holds as many rows, each table
loaded by a function registered with ``@seeded`` (one ``generate_series`` statement per table, with the
foreign-key triggers off, the rows consistent), every table analysed, the planner on its defaults. A lane that
adds a statement appends a loader for the rows it needs and one test function that explains the statement and
asserts the index it names and no sequential scan of its table; it edits nothing above its own lines.

Statements P1 to P5 are the repository's own constants (``src.db.repos.print_documents``): the list of documents,
one document by wire id, the members of a set of documents, the documents that hold a set of photos and the
newest output of a document.
"""

from __future__ import annotations

import datetime as dt
import re
import uuid
from collections.abc import Callable
from typing import Any

import _library_query_seed as seed
import psycopg
import pytest
from _app_plan import app_explain
from _library9_frame import advance_identities
from _plan_seed import analyse
from _research_seed import make_project
from _site_plan import assert_plan, plan_of, plan_of_call
from _storage_seed import scalar
from fixtures.seed_cache import Seed, seed_handle
from sqlalchemy import text

from src.db.repos import print_documents, print_outputs, print_source_reads
from src.db.repos.library_place_reads import PHOTO_TOWNS_SQL
from src.db.repos.person_details import BIRTHDAYS_IN_MONTHS_SQL


pytestmark = pytest.mark.db

DOCUMENTS = 50_000
WITH_PHOTOS = 20_000
PHOTOS_PER_DOCUMENT = 8
WITH_OUTPUTS = 20_000
OUTPUTS_PER_DOCUMENT = 3
SEEDED: list[tuple[str, Callable[[Any, uuid.UUID, int], None]]] = []
"""``(table, loader)``: ``loader(conn, project, base)`` writes the project's rows, keys above ``base``."""


def seeded(table: str) -> Callable[[Callable[[Any, uuid.UUID, int], None]], Callable[..., None]]:
    def register(loader: Callable[[Any, uuid.UUID, int], None]) -> Callable[..., None]:
        SEEDED.append((table, loader))
        return loader

    return register


def _print_key(g: str) -> str:
    """The key of document ``g`` of a project: the project's documents take the even keys and its neighbour's the
    odd ones, as the keys of a deployment's documents interleave (a walk of the primary key meets the neighbour's
    rows as often as its own)."""
    return f'(2 * {g} + least(%(base)s, 1))'


@seeded('print_documents')
def _documents(conn: Any, project: uuid.UUID, base: int) -> None:
    """Documents of the five kinds, one in ten failed, the rest drafts."""
    conn.execute(
        'INSERT INTO print_documents (print_key, project_id, kind, title, source_kind, source_body, '
        'profile_id, page_size_id, options, layout, state, n_photos) OVERRIDING SYSTEM VALUE '
        f"SELECT {_print_key('g')}, %(p)s, (ARRAY['book', 'calendar', 'prints', 'collage', 'contact_sheet'])[1 + mod(g, 5)], "
        "'Title ' || g, 'album', '{}', 'office', 'a4', '{}', '{}', "
        "CASE WHEN mod(g, 10) = 0 THEN 'failed' ELSE 'draft' END, %(per)s "
        'FROM generate_series(1, %(n)s) g',
        {'p': project, 'base': base, 'n': DOCUMENTS, 'per': PHOTOS_PER_DOCUMENT},
    )


@seeded('print_members')
def _members(conn: Any, project: uuid.UUID, base: int) -> None:
    """Eight photos in each of the first 20,000 documents."""
    conn.execute(
        'INSERT INTO print_members (print_key, photo_key, project_id) '
        f'SELECT {_print_key("d")}, %(base)s + d * 100 + j, %(p)s '
        'FROM generate_series(1, %(docs)s) d CROSS JOIN generate_series(1, %(per)s) j',
        {'p': project, 'base': base, 'docs': WITH_PHOTOS, 'per': PHOTOS_PER_DOCUMENT},
    )


@seeded('print_outputs')
def _outputs(conn: Any, project: uuid.UUID, base: int) -> None:
    """Three outputs (a superseded PDF, the newest PDF and a zip) in each of the first 20,000 documents."""
    conn.execute(
        'INSERT INTO print_outputs (output_key, project_id, print_key, layout_revision, media, status, '
        'created_at) OVERRIDING SYSTEM VALUE '
        f"SELECT %(base)s + (d - 1) * %(per)s + j, %(p)s, {_print_key('d')}, j, CASE WHEN j = 3 THEN 'zip' ELSE 'pdf' END, "
        "'done', now() - (%(per)s - j) * interval '1 hour' "
        'FROM generate_series(1, %(docs)s) d CROSS JOIN generate_series(1, %(per)s) j',
        {'p': project, 'base': base, 'docs': WITH_OUTPUTS, 'per': OUTPUTS_PER_DOCUMENT},
    )


@seeded('text_lines')
def _text_lines(conn: Any, project: uuid.UUID, base: int) -> None:
    """Three whole-photo lines on each of 20,000 photos (keys ``base + 1`` up)."""
    conn.execute(
        'INSERT INTO text_lines (project_id, photo_key, item_key, analyser_id, seq, text, box_norm) '
        "SELECT %(p)s, %(base)s + g, NULL, 1, s, 'line ' || s, ARRAY[0.1, 0.1, 0.5, 0.2]::real[] "
        'FROM generate_series(1, %(n)s) g, generate_series(0, 2) s',
        {'p': project, 'base': base, 'n': WITH_PHOTOS},
    )


def _planner_world(conn: psycopg.Connection) -> uuid.UUID:
    """A project beside a neighbour that holds as many rows."""
    project = make_project(conn, f'p12-{uuid.uuid4().hex[:8]}')
    other = make_project(conn, f'p12-{uuid.uuid4().hex[:8]}')
    conn.execute('SET session_replication_role = replica')
    for _table, loader in SEEDED:
        loader(conn, project, 0)
        loader(conn, other, 1_000_000)
    conn.execute('RESET session_replication_role')
    analyse(conn, *sorted({table for table, _ in SEEDED}))
    return project


@pytest.fixture(scope='module')
def planner(pg):
    """``(connection, params)``: a project beside a neighbour that holds as many rows."""
    project = uuid.UUID(seed_handle(pg, PG_SEED)['planner'])
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        wire_id = scalar(
            conn,
            'SELECT print_id FROM print_documents WHERE project_id = %s AND print_key = 1554',
            (project,),
        )
        yield conn, {
            'p': project, 'print_id': wire_id, 'key': 1554, 'keys': list(range(2, 50, 2)),
        }  # fmt: skip


def test_p1_the_list_of_documents_uses_the_recent_index(planner) -> None:
    conn, params = planner
    found = _plan(
        conn, params['p'], print_documents.LIST_SQL,
        {'project': params['p'], 'after': print_documents.NO_CURSOR, 'limit': 50},
    )  # fmt: skip
    assert 'ix_print_documents_recent' in found, found
    assert 'Seq Scan on print_documents' not in found, found
    assert 'ix_print_outputs_document' in found, found


def test_p1_the_next_page_of_the_list_reads_the_same_index(planner) -> None:
    conn, params = planner
    found = _plan(
        conn, params['p'], print_documents.LIST_SQL,
        {'project': params['p'], 'after': 30_000, 'limit': 50},
    )  # fmt: skip
    assert 'ix_print_documents_recent' in found, found
    assert 'Seq Scan on print_documents' not in found, found


def test_p2_one_document_by_its_wire_id_uses_the_unique_key(planner) -> None:
    conn, params = planner
    for statement in (print_documents.LOAD_SQL, print_documents.HEAD_SQL):
        found = _plan(
            conn, params['p'], statement, {'project': params['p'], 'print_id': params['print_id']}
        )
        assert 'uq_print_documents_print_id' in found, found
        assert 'Seq Scan on print_documents' not in found, found


def test_p3_the_members_of_a_set_of_documents_use_the_primary_key(planner) -> None:
    conn, params = planner
    found = _plan(
        conn, params['p'], print_documents.MEMBERS_SQL,
        {'project': params['p'], 'keys': params['keys']},
    )  # fmt: skip
    assert 'pk_print_members' in found, found
    assert 'Seq Scan on print_members' not in found, found


def test_p5_the_newest_output_of_a_document_uses_the_document_index(planner) -> None:
    conn, params = planner
    found = _plan(
        conn, params['p'], print_outputs.NEWEST_OUTPUT_SQL,
        {'project': params['p'], 'key': params['key']},
    )  # fmt: skip
    assert 'ix_print_outputs_document' in found, found
    assert 'Seq Scan on print_outputs' not in found, found


def test_the_revisioned_edit_finds_its_document_by_the_unique_key(planner) -> None:
    conn, params = planner
    found = _plan(
        conn, params['p'], print_documents._EDIT_SQL,
        {
            'project': params['p'], 'print_id': params['print_id'], 'expected': 0, 'layout': '{}',
            'n': 3, 'title': None,
        },
    )  # fmt: skip
    assert 'uq_print_documents_print_id' in found, found
    assert 'Seq Scan on print_documents' not in found, found


def test_the_layout_writes_find_their_document_by_the_primary_key(planner) -> None:
    conn, params = planner
    base = {'key': params['key']}
    statements = (
        (print_documents._RELAYOUT_SQL, {**base, 'job': uuid.uuid4()}),
        (print_documents._FINISH_SQL, {**base, 'layout': '{}', 'n': 3, 'title': 'T'}),
        (print_documents._FAIL_SQL, {**base, 'layout': '{}'}),
    )
    for statement, values in statements:
        found = _plan(conn, params['p'], statement, values)
        assert 'pk_print_documents' in found, found
        assert 'Seq Scan on print_documents' not in found, found


def test_a_delete_finds_its_document_by_the_unique_key_and_its_files_by_the_document_index(
    planner,
) -> None:
    conn, params = planner
    found = _plan(
        conn, params['p'], print_documents._DELETE_SQL,
        {'project': params['p'], 'print_id': params['print_id']},
    )  # fmt: skip
    assert 'uq_print_documents_print_id' in found, found
    files = _plan(conn, params['p'], print_outputs.DOCUMENT_FILES_SQL, {'key': params['key']})
    assert 'ix_print_outputs_document' in files, files
    assert 'Seq Scan on print_outputs' not in files, files


def test_p6_the_sweeps_walk_over_outputs_with_a_file_uses_the_partial_index(planner) -> None:
    conn, params = planner
    found = _plan(
        conn, params['p'], print_outputs.OUTPUT_FILES_SQL,
        {'project': params['p'], 'after': 0, 'limit': 100},
    )  # fmt: skip
    assert 'ix_print_outputs_file' in found, found
    assert 'Seq Scan on print_outputs' not in found, found


def test_p6_the_next_page_of_the_walk_reads_the_same_index(planner) -> None:
    conn, params = planner
    found = _plan(
        conn, params['p'], print_outputs.OUTPUT_FILES_SQL,
        {'project': params['p'], 'after': 30_000, 'limit': 100},
    )  # fmt: skip
    assert 'ix_print_outputs_file' in found, found
    assert 'Seq Scan on print_outputs' not in found, found


def test_the_sweeps_facts_of_a_page_use_the_primary_key_and_the_document_index(planner) -> None:
    conn, params = planner
    found = _plan(
        conn, params['p'], print_outputs.SWEEP_FACTS_SQL,
        {'project': params['p'], 'keys': params['keys']},
    )  # fmt: skip
    # the documents of the page are probed by key under the project, by either index that leads with it
    assert re.search(
        r'Index Scan using (pk_print_documents|ix_print_documents_recent) on print_documents d',
        found,
    ), found
    assert 'print_key = ANY' in found, found
    assert 'ix_print_outputs_document' in found, found
    assert 'Seq Scan on print_documents' not in found, found
    assert 'Seq Scan on print_outputs' not in found, found


def _plan(conn: Any, project: uuid.UUID, statement: Any, params: dict[str, Any]) -> str:
    """The plan of a repository statement as the application role bound to ``project``."""
    text = statement.text
    for name in params:
        text = text.replace(f':{name}', f'%({name})s')
    rows = app_explain(conn, 'EXPLAIN ' + text, params, project=project)
    return '\n'.join(r[0] for r in rows.fetchall())


PEOPLE_OF_LIBRARY = 300
PEOPLE_OF_OTHERS = 60_000


def _birthday_world(conn: psycopg.Connection) -> uuid.UUID:
    """A library of 300 people with a birth date beside other libraries' 60,000, every one a named, shown person
    (the statement joins ``entity_state``, and a planner that sees no row there drives from it): the table is
    large, the project's part of it is small, as in a deployment."""
    mine = make_project(conn, f'p7-{uuid.uuid4().hex[:8]}')
    others = make_project(conn, f'p7-{uuid.uuid4().hex[:8]}')
    conn.execute('SET session_replication_role = replica')
    for project, base, n in (
        (mine, 0, PEOPLE_OF_LIBRARY),
        (others, 1_000_000, PEOPLE_OF_OTHERS),
    ):
        conn.execute(
            'INSERT INTO person_details (entity_key, project_id, birth_month, birth_day, birth_year) '
            'SELECT %(base)s + g, %(p)s, m, d, 1950 + mod(g, 70) FROM generate_series(1, %(n)s) g '
            "CROSS JOIN LATERAL (SELECT EXTRACT(month FROM DATE '2024-01-01' + mod(g, 366))::int AS m, "
            "EXTRACT(day FROM DATE '2024-01-01' + mod(g, 366))::int AS d) AS day",
            {'p': project, 'base': base, 'n': n},
        )
        conn.execute(
            'INSERT INTO entities (entity_key, project_id, kind) OVERRIDING SYSTEM VALUE '
            "SELECT %(base)s + g, %(p)s, 'person' FROM generate_series(1, %(n)s) g",
            {'p': project, 'base': base, 'n': n},
        )
        conn.execute(
            'INSERT INTO entity_state (entity_key, project_id, kind, name, state, revision, updated_at) '
            "SELECT %(base)s + g, %(p)s, 'person', 'n' || g, 'active', 0, now() FROM generate_series(1, %(n)s) g",
            {'p': project, 'base': base, 'n': n},
        )
    conn.execute('RESET session_replication_role')
    # the people above took their keys by hand: a library seeded later in this database draws its keys
    # from the sequence, which must be past them
    advance_identities(conn, {'person_details', 'entities', 'entity_state'})
    analyse(conn, 'person_details', 'entities', 'entity_state')
    return mine


@pytest.mark.parametrize(
    'months', [[5, 6], list(range(1, 13))], ids=['two_months', 'twelve_months']
)
def test_p7_the_birthdays_of_the_months_read_only_the_projects_people(
    birthday_library, months: list[int]
) -> None:
    """A month page of the calendar with its neighbour, and a year's wall calendar: the project's own people
    (300 of the table's 60,300) are read by an index that leads with the project, never the whole table, and
    each person's name by the primary key of ``entity_state``. Both ``ix_person_details_birthday`` and
    ``ix_person_details_project_id`` lead with the project and the project holds 300 rows, so the planner may
    take either; what must not happen is a scan of the table or a read of another project's rows."""
    conn, project = birthday_library
    found = _plan(
        conn,
        project,
        BIRTHDAYS_IN_MONTHS_SQL,
        {'project': project, 'months': months, 'excluded': [3, 4, 5]},
    )
    assert re.search(
        r'Index Scan using ix_person_details_(birthday|project_id) on person_details d', found
    ), found
    assert 'Seq Scan on person_details' not in found, found
    assert 'pk_entity_state' in found, found


def _seed(conn: psycopg.Connection) -> dict[str, str]:
    """The planner's world, the birthday library and the town library, built in the order the module's
    fixtures first used them (the first two take their keys by hand, the third from the sequences)."""
    return {
        'planner': str(_planner_world(conn)),
        'birthday': str(_birthday_world(conn)),
        'town': str(seed.seed_library_query(conn)),
    }


PG_SEED = Seed(_seed)
"""No ``defer_foreign_keys``: the planner and birthday worlds load under ``session_replication_role =
replica`` and name photos and people they do not write; re-added keys would refuse them."""


@pytest.fixture(scope='module')
def birthday_library(pg):
    """A library of 300 people with a birth date beside other libraries' 60,000 (``_birthday_world``)."""
    mine = uuid.UUID(seed_handle(pg, PG_SEED)['birthday'])
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        yield conn, mine


@pytest.fixture(scope='module')
def town_library(pg):
    """The 200,000-photo library of the query seed, its located photos in ``photo_places``."""
    project = uuid.UUID(seed_handle(pg, PG_SEED)['town'])
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        yield conn, project


def test_p8_the_town_of_each_photo_of_a_set_is_read_by_the_primary_key(town_library) -> None:
    conn, project = town_library
    keys = [
        r[0]
        for r in conn.execute(
            'SELECT photo_key FROM photo_places WHERE project_id = %(p)s ORDER BY photo_key LIMIT 500',
            {'p': project},
        ).fetchall()
    ]
    assert keys, 'the seeded library has located photos'
    found = _plan(conn, project, PHOTO_TOWNS_SQL, {'project': project, 'keys': keys})
    assert 'pk_photo_places' in found, found
    assert 'Seq Scan on photo_places' not in found, found


def test_the_candidates_of_a_slot_are_read_by_the_primary_key_of_photo_state(town_library) -> None:
    conn, project = town_library
    keys = [
        r[0]
        for r in conn.execute(
            'SELECT photo_key FROM photo_state WHERE project_id = %(p)s ORDER BY photo_key LIMIT 3000',
            {'p': project},
        ).fetchall()
    ]
    statement = print_documents.candidates_sql(['s.taken_local IS NOT NULL'])
    found = _plan(
        conn, project, text(statement),
        {
            'project': project, 'keys': keys, 'skip': keys[:8], 'after_taken': None,
            'after_key': 0, 'limit': 51,
        },
    )  # fmt: skip
    assert 'pk_photo_state' in found, found
    assert 'Seq Scan on photo_state' not in found, found


def test_the_candidate_page_function_and_the_bare_statement_read_the_state_by_key(
    town_library,
) -> None:
    conn, project = town_library
    keys = [
        r[0]
        for r in conn.execute(
            'SELECT photo_key FROM photo_state WHERE project_id = %(p)s ORDER BY photo_key LIMIT 3000',
            {'p': project},
        ).fetchall()
    ]
    after = (dt.datetime(2020, 1, 1, tzinfo=dt.UTC), 5)
    paged = plan_of_call(
        conn,
        lambda s: print_documents.candidate_page(
            s, project, keys, keys[:8], ['s.taken_local IS NOT NULL'], {}, after=after, limit=51
        ),
        project=project,
    )
    assert_plan(paged, ('pk_photo_state',), never_scanned=('photo_state',))
    bare = plan_of(
        conn,
        text(print_documents.CANDIDATES_SQL_HEAD + print_documents.CANDIDATES_SQL_TAIL),
        {
            'project': project, 'keys': keys, 'skip': keys[:8], 'after_taken': None,
            'after_key': 0, 'limit': 51,
        },
        project=project,
    )  # fmt: skip
    assert_plan(bare, ('pk_photo_state',), never_scanned=('photo_state',))


def test_the_watermark_read_of_a_set_of_photos_uses_the_photo_index(planner) -> None:
    conn, params = planner
    found = _plan(
        conn, params['p'], print_source_reads.WATERMARKED_SQL,
        {'project': params['p'], 'keys': list(range(1, 2_001)), 'pattern': 'shutterstock'},
    )  # fmt: skip
    assert 'ix_text_lines_photo_key' in found, found
    assert 'Seq Scan on text_lines' not in found, found
