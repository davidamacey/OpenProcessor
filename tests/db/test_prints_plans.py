"""Plan tests of the statements of chapter 12 (prints and books), run as the application role.

Each lane appends one function per statement it adds, with its own imports
(``tests/db/_app_plan.py``; the pattern of ``tests/db/test_events_cursor.py``).
"""

from __future__ import annotations

import uuid
from typing import Any

import _library_query_seed as seed
import psycopg
import pytest
from _app_plan import app_explain
from _plan_seed import analyse
from _research_seed import make_project

from src.db.repos.library_place_reads import PHOTO_TOWNS_SQL
from src.db.repos.person_details import BIRTHDAYS_IN_MONTHS_SQL


pytestmark = pytest.mark.db


def _plan(conn: Any, project: uuid.UUID, statement: Any, params: dict[str, Any]) -> str:
    """The plan of a repository statement as the application role bound to ``project``."""
    text = statement.text
    for name in params:
        text = text.replace(f':{name}', f'%({name})s')
    rows = app_explain(conn, 'EXPLAIN ' + text, params, project=project)
    return '\n'.join(r[0] for r in rows.fetchall())


PEOPLE_OF_LIBRARY = 300
PEOPLE_OF_OTHERS = 60_000


@pytest.fixture(scope='module')
def birthday_library(pg):
    """A library of 300 people with a birth date beside other libraries' 60,000: the table is large, the
    project's part of it is small, as in a deployment."""
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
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
        conn.execute('RESET session_replication_role')
        analyse(conn, 'person_details')
        yield conn, mine


def test_p7_the_birthdays_of_twelve_months_use_the_birthday_index(birthday_library) -> None:
    conn, project = birthday_library
    found = _plan(
        conn,
        project,
        BIRTHDAYS_IN_MONTHS_SQL,
        {'project': project, 'months': list(range(1, 13)), 'excluded': [3, 4, 5]},
    )
    assert 'ix_person_details_birthday' in found, found
    assert 'Seq Scan on person_details' not in found, found


@pytest.fixture(scope='module')
def town_library(pg):
    """The 200,000-photo library of the query seed, its located photos in ``photo_places``."""
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = seed.seed_library_query(conn)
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
