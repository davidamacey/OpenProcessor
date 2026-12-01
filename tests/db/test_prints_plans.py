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

from src.db.repos.library_place_reads import PHOTO_TOWNS_SQL


pytestmark = pytest.mark.db


def _plan(conn: Any, project: uuid.UUID, statement: Any, params: dict[str, Any]) -> str:
    """The plan of a repository statement as the application role bound to ``project``."""
    text = statement.text
    for name in params:
        text = text.replace(f':{name}', f'%({name})s')
    rows = app_explain(conn, 'EXPLAIN ' + text, params, project=project)
    return '\n'.join(r[0] for r in rows.fetchall())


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
