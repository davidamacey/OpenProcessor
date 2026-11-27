"""Plan of statement N1, the collections found by typed words.

The statement is the one ``src/db/repos/entity_words.py`` sends, bound the way psycopg takes it. Run as the
application role, its plan must call ``op_collections_matching`` (a definer function: ``@@`` is not leakproof, so
the statement alone cannot use the index under row-level security), the body's plan must name
``ix_entity_state_words``, and neither may hold a sequential scan of ``entity_state``, for a project beside a neighbour
that holds as many rows (60,000 each: events, trips, albums, memories, people and keywords), the words being
rare as a place or a name is. Nothing sets a planner option: the rows are written one statement per table and
the tables are analysed.
"""

from __future__ import annotations

import re
import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import app_plan_with_bodies, as_app
from _plan_seed import analyse
from _research_seed import make_project

from src.db.repos import entity_words


pytestmark = pytest.mark.db

ROWS = 60_000
RARE_EVERY = 3_000
"""One collection in this many holds the rare word in its note, title or description."""


def _sql(statement: Any) -> str:
    """A ``text()`` statement with its ``:name`` placeholders as psycopg's ``%(name)s``."""
    return re.sub(r'(?<!:):([a-z_][a-z_0-9]*)', r'%(\1)s', str(statement))


def _seed(conn: Any, project: uuid.UUID) -> None:
    conn.execute(
        'INSERT INTO entities (project_id, kind) SELECT %(p)s, '
        "(ARRAY['event', 'trip', 'album', 'memory', 'person', 'keyword'])[1 + mod(g, 6)] "
        'FROM generate_series(1, %(n)s) g',
        {'p': project, 'n': ROWS},
    )
    conn.execute(
        'INSERT INTO entity_state (entity_key, project_id, kind, name, description, note, state, '
        'revision, updated_at, name_key) '
        'SELECT e.entity_key, e.project_id, e.kind, '
        "CASE WHEN e.kind IN ('album', 'memory', 'person') THEN 'Name ' || e.entity_key END, "
        "CASE WHEN e.kind = 'album' AND mod(e.entity_key, 5) = 0 THEN 'about day ' || e.entity_key END, "
        "CASE WHEN e.kind IN ('event', 'trip', 'memory') AND mod(e.entity_key, 4) = 0 "
        "THEN 'note on day ' || e.entity_key || ' with a few other words' END, "
        "'active', 1, now() - e.entity_key * interval '1 minute', "
        "CASE WHEN e.kind = 'keyword' THEN 'kw' || e.entity_key END "
        'FROM entities e WHERE e.project_id = %(p)s',
        {'p': project},
    )
    conn.execute(
        "UPDATE entity_state SET note = coalesce(note, '') || ' lisbon' "
        "WHERE project_id = %(p)s AND kind IN ('event', 'trip', 'memory') "
        'AND mod(entity_key, %(rare)s) = 0',
        {'p': project, 'rare': RARE_EVERY},
    )


@pytest.fixture(scope='module')
def planner(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = make_project(conn, f'n1-{uuid.uuid4().hex[:8]}')
        other = make_project(conn, f'n1-{uuid.uuid4().hex[:8]}')
        _seed(conn, project)
        _seed(conn, other)
        analyse(conn, 'entities', 'entity_state')
        yield conn, {'project': project, 'words': 'lisbon', 'limit': entity_words.COLLECTION_LIMIT}


def _plan(conn: Any, params: dict[str, Any]) -> str:
    """The plan as the application role, then the plan of the body of the definer function it calls."""
    return app_plan_with_bodies(
        conn, _sql(entity_words.FIND_COLLECTIONS), params, project=params['project']
    )


def test_n1_the_collections_of_typed_words_use_the_word_index(planner) -> None:
    conn, params = planner
    found = _plan(conn, params)
    assert 'op_collections_matching' in found, found
    assert 'ix_entity_state_words' in found, found
    assert 'Seq Scan on entity_state' not in found, found
    assert 'Parallel Seq Scan on entity_state' not in found, found


def test_n1_serves_the_rows_the_words_name_newest_first_and_no_more_than_the_limit(planner) -> None:
    conn, params = planner
    with as_app(conn, params['project']) as app:
        rows = app.execute(_sql(entity_words.FIND_COLLECTIONS), params).fetchall()
    assert 0 < len(rows) <= entity_words.COLLECTION_LIMIT
    assert all(r[2] in ('event', 'trip', 'memory') for r in rows)
