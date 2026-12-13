"""``0086_copy_text_searchable`` on a PostgreSQL 18 (pending the wave run).

The upgrade leaves one ``op_photos_matching(tsquery)`` and no helper and makes again the documents that held a reading
on a box or a copy-text line on a box, and only those; the downgrade restores the two-argument function and the helpers
and leaves the documents as they are.

``.venv/bin/python -m pytest tests/db/test_migration_0086.py -m db``
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

import psycopg
import pytest
from _plan_seed import boxes, detections_and_results, library
from _research_seed import make_project
from alembic import command

from scripts.db import migrate
from src.db.repos.search_copy import rebuild_sql
from src.db.search_config import SEARCH_CONFIG


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

PREVIOUS = '0085_culling_faces_and_focus'
SIGNATURES = (
    "SELECT p.proname || '(' || pg_get_function_identity_arguments(p.oid) || ')' FROM pg_proc p "
    "JOIN pg_namespace n ON n.oid = p.pronamespace WHERE n.nspname = 'public' "
    "AND p.proname IN ('op_photos_matching', 'op_search_query', 'op_search_doc') ORDER BY 1"
)
ONE_FUNCTION = ['op_photos_matching(q_query tsquery)']
WITH_HELPERS = [
    'op_photos_matching(q_query tsquery, q_plates boolean)',
    'op_search_doc(q_doc tsvector, q_plates boolean)',
    'op_search_query(q_query tsquery, q_plates boolean)',
]
READING = 'ZZ91AA11'
LINE = 'ZZ92BB22'
PLAIN = 'harbour'
TOP_LEFT = '{0.1,0.1,0.3,0.2}'
ON_BOX = '{0.12,0.12,0.28,0.18}'
ELSEWHERE = '{0.6,0.6,0.9,0.7}'


def _downgrade_to(pg: PgDatabase, revision: str) -> None:
    engine = pg.engine('owner')
    with engine.connect() as conn:
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        command.downgrade(cfg, revision)
        conn.commit()
    engine.dispose()


def _signatures(conn: psycopg.Connection) -> list[str]:
    return [r[0] for r in conn.execute(SIGNATURES).fetchall()]


def _seed(conn: psycopg.Connection) -> tuple[uuid.UUID, list[int]]:
    """Four photos with a box at the top left: 0 a reading on the box, 1 a copy line on the box, 2 a line
    elsewhere only, 3 nothing."""
    project = make_project(conn, f'm0086-{uuid.uuid4().hex[:8]}')
    library(conn, project, rows=4)
    det = detections_and_results(conn, project)
    boxes(conn, project, det)
    keys = [
        r[0]
        for r in conn.execute(
            'SELECT photo_key FROM photos WHERE project_id = %s ORDER BY photo_key', (project,)
        )
    ]
    conn.execute(
        f"UPDATE box_state SET bbox = '{TOP_LEFT}'::real[] WHERE project_id = %s", (project,)
    )
    conn.execute(
        'UPDATE box_state SET text = %s, text_fold = %s WHERE item_key IN '
        '(SELECT item_key FROM items WHERE photo_key = %s)',
        (READING, READING, keys[0]),
    )
    for key, line, box in ((keys[1], LINE, ON_BOX), (keys[2], PLAIN, ELSEWHERE)):
        conn.execute(
            'INSERT INTO text_lines (project_id, photo_key, analyser_id, seq, text, box_norm) '
            f"VALUES (%s, %s, %s, 0, %s, '{box}'::real[])",
            (project, key, det, line),
        )
    return project, keys


def _doc(conn: psycopg.Connection, key: int) -> str:
    return conn.execute(
        'SELECT doc::text FROM photo_search WHERE photo_key = %s', (key,)
    ).fetchone()[0]  # type: ignore[index]


def test_the_upgrade_leaves_one_function_and_no_helper(pg: PgDatabase) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        assert _signatures(conn) == ONE_FUNCTION


def test_the_downgrade_restores_the_function_and_the_helpers_and_the_upgrade_again_removes_them(
    pg_own: PgDatabase,
) -> None:
    _downgrade_to(pg_own, PREVIOUS)
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        assert _signatures(conn) == WITH_HELPERS
    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)
    migrate.check(pg_own.settings)
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        assert _signatures(conn) == ONE_FUNCTION


def test_the_upgrade_makes_again_exactly_the_documents_that_change(pg_own: PgDatabase) -> None:
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        _project, keys = _seed(conn)
        conn.execute(rebuild_sql(SEARCH_CONFIG))
    _downgrade_to(pg_own, PREVIOUS)
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        # the documents as revisions 0067 and 0068 left them: the reading under weight C, the line on a box missing
        conn.execute(
            "UPDATE photo_search SET doc = setweight(to_tsvector(%s, %s), 'C') WHERE photo_key = %s",
            (SEARCH_CONFIG, READING, keys[0]),
        )
        conn.execute(
            "UPDATE photo_search SET doc = to_tsvector(%s, '') WHERE photo_key = %s",
            (SEARCH_CONFIG, keys[1]),
        )
        untouched = conn.execute(
            'SELECT xmin::text FROM photo_search WHERE photo_key = %s', (keys[2],)
        ).fetchone()
    migrate.upgrade(pg_own.settings, super_user=pg_own.server.super_user)
    with psycopg.connect(pg_own.conninfo('super'), autocommit=True) as conn:
        assert READING.lower() in _doc(conn, keys[0])
        assert ':1C' not in _doc(conn, keys[0])
        assert LINE.lower() in _doc(conn, keys[1])
        assert (
            conn.execute(
                'SELECT xmin::text FROM photo_search WHERE photo_key = %s', (keys[2],)
            ).fetchone()
            == untouched
        )
