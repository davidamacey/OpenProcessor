"""Plans of the two statements of the idle-unload markers (``src/db/repos/model_residency.py``), run as the
application role under row-level security (pending the wave run: needs PostgreSQL 18).

``deployment_settings`` holds a handful of rows whatever the size of the library, so a planner left to itself reads
it with a sequential scan. The test turns that off to show that each statement has the primary key to use (the
read and the upsert's conflict arbiter), and runs both for real as the application role: the role may write the new
key (the closed list of ``ck_deployment_settings_key`` accepts it) and a second write bumps the revision.
"""

from __future__ import annotations

import json
import re
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain, as_app

from src.db.repos import model_residency as repo


pytestmark = pytest.mark.db


def _bound(statement: str) -> str:
    """``:name`` parameters as psycopg's ``%(name)s``."""
    return re.sub(r':(\w+)', r'%(\1)s', statement)


@pytest.fixture
def conn(pg: Any):
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as connection:
        connection.execute('DELETE FROM deployment_settings WHERE key = %s', (repo.KEY,))
        yield connection


def _plan(conn: Any, statement: str, params: dict[str, Any]) -> str:
    conn.execute('SET enable_seqscan = off')
    rows = app_explain(conn, f'EXPLAIN (COSTS OFF) {_bound(statement)}', params).fetchall()
    return '\n'.join(r[0] for r in rows)


def test_the_read_probes_the_primary_key(conn: Any) -> None:
    plan = _plan(conn, repo.READ_SQL, {'key': repo.KEY})
    assert 'pk_deployment_settings' in plan, plan


def test_the_upsert_has_the_primary_key_as_its_arbiter(conn: Any) -> None:
    plan = _plan(
        conn, repo.WRITE_SQL, {'key': repo.KEY, 'value': json.dumps({}), 'by': 'model_idle_unload'}
    )
    assert 'pk_deployment_settings' in plan, plan


def test_the_application_role_writes_the_key_and_a_second_write_counts_a_revision(
    conn: Any,
) -> None:
    params = {'key': repo.KEY, 'by': 'model_idle_unload'}
    with as_app(conn) as app:
        app.execute(
            _bound(repo.WRITE_SQL),
            {**params, 'value': json.dumps({'m': {'since': 1.0, 'count': 0}})},
        )
        app.execute(_bound(repo.WRITE_SQL), {**params, 'value': json.dumps({})})
        row = app.execute(
            'SELECT value, revision FROM deployment_settings WHERE key = %s', (repo.KEY,)
        ).fetchone()
    assert row == ({}, 2)
