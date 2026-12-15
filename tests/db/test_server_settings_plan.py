"""Plans of the statements of the server settings row (``src/db/repos/server_settings.py``), run as the application
role under row-level security (pending the wave run: needs PostgreSQL 18).

``deployment_settings`` holds a handful of rows whatever the size of the library, so a planner left to itself reads it
with a sequential scan. The test turns that off to show that each statement has the primary key to use, and runs them
for real as the application role: the role may write the new key (the closed list of ``ck_deployment_settings_key``
 of ``ck_audit_events_kind`` accept the new names), a second writer of the same revision loses.
"""

from __future__ import annotations

import json
import re
from typing import Any

import psycopg
import pytest
from _app_plan import as_app
from _site_plan import plan_of

from src.db.repos import server_settings as repo


pytestmark = pytest.mark.db


def _bound(statement: str) -> str:
    """``:name`` parameters as psycopg's ``%(name)s``."""
    return re.sub(r':(\w+)', r'%(\1)s', statement)


@pytest.fixture
def conn(pg: Any):
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as connection:
        connection.execute('DELETE FROM deployment_settings WHERE key = %s', (repo.KEY,))
        connection.execute('DELETE FROM deployment_counters WHERE name = %s', (repo.COUNTER,))
        yield connection


def test_the_read_probes_the_primary_key(conn: Any) -> None:
    plan = plan_of(conn, repo.READ_SQL, {'key': repo.KEY}, small=True)
    assert 'pk_deployment_settings' in plan, plan


def test_the_create_has_the_primary_key_as_its_arbiter(conn: Any) -> None:
    params = {'key': repo.KEY, 'value': json.dumps({}), 'by': 'user'}
    plan = plan_of(conn, repo.CREATE_SQL, params, small=True)
    assert 'pk_deployment_settings' in plan, plan


def test_the_update_matches_the_row_by_its_key_and_revision(conn: Any) -> None:
    params = {'key': repo.KEY, 'value': json.dumps({}), 'by': 'user', 'expected': 1}
    plan = plan_of(conn, repo.UPDATE_SQL, params, small=True)
    assert 'pk_deployment_settings' in plan, plan


def test_the_application_role_creates_updates_and_the_second_writer_of_a_revision_loses(
    conn: Any,
) -> None:
    create = {'key': repo.KEY, 'by': 'user', 'value': json.dumps({'exports': {'keep_last': 1}})}
    update = {**create, 'expected': 1, 'value': json.dumps({'exports': {'keep_last': 2}})}
    with as_app(conn) as app:
        first = app.execute(_bound(repo.CREATE_SQL), create).fetchone()
        assert first == (1,)
        assert app.execute(_bound(repo.CREATE_SQL), create).fetchone() is None
        assert app.execute(_bound(repo.UPDATE_SQL), update).fetchone() == (2,)
        assert app.execute(_bound(repo.UPDATE_SQL), update).fetchone() is None, (
            'revision 1 is spent'
        )
        stored = app.execute(_bound(repo.READ_SQL), {'key': repo.KEY}).fetchone()
        assert stored == ({'exports': {'keep_last': 2}}, 2)
