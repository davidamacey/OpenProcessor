"""Plans of lane L-C6's two account reads (pending the wave run: needs PostgreSQL 18).

``count_accounts`` and ``find_by_subject`` of ``src/db/repos/library_calendar_caldav.py`` read a project's accounts
by the project prefix of ``uq_calendar_accounts_account_id`` and filter by provider and subject. A project holds a
handful of accounts and the table many: the plan must name that index and hold no sequential scan, for a project
of 20 accounts beside a neighbour of 5,000.
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
from _app_plan import app_explain
from _plan_seed import analyse
from _research_seed import make_project
from sqlalchemy.dialects import postgresql

from src.db.repos import library_calendar_caldav as repo


pytestmark = pytest.mark.db

MINE = 20
NEIGHBOUR = 5_000


def _load(conn: Any, project: uuid.UUID, rows: int, tag: str) -> None:
    conn.execute(
        'INSERT INTO calendar_accounts (project_id, provider, display_name, provider_subject, status) '
        "SELECT %(p)s, CASE WHEN mod(g, 4) = 0 THEN 'google' ELSE 'caldav' END, 'a' || g, "
        "%(tag)s || g, 'active' FROM generate_series(1, %(n)s) g",
        {'p': project, 'n': rows, 'tag': tag},
    )


@pytest.fixture(scope='module')
def planner(pg):
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = make_project(conn, f'dav-{uuid.uuid4().hex[:8]}')
        other = make_project(conn, f'dav-{uuid.uuid4().hex[:8]}')
        conn.execute('SET session_replication_role = replica')
        _load(conn, project, MINE, 'dav.example.org|u')
        _load(conn, other, NEIGHBOUR, 'other.example.org|u')
        conn.execute('RESET session_replication_role')
        analyse(conn, 'calendar_accounts')
        yield conn, project


def _explain(conn: Any, statement: Any) -> str:
    compiled = statement.compile(
        dialect=postgresql.dialect(), compile_kwargs={'render_postcompile': True}
    )
    return '\n'.join(r[0] for r in app_explain(conn, 'EXPLAIN ' + str(compiled), compiled.params))


@pytest.mark.parametrize('which', ['count', 'find'])
def test_each_caldav_account_read_uses_the_project_prefix_and_never_scans_the_table(
    planner, which: str
) -> None:
    conn, project = planner
    statement = (
        repo.count_statement(project)
        if which == 'count'
        else repo.find_statement(project, 'dav.example.org|u1')
    )
    found = _explain(conn, statement)
    assert 'uq_calendar_accounts_account_id' in found, found
    assert 'Seq Scan on calendar_accounts' not in found, found
    assert 'Parallel Seq Scan on calendar_accounts' not in found, found
