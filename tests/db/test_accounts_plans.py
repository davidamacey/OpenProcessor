"""Plans of the statements of chapter 13 (pending the wave run: needs PostgreSQL 18).

The frame: a project beside a neighbour that holds as many rows, every seeded table loaded by one
``generate_series`` statement with the foreign-key triggers off, analysed, the planner on its defaults. Every
plan runs as the application role (``_app_plan.app_explain``), under row security, as the product runs a
statement. A lane that writes a statement of INTERFACE section 4 appends one function that reads its plan.

A3 (lane B13): the membership of a (project, person) pair, read by ``op_bind_scope`` and by ``bind_path_project``,
on the primary key of ``project_members``.
"""

from __future__ import annotations

import uuid
from collections.abc import Callable
from typing import Any

import psycopg
import pytest
from _accounts_rows import person
from _app_plan import app_explain
from _plan_seed import analyse
from _research_seed import make_project


pytestmark = pytest.mark.db

MEMBERS = 200_000
"""Rows of ``project_members``: a server of many people and libraries, so a seq scan would show."""

SEEDED: list[tuple[str, Callable[[Any, uuid.UUID, int], None]]] = []
"""``(table, loader)``: ``loader(conn, project, base)`` writes the project's rows, keys above ``base``."""


def seeded(table: str) -> Callable[[Callable[[Any, uuid.UUID, int], None]], Callable[..., None]]:
    def register(loader: Callable[[Any, uuid.UUID, int], None]) -> Callable[..., None]:
        SEEDED.append((table, loader))
        return loader

    return register


@seeded('project_members')
def _members(conn: Any, project: uuid.UUID, base: int) -> None:
    """``MEMBERS`` other libraries, each owned by one of a thousand people; the project's own row is added
    by the frame (a project has one owner member)."""
    if base:
        return
    conn.execute(
        'INSERT INTO project_members (project_id, user_key, role) '
        "SELECT gen_random_uuid(), 1000000 + (n % 1000), 'owner' FROM generate_series(1, %s) AS n",
        (MEMBERS,),
    )


@pytest.fixture(scope='module')
def planner(pg):
    """``(connection, params)``: a project with its owner member among ``MEMBERS`` other memberships."""
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        project = make_project(conn, f'acct-{uuid.uuid4().hex[:8]}')
        owner = person(conn)
        conn.execute(
            "INSERT INTO project_members (project_id, user_key, role) VALUES (%s, %s, 'owner')",
            (project, owner),
        )
        conn.execute('SET session_replication_role = replica')
        for _table, loader in SEEDED:
            loader(conn, project, 0)
        conn.execute('RESET session_replication_role')
        analyse(conn, *sorted({table for table, _ in SEEDED}))
        yield conn, {'p': project, 'u': owner}


def _plan(conn: Any, statement: str, params: dict[str, Any]) -> str:
    rows = app_explain(conn, 'EXPLAIN ' + statement, params)
    return '\n'.join(r[0] for r in rows.fetchall())


def test_a3_the_membership_of_a_project_and_a_person_reads_the_primary_key(planner) -> None:
    conn, params = planner
    found = _plan(
        conn,
        'SELECT 1 FROM project_members m WHERE m.project_id = %(p)s AND m.user_key = %(u)s',
        params,
    )
    assert 'pk_project_members' in found, found
    assert 'Seq Scan' not in found, found
