"""Plans of the statements of the device connect (chapter 16, lane L-DC; pending the wave run: needs PostgreSQL 18).

Each plan is explained as the application role under row-level security (``_app_plan``), among many other
people's rows, and must name its index, hold no sequential scan and no JIT section. The statements are the very
constants ``src.db.repos.phone_connect`` sends.

* ``OWNED_SQL``: the library a person owns, by ``uq_projects_slug`` and ``uq_project_members_owner``.
* ``LOCK_SQL`` and ``USE_SQL``: a code by its hash, the primary key of ``phone_connect_codes``.
"""

from __future__ import annotations

import re
import uuid
from typing import Any

import psycopg
import pytest
from _accounts_rows import person
from _app_plan import app_explain
from _plan_seed import analyse
from _research_seed import make_project

from src.db.repos import phone_connect as repo


pytestmark = pytest.mark.db

CODES = 100_000
MEMBERS = 100_000


def _text(statement: Any) -> str:
    return re.sub(r':(\w+)', r'%(\1)s', str(statement))


@pytest.fixture(scope='module')
def planner(pg: Any) -> Any:
    """A library owned by a person among ``MEMBERS`` other memberships, and one code among ``CODES``."""
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        slug = f'dcp-{uuid.uuid4().hex[:8]}'
        project = make_project(conn, slug)
        owner = person(conn)
        conn.execute(
            "INSERT INTO project_members (project_id, user_key, role) VALUES (%s, %s, 'owner')",
            (project, owner),
        )
        conn.execute('SET session_replication_role = replica')
        conn.execute(
            'INSERT INTO project_members (project_id, user_key, role) '
            "SELECT gen_random_uuid(), 1000000 + mod(n, 1000), 'owner' FROM generate_series(1, %s) AS n",
            (MEMBERS,),
        )
        conn.execute(
            'INSERT INTO phone_connect_codes (code_sha256, user_key, project_id, device_name, platform, '
            'challenge, state, expires_at) SELECT sha256(convert_to(n::text, %s)), %s, %s, %s, %s, %s, %s, '
            "now() + interval '5 minutes' FROM generate_series(1, %s) AS n",
            ('UTF8', owner, project, 'Phone', 'ios', 'x' * 43, 's', CODES),
        )
        conn.execute('RESET session_replication_role')
        analyse(conn, 'project_members', 'phone_connect_codes')
        row = conn.execute("SELECT sha256(convert_to('77', 'UTF8'))").fetchone()
        assert row is not None
        digest = row[0]
        yield conn, {'slug': slug, 'user': owner, 'digest': digest, 'now': '2999-01-01T00:00:00Z'}


def _plan(conn: Any, statement: Any, params: dict[str, Any]) -> str:
    rows = app_explain(conn, 'EXPLAIN ' + _text(statement), params, actor=params.get('user'))
    return '\n'.join(r[0] for r in rows.fetchall())


def test_the_owned_library_is_found_by_its_slug_and_the_members_key(planner: Any) -> None:
    conn, params = planner
    found = _plan(conn, repo.OWNED_SQL, {'slug': params['slug'], 'user': params['user']})
    assert 'Seq Scan' not in found, found
    assert 'uq_projects_slug' in found, found
    # measured: the slug finds the project, then ``uq_project_members_owner`` (the partial unique index
    # of the role ``owner``, one row per project) finds the owner and the person is a filter on that row
    assert 'uq_project_members_owner' in found, found


def test_a_code_is_locked_by_the_primary_key_of_its_table(planner: Any) -> None:
    conn, params = planner
    found = _plan(conn, repo.LOCK_SQL, {'digest': params['digest'], 'now': params['now']})
    assert 'pk_phone_connect_codes' in found, found
    assert 'Seq Scan' not in found, found


def test_a_code_is_spent_by_the_primary_key_of_its_table(planner: Any) -> None:
    conn, params = planner
    found = _plan(conn, repo.USE_SQL, {'digest': params['digest'], 'now': params['now']})
    assert 'pk_phone_connect_codes' in found, found
    assert 'Seq Scan' not in found, found
