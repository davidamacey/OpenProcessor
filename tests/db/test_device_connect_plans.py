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

from src.db.repos import phone_connect as repo, phone_pairing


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


# --- the pairing statements (src.db.repos.phone_pairing, revision 0064) ---------------------------


@pytest.fixture(scope='module')
def pairing_planner(planner: Any) -> Any:
    """``CODES`` pairing rows beside the browser-path codes, every one with its own ``pairing_id``."""
    conn, params = planner
    conn.execute('SET session_replication_role = replica')
    conn.execute(
        'INSERT INTO phone_connect_codes (code_sha256, user_key, project_id, pairing_id, expires_at) '
        "SELECT sha256(convert_to('p' || n::text, 'UTF8')), %s, c.project_id, gen_random_uuid(), "
        "now() + interval '5 minutes' FROM generate_series(1, %s) AS n "
        'CROSS JOIN (SELECT project_id FROM phone_connect_codes LIMIT 1) AS c',
        (params['user'], CODES),
    )
    conn.execute('RESET session_replication_role')
    analyse(conn, 'phone_connect_codes')
    row = conn.execute(
        'SELECT pairing_id, code_sha256 FROM phone_connect_codes WHERE pairing_id IS NOT NULL LIMIT 1'
    ).fetchone()
    assert row is not None
    return conn, {**params, 'pairing': row[0], 'digest': row[1]}


@pytest.mark.parametrize(
    ('name', 'extra'),
    [
        ('PREVIEW_SQL', {}),
        (
            'CLAIM_SQL',
            {'device_name': 'Phone', 'platform': 'ios', 'challenge': 'c' * 43},
        ),
        ('LOCK_SQL', {}),
        ('POLLED_SQL', {}),
    ],
)
def test_the_phone_finds_a_pairing_by_the_primary_key(
    pairing_planner: Any, name: str, extra: dict[str, Any]
) -> None:
    conn, params = pairing_planner
    found = _plan(
        conn,
        getattr(phone_pairing, name),
        {'digest': params['digest'], 'now': params['now'], **extra},
    )
    assert 'pk_phone_connect_codes' in found, found
    assert 'Seq Scan on phone_connect_codes' not in found, found


@pytest.mark.parametrize('name', ['STATUS_SQL', 'APPROVE_SQL', 'DENY_SQL'])
def test_the_computer_finds_its_pairing_by_the_public_id(pairing_planner: Any, name: str) -> None:
    conn, params = pairing_planner
    found = _plan(
        conn,
        getattr(phone_pairing, name),
        {'pairing': params['pairing'], 'user': params['user'], 'now': params['now']},
    )
    assert 'uq_phone_connect_codes_pairing_id' in found, found
    assert 'Seq Scan' not in found, found
