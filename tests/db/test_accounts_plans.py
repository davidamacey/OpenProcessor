"""Plans of the statements of chapter 13 (pending the wave run: needs PostgreSQL 18).

The frame: a project beside a neighbour that holds as many rows, every seeded table loaded by one
``generate_series`` statement with the foreign-key triggers off, analysed, the planner on its defaults. Every
plan runs as the application role (``_app_plan.app_explain``), under row security, as the product runs a
statement. A lane that writes a statement of INTERFACE section 4 appends one function that reads its plan.

A3 (lane B13): the membership of a (project, person) pair, read by ``op_bind_scope`` and by ``bind_path_project``,
on the primary key of ``project_members``.

A8 (lane L-PK): the passkey statements of ``src/db/repos/accounts.py`` and the single-use spend of a passkey
ceremony in ``auth_flows`` (A9, by its public id).

A1, A2, A9, A11, A14 (lane L-AU): the sign-in statements of ``src/db/repos/accounts.py``, planned as the
application role under the system actor (a lookup runs before anyone is known), which ``as_app`` binds
through ``op_bind_scope`` by default.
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


USERS = 100_000
SESSIONS = 200_000
KEYS = 100_000
FLOWS = 200_000
_HASH = "sha256(convert_to(n::text || '-%s', 'UTF8'))"


@seeded('users')
def _users(conn: Any, _project: uuid.UUID, base: int) -> None:
    if base:
        return
    conn.execute(
        "INSERT INTO users (email, role, state) SELECT 'seed' || n || '@example.test', 'user', 'active' "
        'FROM generate_series(1, %s) AS n',
        (USERS,),
    )


@seeded('user_sessions')
def _sessions(conn: Any, _project: uuid.UUID, base: int) -> None:
    """Most sessions live a long time; about one in a hundred has expired (the prune's target)."""
    if base:
        return
    conn.execute(
        'INSERT INTO user_sessions (user_key, token_sha256, auth_method, idle_expires_at, expires_at) '
        f"SELECT 1000000 + (n %% {USERS}), {_HASH % 's'}, 'password', now() + interval '1 day', "
        "now() + (CASE WHEN n %% 100 = 0 THEN interval '-2 days' ELSE interval '60 days' END) "
        'FROM generate_series(1, %s) AS n',
        (SESSIONS,),
    )


@seeded('api_keys')
def _keys(conn: Any, _project: uuid.UUID, base: int) -> None:
    if base:
        return
    conn.execute(
        'INSERT INTO api_keys (kind, user_key, name, prefix, secret_sha256, scopes) '
        f"SELECT 'person', 1000000 + (n %% {USERS}), 'k', 'abcd1234', {_HASH % 'k'}, "
        "ARRAY['library.read'] FROM generate_series(1, %s) AS n",
        (KEYS,),
    )


@seeded('auth_flows')
def _flows(conn: Any, _project: uuid.UUID, base: int) -> None:
    """Setup links: most used or past, a few thousand open (``ix_auth_flows_setup_user`` is partial)."""
    if base:
        return
    conn.execute(
        'INSERT INTO auth_flows (kind, token_sha256, user_key, expires_at, used_at) '
        f"SELECT 'setup', {_HASH % 'f'}, 1000000 + (n %% {USERS}), "
        "now() + (CASE WHEN n %% 100 = 0 THEN interval '-2 days' ELSE interval '2 days' END), "
        'CASE WHEN n %% 20 = 0 THEN NULL ELSE now() END FROM generate_series(1, %s) AS n',
        (FLOWS,),
    )


def _digest(conn: Any, text: str) -> bytes:
    return conn.execute("SELECT sha256(convert_to(%s, 'UTF8'))", (text,)).fetchone()[0]


def test_a1_a_session_by_the_hash_of_its_token_reads_the_unique_index(planner) -> None:
    conn, _ = planner
    found = _plan(
        conn,
        'SELECT s.session_key, u.role, u.state FROM user_sessions s '
        'JOIN users u ON u.user_key = s.user_key WHERE s.token_sha256 = %(h)s',
        {'h': _digest(conn, '1-s')},
    )
    assert 'uq_user_sessions_token_sha256' in found, found
    assert 'Seq Scan' not in found, found


def test_a2_a_key_by_the_hash_of_its_secret_reads_the_unique_index(planner) -> None:
    conn, _ = planner
    found = _plan(
        conn,
        'SELECT k.key_key, u.state FROM api_keys k LEFT JOIN users u ON u.user_key = k.user_key '
        'WHERE k.secret_sha256 = %(h)s',
        {'h': _digest(conn, '1-k')},
    )
    assert 'uq_api_keys_secret_sha256' in found, found
    assert 'Seq Scan' not in found, found


def test_a9_a_setup_link_by_the_hash_of_its_token_reads_the_unique_index(planner) -> None:
    conn, _ = planner
    found = _plan(
        conn,
        "SELECT id, expires_at, user_key FROM auth_flows WHERE token_sha256 = %(h)s AND kind = 'setup' "
        'AND used_at IS NULL AND expires_at > now()',
        {'h': _digest(conn, '1-f')},
    )
    assert 'uq_auth_flows_token_sha256' in found, found
    assert 'Seq Scan' not in found, found


def test_a9_a_new_setup_link_finds_the_persons_earlier_unused_ones_by_the_partial_index(
    planner,
) -> None:
    conn, params = planner
    found = _plan(
        conn,
        "UPDATE auth_flows SET used_at = now() WHERE kind = 'setup' AND user_key = %(u)s "
        'AND used_at IS NULL',
        params,
    )
    assert 'ix_auth_flows_setup_user' in found, found
    assert 'Seq Scan' not in found, found


def test_a11_a_person_by_email_reads_the_case_insensitive_unique_index(planner) -> None:
    conn, _ = planner
    found = _plan(
        conn,
        'SELECT user_key, state, password_hash FROM users WHERE lower(email) = %(e)s',
        {'e': 'seed77@example.test'},
    )
    assert 'uq_users_email' in found, found
    assert 'Seq Scan' not in found, found


def test_a14_expired_sessions_and_flows_are_found_by_their_expiry_index(planner) -> None:
    conn, _ = planner
    sessions = _plan(
        conn,
        'DELETE FROM user_sessions WHERE session_key IN '
        '(SELECT session_key FROM user_sessions WHERE expires_at < now() LIMIT 5000)',
        {},
    )
    assert 'ix_user_sessions_expires' in sessions, sessions
    flows = _plan(
        conn,
        'DELETE FROM auth_flows WHERE flow_key IN '
        '(SELECT flow_key FROM auth_flows WHERE expires_at < now() LIMIT 5000)',
        {},
    )
    assert 'ix_auth_flows_expires' in flows, flows


PASSKEYS = 100_000


@seeded('passkeys')
def _passkeys(conn: Any, _project: uuid.UUID, base: int) -> None:
    """A few passkeys for each of ``USERS`` people, so a person's list is a short range of a big table."""
    if base:
        return
    conn.execute(
        'INSERT INTO passkeys (user_key, credential_id, public_key, sign_count, backup_eligible, backed_up, name) '
        f"SELECT 1000000 + (n %% {USERS}), {_HASH % 'p'}, {_HASH % 'q'}, 0, false, false, 'seed' "
        'FROM generate_series(1, %s) AS n',
        (PASSKEYS,),
    )


def test_a8_a_persons_passkeys_are_a_keyset_range_of_the_person_and_creation_index(planner) -> None:
    conn, params = planner
    found = _plan(
        conn,
        'SELECT passkey_key, id, credential_id, public_key, sign_count, transports, aaguid, backup_eligible, '
        'backed_up, name, created_at, last_used_at FROM passkeys WHERE user_key = %(u)s '
        "AND (created_at, passkey_key) > (now() - interval '1 day', 0) "
        'ORDER BY created_at, passkey_key LIMIT 51',
        params,
    )
    assert 'ix_passkeys_user' in found, found
    assert 'Seq Scan' not in found, found


def test_a8_a_passkey_by_the_credential_id_the_authenticator_answered_reads_the_unique_index(
    planner,
) -> None:
    conn, _ = planner
    found = _plan(
        conn,
        'SELECT passkey_key, user_key, public_key, sign_count FROM passkeys WHERE credential_id = %(c)s',
        {'c': _digest(conn, '1-p')},
    )
    assert 'uq_passkeys_credential_id' in found, found
    assert 'Seq Scan' not in found, found


def test_a8_a_persons_own_passkey_by_its_public_id_reads_the_unique_index(planner) -> None:
    conn, params = planner
    found = _plan(
        conn,
        'DELETE FROM passkeys WHERE id = %(id)s AND user_key = %(u)s',
        {**params, 'id': uuid.uuid4()},
    )
    assert 'uq_passkeys_id' in found, found
    assert 'Seq Scan' not in found, found


def test_a9_a_ceremony_is_spent_by_its_public_id_in_one_update(planner) -> None:
    conn, _ = planner
    found = _plan(
        conn,
        "UPDATE auth_flows SET used_at = now() WHERE id = %(id)s AND kind = 'passkey_sign_in' "
        'AND used_at IS NULL AND expires_at > now() RETURNING challenge, user_key, session_key',
        {'id': uuid.uuid4()},
    )
    assert 'uq_auth_flows_id' in found, found
    assert 'Seq Scan' not in found, found


def test_a8_the_last_way_in_check_locks_the_person_and_counts_their_other_passkeys_by_index(
    planner,
) -> None:
    conn, params = planner
    found = _plan(
        conn,
        'SELECT u.password_hash IS NOT NULL, u.oidc_subject IS NOT NULL, (SELECT count(*) FROM passkeys p '
        'WHERE p.user_key = u.user_key AND p.id <> %(id)s) FROM users u WHERE u.user_key = %(u)s FOR UPDATE',
        {**params, 'id': uuid.uuid4()},
    )
    assert 'ix_passkeys_user' in found, found
    assert 'Seq Scan' not in found, found
