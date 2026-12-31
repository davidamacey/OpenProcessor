"""Plans of the statements of chapter 13 (pending the wave run: needs PostgreSQL 18).

The frame: a project beside a neighbour that holds as many rows, every seeded table loaded by one
``generate_series`` statement with the foreign-key triggers off, analysed, the planner on its defaults. Every
plan runs as the application role (``_app_plan.app_explain``), under row security, as the product runs a
statement. A lane that writes a statement of INTERFACE section 4 appends one function that reads its plan.

A3 (lane B13): the membership of a (project, person) pair, read by ``op_bind_scope`` and by ``bind_path_project``,
on the primary key of ``project_members``.

A6 and the libraries a key may be limited to (lane L-KEY): the person's key page, its count and the owned
libraries, read from ``src/db/repos/api_keys.py``.
A8 (lane L-PK): the passkey statements of ``src/db/repos/accounts.py`` and the single-use spend of a passkey
ceremony in ``auth_flows`` (A9, by its public id).
A9, A11 (lane L-OIDC): a provider flow by the hash of its state and the browser's, claimed in one update; a
person by (issuer, subject) through ``uq_users_oidc``.

A1, A2, A9, A11, A14 (lane L-AU): the sign-in statements of ``src/db/repos/accounts.py``, planned as the
application role under the system actor (a lookup runs before anyone is known), which ``as_app`` binds
through ``op_bind_scope`` by default.

A16 (lane L-QT): the counter slots of a person's owned projects by the counter's primary key, and the person's
quota row by the primary key of ``users``, with and without the row lock of the keep.

A5, A10, A12, A15 (lane L-ADM): a person's live sessions, the administrator's list of people and the audit log, each
keyset-paged and read from the index named for it with no sort step.
"""

from __future__ import annotations

import datetime as dt
import re
import uuid
from collections.abc import Callable
from typing import Any

import psycopg
import pytest
from _accounts_rows import person
from _plan_seed import analyse
from _research_seed import make_project
from _site_plan import capturing, check_captured, explain, undone_session
from fixtures.seed_cache import Seed, seed_handle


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
        "SELECT gen_random_uuid(), 1000000 + mod(n, 1000), 'owner' FROM generate_series(1, %s) AS n",
        (MEMBERS,),
    )


PROJECTS = 20_000
"""Projects behind the first memberships. Without them ``projects`` holds one row and no statistics: the planner then
guesses a small table, and reading all of it costs about as much as the person's memberships (it flipped on 31 Dec 2026)."""


@seeded('projects')
def _projects(conn: Any, _project: uuid.UUID, base: int) -> None:
    if base:
        return
    conn.execute(
        'INSERT INTO projects (id, slug, display_name, status, storage_prefix, model_prefix, '
        "mlflow_experiment, created_by) SELECT m.project_id, 's' || n, 'Library ' || n, 'active', "
        "'projects/s' || n, 's' || n || '__', 's' || n, 'test' "
        'FROM (SELECT project_id, row_number() OVER () AS n FROM project_members '
        'WHERE user_key >= 1000000 LIMIT %s) AS m',
        (PROJECTS,),
    )


def _seed(conn: psycopg.Connection) -> dict[str, Any]:
    """A project with its owner member among ``MEMBERS`` other memberships, every table loaded."""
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
    return {'project': str(project), 'owner': owner}


PG_SEED = Seed(_seed)
"""No ``defer_foreign_keys``: the loaders run under ``session_replication_role = replica`` and write the
memberships, keys and sessions of people the seed does not create; re-added keys would refuse them."""


@pytest.fixture(scope='module')
def planner(pg):
    """``(connection, params)``: a project with its owner member among ``MEMBERS`` other memberships."""
    handle = seed_handle(pg, PG_SEED)
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        yield conn, {'p': uuid.UUID(handle['project']), 'u': handle['owner']}


def test_a3_the_membership_of_a_project_and_a_person_probes_both_columns_of_an_index(
    planner,
) -> None:
    conn, params = planner
    found = explain(
        conn,
        'SELECT 1 FROM project_members m WHERE m.project_id = %(p)s AND m.user_key = %(u)s',
        params,
        bodies=False,
    )
    # the key is (project, person) and ``ix_project_members_user`` is (person, project): both answer a pair with
    # one probe on both columns, and the planner takes whichever it prices lower
    assert re.search(r'using (pk_project_members|ix_project_members_user) ', found), found
    cond = re.search(r'Index Cond: (.*)', found)
    assert cond, found
    assert 'user_key = ' in cond.group(1), found
    assert 'project_id = ' in cond.group(1), found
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
        "INSERT INTO users (email, role, state, delete_after) SELECT 'seed' || n || '@example.test', 'user', "
        "CASE WHEN mod(n, 500) = 0 THEN 'deleting' ELSE 'active' END, "
        "CASE WHEN mod(n, 500) = 0 THEN now() + (mod(n, 20) - 10) * interval '1 day' END "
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


AUDIT = 300_000


@seeded('audit_events')
def _audit(conn: Any, _project: uuid.UUID, base: int) -> None:
    """A log of many people over time: eight kinds, a thousand subjects, one row a minute."""
    if base:
        return
    conn.execute(
        'INSERT INTO audit_events (at, kind, outcome, subject_user_key, actor_user_key) '
        "SELECT now() - n * interval '1 minute', "
        "(ARRAY['sign_in','sign_in_failed','sign_out','reauth','user_changed','password_changed',"
        "'session_revoked','rate_limited'])[1 + mod(n, 8)], 'ok', 1000000 + mod(n, 1000), 1000000 + mod(n, 7) "
        'FROM generate_series(1, %s) AS n',
        (AUDIT,),
    )


def _digest(conn: Any, text: str) -> bytes:
    return conn.execute("SELECT sha256(convert_to(%s, 'UTF8'))", (text,)).fetchone()[0]


def test_a1_a_session_by_the_hash_of_its_token_reads_the_unique_index(planner) -> None:
    conn, _ = planner
    found = explain(
        conn,
        'SELECT s.session_key, u.role, u.state FROM user_sessions s '
        'JOIN users u ON u.user_key = s.user_key WHERE s.token_sha256 = %(h)s',
        {'h': _digest(conn, '1-s')},
        bodies=False,
    )
    assert 'uq_user_sessions_token_sha256' in found, found
    assert 'Seq Scan' not in found, found


def test_a2_a_key_by_the_hash_of_its_secret_reads_the_unique_index(planner) -> None:
    conn, _ = planner
    found = explain(
        conn,
        'SELECT k.key_key, u.state FROM api_keys k LEFT JOIN users u ON u.user_key = k.user_key '
        'WHERE k.secret_sha256 = %(h)s',
        {'h': _digest(conn, '1-k')},
        bodies=False,
    )
    assert 'uq_api_keys_secret_sha256' in found, found
    assert 'Seq Scan' not in found, found


def test_a9_a_setup_link_by_the_hash_of_its_token_reads_the_unique_index(planner) -> None:
    conn, _ = planner
    found = explain(
        conn,
        "SELECT id, expires_at, user_key FROM auth_flows WHERE token_sha256 = %(h)s AND kind = 'setup' "
        'AND used_at IS NULL AND expires_at > now()',
        {'h': _digest(conn, '1-f')},
        bodies=False,
    )
    assert 'uq_auth_flows_token_sha256' in found, found
    assert 'Seq Scan' not in found, found


def test_a9_a_new_setup_link_finds_the_persons_earlier_unused_ones_by_the_partial_index(
    planner,
) -> None:
    conn, params = planner
    found = explain(
        conn,
        "UPDATE auth_flows SET used_at = now() WHERE kind = 'setup' AND user_key = %(u)s "
        'AND used_at IS NULL',
        params,
        bodies=False,
    )
    assert 'ix_auth_flows_setup_user' in found, found
    assert 'Seq Scan' not in found, found


def test_a11_a_person_by_email_reads_the_case_insensitive_unique_index(planner) -> None:
    conn, _ = planner
    # the lookup is ``user_key = op_user_key_by_email(:e)``: the function's own plan reads ``uq_users_email``
    # (``lower(email)`` cannot be an index condition under the policy), the outer statement the primary key
    found = explain(
        conn,
        'SELECT user_key, state, password_hash FROM users '
        'WHERE user_key = public.op_user_key_by_email(%(e)s)',
        {'e': 'Seed77@Example.test'},
        project=None,
        bodies=True,
    )
    assert 'uq_users_email' in found, found
    assert 'Seq Scan on users' not in found, (
        found
    )  # the notices of the role set-up carry catalogue scans


def test_a14_expired_sessions_and_flows_are_found_by_their_expiry_index(planner) -> None:
    conn, _ = planner
    sessions = explain(
        conn,
        'DELETE FROM user_sessions WHERE session_key IN '
        '(SELECT session_key FROM user_sessions WHERE expires_at < now() LIMIT 5000)',
        {},
        bodies=False,
    )
    assert 'ix_user_sessions_expires' in sessions, sessions
    flows = explain(
        conn,
        'DELETE FROM auth_flows WHERE flow_key IN '
        '(SELECT flow_key FROM auth_flows WHERE expires_at < now() LIMIT 5000)',
        {},
        bodies=False,
    )
    assert 'ix_auth_flows_expires' in flows, flows


def test_a5_a_persons_live_sessions_page_by_the_seen_index_without_a_sort(planner) -> None:
    conn, _ = planner
    found = explain(
        conn,
        'SELECT s.session_key, s.id, s.auth_method, s.created_at, s.last_seen_at, s.expires_at, '
        'host(s.ip), s.user_agent FROM user_sessions s WHERE s.user_key = %(u)s '
        'AND s.revoked_at IS NULL AND s.expires_at > now() AND s.idle_expires_at > now() '
        'AND (s.last_seen_at, s.session_key) < (now(), 9223372036854775807) '
        'ORDER BY s.last_seen_at DESC, s.session_key DESC LIMIT 51',
        {'u': 1000001},
        bodies=False,
    )
    assert 'ix_user_sessions_user_seen' in found, found
    assert 'Sort' not in found, found
    assert 'Seq Scan' not in found, found


def test_a10_the_list_of_people_pages_newest_first_on_its_index_with_and_without_a_state(
    planner,
) -> None:
    conn, _ = planner
    for where, index in (
        ("u.state <> 'deleted'", 'ix_users_created'),
        ("u.state = 'disabled'", 'ix_users_state_created'),
    ):
        found = explain(
            conn,
            'SELECT u.user_key, u.id, u.email, u.display_name, u.role, u.is_owner, u.state, '
            'u.quota_bytes, u.created_at, u.last_sign_in_at, u.disabled_at, u.delete_after '
            f'FROM users u WHERE {where} '
            'AND (u.created_at, u.user_key) < (now(), 9223372036854775807) '
            'ORDER BY u.created_at DESC, u.user_key DESC LIMIT 51',
            {},
            bodies=False,
        )
        assert index in found, found
        assert 'Sort' not in found, found


def test_a12_the_audit_log_reads_the_index_of_its_filter_without_a_sort(planner) -> None:
    conn, _ = planner
    base = (
        'SELECT e.event_key, e.id, e.at, e.kind, e.outcome, a.display_name, s.display_name '
        'FROM audit_events e LEFT JOIN users a ON a.user_key = e.actor_user_key '
        'LEFT JOIN users s ON s.user_key = e.subject_user_key WHERE {where} '
        'AND (e.at, e.event_key) < (now(), 9223372036854775807) '
        'ORDER BY e.at DESC, e.event_key DESC LIMIT 51'
    )
    for where, index in (
        ('e.subject_user_key = 1000001', 'ix_audit_events_subject'),
        ("e.kind = 'sign_in_failed'", 'ix_audit_events_kind'),
        ("e.at >= now() - interval '30 days'", 'ix_audit_events_at'),
    ):
        found = explain(conn, base.format(where=where), {}, bodies=False)
        assert index in found, found
        assert 'Sort' not in found, found
        assert 'Seq Scan on audit_events' not in found, found


def test_a12_the_audit_total_is_counted_up_to_its_cap_from_the_index_of_its_filter(planner) -> None:
    conn, _ = planner
    base = 'SELECT count(*) FROM (SELECT 1 FROM audit_events e WHERE {where} LIMIT 10000) q'
    for where, index in (
        ('e.subject_user_key = 1000001', 'ix_audit_events_subject'),
        ("e.kind = 'sign_in_failed'", 'ix_audit_events_kind'),
        ("e.at >= now() - interval '30 days'", 'ix_audit_events_at'),
    ):
        found = explain(conn, base.format(where=where), {}, bodies=False)
        assert index in found, found
        assert 'Seq Scan on audit_events' not in found, found


def test_a15_people_due_for_deletion_are_found_by_the_partial_index(planner) -> None:
    conn, _ = planner
    found = explain(
        conn,
        "SELECT u.user_key, u.id FROM users u WHERE u.state = 'deleting' AND u.delete_after <= now() "
        'ORDER BY u.delete_after LIMIT 50',
        {},
        bodies=False,
    )
    assert 'ix_users_delete_after' in found, found
    assert 'Sort' not in found, found


# --- lane L-KEY: the key statements of src/db/repos/api_keys.py --------------------------------------

PERSON_WITH_KEYS = 1_000_000
"""The person the key list is planned for: the seeded ``api_keys`` give every person about one key, so this
one is given sixty more (a person who has made many)."""


@seeded('api_keys')
def _person_keys(conn: Any, _project: uuid.UUID, base: int) -> None:
    if base:
        return
    conn.execute(
        'INSERT INTO api_keys (kind, user_key, name, prefix, secret_sha256, scopes, created_at, '
        'revoked_at) '
        f"SELECT 'person', {PERSON_WITH_KEYS}, 'many', 'abcd1234', {_HASH % 'm'}, "
        "ARRAY['library.read'], now() - n * interval '1 minute', "
        'CASE WHEN n % 10 = 0 THEN now() ELSE NULL END FROM generate_series(1, 60) AS n'
    )


def _named(statement: str) -> str:
    """The application's ``:name`` parameters as psycopg's ``%(name)s``."""
    import re

    return re.sub(r'(?<![:\w]):(\w+)', r'%(\1)s', statement)


def test_a6_a_persons_key_page_reads_the_list_index_in_order_without_a_sort(planner) -> None:
    from src.db.repos.api_keys import person_keys_statement

    conn, _ = planner
    statement, params = person_keys_statement(PERSON_WITH_KEYS, after=None, limit=20)
    found = explain(conn, _named(statement), params, bodies=False)
    assert 'ix_api_keys_user_created' in found, found
    assert 'Seq Scan' not in found, found
    assert 'Sort' not in found, found
    later, params = person_keys_statement(
        PERSON_WITH_KEYS,
        after=[dt.datetime.now(dt.UTC), 1_000_000],
        limit=20,
    )
    found = explain(conn, _named(later), params, bodies=False)
    assert 'ix_api_keys_user_created' in found, found
    assert 'Sort' not in found, found


def test_a6_counting_a_persons_live_keys_reads_the_same_partial_index(planner) -> None:
    conn, _ = planner
    found = explain(
        conn,
        "SELECT count(*) FROM api_keys WHERE user_key = %(u)s AND kind = 'person' "
        'AND revoked_at IS NULL',
        {'u': PERSON_WITH_KEYS},
        bodies=False,
    )
    assert 'ix_api_keys_user_created' in found, found
    assert 'Seq Scan' not in found, found


def test_the_libraries_a_person_may_limit_a_key_to_read_the_membership_index(planner) -> None:
    conn, params = planner
    found = explain(
        conn,
        'SELECT p.id, p.display_name FROM projects p JOIN project_members m ON m.project_id = p.id '
        "WHERE m.user_key = %(u)s AND m.role = 'owner' AND p.status <> 'deleting' "
        'ORDER BY m.project_id DESC LIMIT 200',
        params,
        bodies=False,
    )
    assert 'ix_project_members_user' in found, found
    assert 'Seq Scan on project_members' not in found, found


@seeded('user_source_roots')
def _source_roots(conn: Any, _project: uuid.UUID, base: int) -> None:
    """Two granted roots for each of the first people (the foreign keys are off while seeding)."""
    if base:
        return
    conn.execute(
        'INSERT INTO user_source_roots (user_key, root_name) '
        "SELECT 1000000 + (n %% %s), 'root' || (n / %s) FROM generate_series(1, %s) AS n",
        (USERS, USERS, 2 * USERS - 1),
    )


def test_a4_the_projects_of_a_person_are_found_by_the_member_index(planner) -> None:
    """The project list of ``src/db/repos/projects.py`` (``list_page_stmt`` with ``member_of``): the
    person's own members first, then their projects by the primary key."""
    conn, params = planner
    found = explain(
        conn,
        'SELECT p.id, p.slug FROM projects p WHERE p.status = ANY(%(statuses)s) AND NOT p.reserved '
        'AND p.id IN (SELECT m.project_id FROM project_members m WHERE m.user_key = %(u)s) '
        'ORDER BY p.slug LIMIT 51',
        {**params, 'statuses': ['active', 'archived']},
        bodies=False,
    )
    assert 'ix_project_members_user' in found, found
    assert 'Seq Scan on project_members' not in found, found


def test_the_libraries_a_delete_waits_on_are_found_by_the_member_index(planner) -> None:
    """``account_usage.waiting_library_names``: the owners' members of the people whose grace ended, then
    their projects by the primary key."""
    conn, params = planner
    found = explain(
        conn,
        'SELECT m.user_key, p.display_name FROM project_members m JOIN projects p ON p.id = m.project_id '
        "WHERE m.user_key = ANY(%(keys)s) AND m.role = 'owner' AND p.status NOT IN ('deleting', 'deleted') "
        'ORDER BY p.display_name',
        {'keys': [params['u']]},
        bodies=False,
    )
    assert 'ix_project_members_user' in found, found
    assert 'Seq Scan on project_members' not in found, found


JOB_KEYS = 20_000
JOBS = 5_000


@seeded('api_keys')
def _job_keys(conn: Any, _project: uuid.UUID, base: int) -> None:
    """Job keys of ``JOBS`` jobs (a few each), most revoked: the live ones are what A7 finds."""
    if base:
        return
    conn.execute(
        'INSERT INTO api_keys (kind, user_key, job_id, name, prefix, secret_sha256, scopes, '
        'expires_at, revoked_at) '
        f"SELECT 'job', 1000000 + mod(n, {USERS}), "
        "('00000000-0000-4000-8000-' || lpad((n %% %s)::text, 12, '0'))::uuid, 'job', 'abcd1234', "
        f"{_HASH % 'j'}, ARRAY['curation.write'], now() + interval '1 hour', "
        'CASE WHEN mod(n, 20) = 0 THEN NULL ELSE now() END FROM generate_series(1, %s) AS n',
        (JOBS, JOB_KEYS),
    )


def test_a7_the_live_keys_of_a_job_are_found_by_the_job_index(planner) -> None:
    conn, _ = planner
    found = explain(
        conn,
        'UPDATE api_keys SET revoked_at = now() WHERE job_id = ANY(%(ids)s::uuid[]) '
        'AND revoked_at IS NULL',
        {'ids': ['00000000-0000-4000-8000-000000000007']},
        bodies=False,
    )
    assert 'ix_api_keys_job' in found, found
    assert 'Seq Scan' not in found, found


SERVICE_KEYS = 20_000


@seeded('api_keys')
def _service_keys(conn: Any, _project: uuid.UUID, base: int) -> None:
    """Many earlier (revoked) keys of two services and one live key each: the live ones are what a new key
    retires."""
    if base:
        return
    conn.execute(
        'INSERT INTO api_keys (kind, service_name, name, prefix, secret_sha256, scopes, revoked_at) '
        "SELECT 'service', CASE WHEN mod(n, 2) = 0 THEN 'detection-worker' ELSE 'vlm-worker' END, 'svc', "
        f"'abcd1234', {_HASH % 's'}, ARRAY['events.publish'], "
        'CASE WHEN n <= 2 THEN NULL ELSE now() END FROM generate_series(1, %s) AS n',
        (SERVICE_KEYS,),
    )


def test_a_new_service_key_finds_the_live_keys_of_its_service_by_the_partial_index(planner) -> None:
    conn, _ = planner
    found = explain(
        conn,
        "UPDATE api_keys SET revoked_at = now() WHERE kind = 'service' "
        'AND service_name = %(n)s AND revoked_at IS NULL RETURNING id',
        {'n': 'vlm-worker'},
        bodies=False,
    )
    assert 'ix_api_keys_service_live' in found, found
    assert 'Seq Scan' not in found, found


def test_a_dead_job_key_is_found_by_the_expiry_partial_index(planner) -> None:
    conn, _ = planner
    found = explain(
        conn,
        "DELETE FROM api_keys WHERE key_key IN (SELECT key_key FROM api_keys WHERE kind = 'job' "
        "AND expires_at < now() - interval '30 days' LIMIT 1000)",
        {},
        bodies=False,
    )
    assert 'ix_api_keys_job_expiry' in found, found
    assert 'Seq Scan' not in found, found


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
    found = explain(
        conn,
        'SELECT passkey_key, id, credential_id, public_key, sign_count, transports, aaguid, backup_eligible, '
        'backed_up, name, created_at, last_used_at FROM passkeys WHERE user_key = %(u)s '
        "AND (created_at, passkey_key) > (now() - interval '1 day', 0) "
        'ORDER BY created_at, passkey_key LIMIT 51',
        params,
        bodies=False,
    )
    assert 'ix_passkeys_user' in found, found
    assert 'Seq Scan' not in found, found


def test_a8_a_passkey_by_the_credential_id_the_authenticator_answered_reads_the_unique_index(
    planner,
) -> None:
    conn, _ = planner
    found = explain(
        conn,
        'SELECT passkey_key, user_key, public_key, sign_count FROM passkeys WHERE credential_id = %(c)s',
        {'c': _digest(conn, '1-p')},
        bodies=False,
    )
    assert 'uq_passkeys_credential_id' in found, found
    assert 'Seq Scan' not in found, found


def test_a8_a_persons_own_passkey_by_its_public_id_probes_the_id_or_the_persons_index(
    planner,
) -> None:
    conn, params = planner
    found = explain(
        conn,
        'DELETE FROM passkeys WHERE id = %(id)s AND user_key = %(u)s',
        {**params, 'id': uuid.uuid4()},
        bodies=False,
    )
    # ``uq_passkeys_id`` answers the id, ``ix_passkeys_user`` the person (a handful of rows, the id is then a
    # filter): both are bounded probes and the planner takes the cheaper of two equal ones
    assert re.search(r'using (uq_passkeys_id|ix_passkeys_user) ', found), found
    assert 'Seq Scan on passkeys' not in found, found


def test_a9_a_ceremony_is_spent_by_its_public_id_in_one_update(planner) -> None:
    conn, _ = planner
    found = explain(
        conn,
        "UPDATE auth_flows SET used_at = now() WHERE id = %(id)s AND kind = 'passkey_sign_in' "
        'AND used_at IS NULL AND expires_at > now() RETURNING challenge, user_key, session_key',
        {'id': uuid.uuid4()},
        bodies=False,
    )
    assert 'uq_auth_flows_id' in found, found
    assert 'Seq Scan' not in found, found


def test_a8_the_last_way_in_check_locks_the_person_and_counts_their_other_passkeys_by_index(
    planner,
) -> None:
    conn, params = planner
    found = explain(
        conn,
        'SELECT u.password_hash IS NOT NULL, u.oidc_subject IS NOT NULL, (SELECT count(*) FROM passkeys p '
        'WHERE p.user_key = u.user_key AND p.id <> %(id)s) FROM users u WHERE u.user_key = %(u)s FOR UPDATE',
        {**params, 'id': uuid.uuid4()},
        bodies=False,
    )
    assert 'ix_passkeys_user' in found, found
    assert 'Seq Scan' not in found, found


@seeded('users')
def _oidc_users(conn: Any, _project: uuid.UUID, base: int) -> None:
    """Provider accounts for a share of the people: the unique (issuer, subject) index has real rows."""
    if base:
        return
    conn.execute(
        'UPDATE users SET oidc_issuer = %s, oidc_subject = %s || user_key '
        "WHERE email LIKE 'seed%%' AND user_key %% 2 = 0",
        ('https://idp.example.test', 'sub-'),
    )


def test_a11_a_person_by_issuer_and_subject_reads_the_unique_index(planner) -> None:
    conn, _ = planner
    (subject,) = conn.execute(
        "SELECT oidc_subject FROM users WHERE oidc_issuer = 'https://idp.example.test' LIMIT 1"
    ).fetchone()
    found = explain(
        conn,
        'SELECT user_key, state, role FROM users WHERE oidc_issuer = %(i)s AND oidc_subject = %(s)s',
        {'i': 'https://idp.example.test', 's': subject},
        bodies=False,
    )
    assert 'uq_users_oidc' in found, found
    assert 'Seq Scan' not in found, found


def test_a9_a_provider_flow_is_claimed_through_the_state_hash_unique_index(planner) -> None:
    conn, _ = planner
    found = explain(
        conn,
        'UPDATE auth_flows SET used_at = now() WHERE token_sha256 = %(h)s AND browser_sha256 = %(b)s '
        "AND kind IN ('oidc_sign_in', 'oidc_reauth') AND used_at IS NULL AND expires_at > now() "
        'RETURNING id, kind, nonce, code_verifier, return_to, user_key, session_key, created_at',
        {'h': _digest(conn, '1-f'), 'b': _digest(conn, 'browser')},
        bodies=False,
    )
    assert 'uq_auth_flows_token_sha256' in found, found
    assert 'Seq Scan' not in found, found


def test_the_projects_a_person_owns_are_found_by_the_member_index(planner) -> None:
    """``owned_project_ids``: the set a cross-project act (an erasure walk, a calendar revoke check, a model
    share) stays inside, by ``ix_project_members_user``."""
    conn, params = planner
    found = explain(
        conn,
        'SELECT m.project_id FROM project_members m WHERE m.user_key = %(u)s AND m.role = %(r)s',
        {**params, 'r': 'owner'},
        bodies=False,
    )
    assert 'ix_project_members_user' in found, found
    assert 'Seq Scan' not in found, found


def test_the_owner_of_a_project_is_found_by_the_one_owner_index(planner) -> None:
    """``owner_key_of`` (a global event stamped with its owner): the partial unique index of the one owner a
    project has (``uq_project_members_owner``), whose predicate is the statement's."""
    conn, params = planner
    found = explain(
        conn,
        'SELECT m.user_key FROM project_members m WHERE m.project_id = %(p)s AND m.role = %(r)s',
        {**params, 'r': 'owner'},
        bodies=False,
    )
    assert 'uq_project_members_owner' in found, found
    assert 'Seq Scan' not in found, found


def test_a17_the_source_roots_of_a_person_read_the_primary_key(planner) -> None:
    conn, _ = planner
    found = explain(
        conn,
        'SELECT root_name FROM user_source_roots WHERE user_key = %(u)s',
        {'u': 1000007},
        bodies=False,
    )
    assert 'pk_user_source_roots' in found, found
    assert 'Seq Scan' not in found, found


def test_the_pin_hash_is_set_by_the_primary_key_of_the_person(planner) -> None:
    """``account_pin.set_pin_hash``: one person's row."""
    conn, params = planner
    found = explain(
        conn,
        'UPDATE users SET pin_hash = %(h)s, updated_at = now() WHERE user_key = %(u)s',
        {**params, 'h': 'x'},
        bodies=False,
    )
    assert 'pk_users' in found, found
    assert 'Seq Scan' not in found, found


def test_the_folder_opens_and_extends_on_the_primary_key_of_one_session(planner) -> None:
    """``account_pin.open_elevation`` and ``extend_elevation`` (the compare-and-swap on the end read)."""
    conn, _ = planner
    opened = explain(
        conn,
        "UPDATE user_sessions SET elevated_at = now(), elevated_until = now() + interval '15 minutes' "
        'WHERE session_key = %(k)s AND revoked_at IS NULL',
        {'k': 1},
        bodies=False,
    )
    extended = explain(
        conn,
        "UPDATE user_sessions SET elevated_until = now() + interval '20 minutes' "
        'WHERE session_key = %(k)s AND elevated_until = now() AND revoked_at IS NULL',
        {'k': 1},
        bodies=False,
    )
    for found in (opened, extended):
        assert 'pk_user_sessions' in found, found
        assert 'Seq Scan' not in found, found


def test_a_pin_change_shuts_the_folder_on_the_live_sessions_of_the_person_by_index(planner) -> None:
    """``account_pin.end_user_elevation``: the person's live sessions, the index of A5."""
    conn, _ = planner
    found = explain(
        conn,
        'UPDATE user_sessions SET elevated_at = NULL, elevated_until = NULL WHERE user_key = %(u)s '
        'AND revoked_at IS NULL AND elevated_until IS NOT NULL',
        {'u': 1000001},
        bodies=False,
    )
    assert 'ix_user_sessions_user_seen' in found, found
    assert 'Seq Scan' not in found, found


COUNTED_PROJECTS = 5_000
"""Projects with a counter row of uploaded originals: the planner must pick the person's few by key."""


@seeded('project_data_sizes')
def _counters(conn: Any, _project: uuid.UUID, base: int) -> None:
    """``COUNTED_PROJECTS`` other projects, each with the eight slots of its two kinds (the foreign key is off)."""
    if base:
        return
    conn.execute(
        'INSERT INTO project_data_sizes (project_id, kind, slot, bytes, rows) '
        'SELECT gen_random_uuid(), k, s, 1000, 1 FROM generate_series(1, %s) AS n, '
        "unnest(ARRAY['uploaded_originals', 'items']) AS k, generate_series(0, 7) AS s",
        (COUNTED_PROJECTS,),
    )


def test_a16_the_uploaded_bytes_of_the_owned_projects_read_the_counter_primary_key(planner) -> None:
    """``account_usage.uploaded_bytes``: the slots of each of the person's projects, on the primary key
    (``project_id``, ``kind``, ``slot``), never a scan of the counters of every project."""
    conn, params = planner
    found = explain(
        conn,
        'SELECT d.project_id, sum(d.bytes) FROM project_data_sizes d WHERE d.project_id = ANY(%(ids)s) '
        "AND d.kind = 'uploaded_originals' GROUP BY d.project_id",
        {'ids': [params['p'], uuid.uuid4()]},
        bodies=False,
    )
    assert 'pk_project_data_sizes' in found, found
    assert 'Seq Scan' not in found, found


def test_a16_the_quota_of_a_person_reads_the_users_primary_key(planner) -> None:
    """``account_usage.limit_of``."""
    conn, params = planner
    found = explain(
        conn, 'SELECT quota_bytes FROM users WHERE user_key = %(u)s', params, bodies=False
    )
    assert 'pk_users' in found, found
    assert 'Seq Scan' not in found, found


def test_c_thumbsize_a_persons_ui_preferences_read_the_users_primary_key(planner) -> None:
    """``ui_preferences.read``, with and without the row lock: one row by ``pk_users``."""
    conn, params = planner
    for lock in ('', ' FOR UPDATE'):
        found = explain(
            conn,
            f'SELECT ui_preferences FROM users WHERE user_key = %(u)s{lock}',
            params,
            bodies=False,
        )
        assert 'pk_users' in found, found
        assert 'Seq Scan' not in found, found


def test_c_thumbsize_a_persons_ui_preferences_are_written_by_the_users_primary_key(
    planner,
) -> None:
    """``ui_preferences.write``: one row by ``pk_users``."""
    conn, params = planner
    found = explain(
        conn,
        "UPDATE users SET ui_preferences = '{}'::jsonb WHERE user_key = %(u)s",
        params,
        bodies=False,
    )
    assert 'pk_users' in found, found
    assert 'Seq Scan' not in found, found


@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_the_member_and_session_functions_read_their_indexes_as_the_application(
    planner,
) -> None:
    """``member_role``, ``projects_of``, ``owned_project_ids`` and ``set_session_issuer`` run in a
    rolled-back project transaction beside the seed's 200,000 memberships; the statements they send are
    explained as the application role."""
    from sqlalchemy import select

    from src.db.models import Project
    from src.db.repos import oidc_flows, project_members

    conn, params = planner
    project, person = params['p'], params['u']
    session_key = conn.execute('SELECT session_key FROM user_sessions LIMIT 1').fetchone()[0]
    with capturing() as recorder:
        async with undone_session(project) as session:
            recorder.step('role of a member', ('pk_project_members', 'ix_project_members_user'))
            await project_members.member_role(session, project, person)
            recorder.step('projects of a person', 'ix_project_members_user')
            await session.execute(select(Project.id).where(project_members.projects_of(person)))
            recorder.step('projects a person owns', 'ix_project_members_user')
            await project_members.owned_project_ids(session, person)
            recorder.step('issuer of a session', 'pk_user_sessions')
            await oidc_flows.set_session_issuer(session, session_key, 'https://idp.example.test')
    check_captured(conn, recorder, project=project, large={'project_members', 'user_sessions'})
