"""Revision 0036_accounts on a real PostgreSQL (pending the wave run): checks, keys, row security, the upgrade.

The checks and policies are those of chapter 13 INTERFACE section 4. Row security is proved as the application
role (``op_bind_scope`` binds the actor), because the owner and the superuser bypass it. PostgreSQL 18:
https://www.postgresql.org/docs/18/ddl-rowsecurity.html, https://www.postgresql.org/docs/18/sql-createpolicy.html.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _accounts_rows import api_key, member, owner_key, passkey, person, session
from _research_seed import make_profile, make_project
from _schema_head import HEAD
from _storage_seed import photo
from alembic import command
from psycopg import errors

from scripts.db import migrate


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

TABLES = (
    'users', 'user_sessions', 'api_keys', 'passkeys', 'auth_flows', 'project_members',
    'user_source_roots', 'audit_events',
)  # fmt: skip
_DATA_RIGHTS = ('SELECT', 'INSERT', 'UPDATE', 'DELETE')
PREVIOUS_HEAD = '0035_prints_books'
ACCOUNTS = '0036_accounts'
_FLOW = (
    "INSERT INTO auth_flows (kind, expires_at, return_to) VALUES ('passkey_sign_in', "
    "now() + interval '5 minutes', %s)"
)
_BIND = 'SELECT op_bind_scope(%s, %s, %s, %s)'
SEAM_TABLES = (
    'projects', 'jobs', 'claims', 'config_documents', 'assist_loop_runs', 'assist_loop_reviews',
    'privacy_policies',
)  # fmt: skip
_USER_ID_COLUMNS = (
    "SELECT count(*) FROM information_schema.columns WHERE table_schema = 'public' "
    "AND column_name LIKE '%%\\_user\\_id'"
)
_FILENODES = (
    'SELECT relname, pg_relation_filenode(oid) FROM pg_class WHERE relname = ANY(%s) '
    "AND relkind = 'r' ORDER BY relname"
)


@pytest.fixture(scope='module')
def super_conn(pg: PgDatabase):
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        yield conn


@pytest.fixture(scope='module')
def world(pg: PgDatabase, super_conn) -> dict[str, Any]:
    project = make_project(super_conn, f'acct-{uuid.uuid4().hex[:8]}')
    alice, bob = person(super_conn), person(super_conn)
    member(super_conn, project, alice)
    rows = {
        who: {'session': session(super_conn, key), 'passkey': passkey(super_conn, key),
              'key': api_key(super_conn, key)}
        for who, key in (('alice', alice), ('bob', bob))
    }  # fmt: skip
    return {'project': project, 'alice': alice, 'bob': bob, 'rows': rows}


def _bound(pg: PgDatabase, scope: str, pid, kind: str, user):
    conn = psycopg.connect(pg.conninfo('app'))
    conn.execute(_BIND, (scope, pid, kind, user))
    return conn


def test_every_table_forces_row_level_security(super_conn) -> None:
    rows = super_conn.execute(
        'SELECT relname FROM pg_class WHERE relname = ANY(%s) AND relkind = %s '
        'AND relrowsecurity AND relforcerowsecurity',
        (list(TABLES), 'r'),
    ).fetchall()
    assert sorted(r[0] for r in rows) == sorted(TABLES)


def test_the_application_role_has_data_rights_on_every_table_and_no_ddl(pg, super_conn) -> None:
    app = pg.settings.app_user
    for table in TABLES:
        # the audit log is append only for the application role: no UPDATE or DELETE right at all
        rights = ('SELECT', 'INSERT') if table == 'audit_events' else _DATA_RIGHTS
        for right in rights:
            assert super_conn.execute(
                'SELECT has_table_privilege(%s, %s, %s)', (app, table, right)
            ).fetchone() == (True,), (table, right)
        assert super_conn.execute(
            'SELECT has_table_privilege(%s, %s, %s)', (app, table, 'TRUNCATE')
        ).fetchone() == (False,)


# --- the rules of the users table --------------------------------------------------------------


@pytest.mark.parametrize(
    ('statement', 'name'),
    [
        ("INSERT INTO users (role, state) VALUES ('root', 'active')", 'ck_users_role'),
        ("INSERT INTO users (role, state) VALUES ('user', 'gone')", 'ck_users_state'),
        (
            "INSERT INTO users (role, state, quota_bytes) VALUES ('user', 'active', -1)",
            'ck_users_quota',
        ),
        (
            "INSERT INTO users (role, state, is_owner) VALUES ('user', 'active', true)",
            'ck_users_owner_admin',
        ),
        (
            "INSERT INTO users (role, state, is_owner) VALUES ('admin', 'disabled', true)",
            'ck_users_owner_admin',
        ),
        (
            "INSERT INTO users (role, state, oidc_issuer) VALUES ('user', 'active', 'https://idp.test')",
            'ck_users_oidc_pair',
        ),
        (
            "INSERT INTO users (role, state, email) VALUES ('user', 'deleted', 'x@example.test')",
            'ck_users_deleted_clean',
        ),
        (
            "INSERT INTO users (role, state, password_hash) VALUES ('user', 'deleted', 'h')",
            'ck_users_deleted_clean',
        ),
    ],
)
def test_a_users_row_that_breaks_a_rule_is_refused(super_conn, statement: str, name: str) -> None:
    with pytest.raises(errors.CheckViolation, match=name):
        super_conn.execute(statement)


def test_a_deleted_person_is_a_tombstone_that_one_update_makes(super_conn) -> None:
    key = person(super_conn, email=f'{uuid.uuid4().hex}@example.test')
    super_conn.execute(
        "UPDATE users SET password_hash = 'h', pin_hash = 'p' WHERE user_key = %s", (key,)
    )
    with pytest.raises(errors.CheckViolation, match='ck_users_deleted_clean'):
        super_conn.execute("UPDATE users SET state = 'deleted' WHERE user_key = %s", (key,))
    super_conn.execute(
        "UPDATE users SET state = 'deleted', deleted_at = now(), email = NULL, password_hash = NULL, "
        'pin_hash = NULL WHERE user_key = %s',
        (key,),
    )
    assert super_conn.execute('SELECT state FROM users WHERE user_key = %s', (key,)).fetchone() == (
        'deleted',
    )


def test_an_email_is_unique_whatever_its_case(super_conn) -> None:
    person(super_conn, email='Case.Test@Example.test')
    with pytest.raises(errors.UniqueViolation, match='uq_users_email'):
        person(super_conn, email='case.test@example.TEST')


def test_the_email_lookup_answers_the_system_actor_and_no_person(
    pg: PgDatabase, super_conn
) -> None:
    """``op_user_key_by_email`` reads past the policy of ``users``: only the system actor in deployment scope may
    ask, so a person cannot find out whether an email has an account, their own included."""
    asked = person(super_conn, email='Lookup.Test@Example.test')
    other = person(super_conn)
    lookup = 'SELECT op_user_key_by_email(%s)'
    for kind, user, expected in (
        ('system', None, asked),
        ('user', other, None),
        ('user', asked, None),
    ):
        conn = _bound(pg, 'deployment', None, kind, user)
        try:
            assert conn.execute(lookup, ('LOOKUP.test@example.TEST',)).fetchone() == (expected,)
        finally:
            conn.close()
    conn = _bound(pg, 'deployment', None, 'system', None)
    try:
        assert conn.execute(lookup, ('nobody@example.test',)).fetchone() == (None,)
    finally:
        conn.close()


def test_a_person_row_can_never_be_deleted(super_conn) -> None:
    """The foreign keys to ``users`` carry no index because nothing deletes a person (the schema test says so):
    the trigger ``users_never_deleted`` refuses the delete for every role, the superuser included. Red before
    the trigger (the row was deleted), green with it."""
    key = person(super_conn)
    with pytest.raises(errors.RestrictViolation, match='op_users_never_deleted'):
        super_conn.execute('DELETE FROM users WHERE user_key = %s', (key,))
    assert super_conn.execute('SELECT 1 FROM users WHERE user_key = %s', (key,)).fetchone() == (1,)


def test_two_people_may_have_no_email_but_the_provider_identity_is_the_pair(super_conn) -> None:
    for _ in range(2):
        super_conn.execute("INSERT INTO users (role, state) VALUES ('user', 'pending')")
    statement = "INSERT INTO users (role, state, oidc_issuer, oidc_subject) VALUES ('user', 'active', %s, %s)"
    super_conn.execute(statement, ('https://idp-a.test', 'sub-1'))
    super_conn.execute(statement, ('https://idp-b.test', 'sub-1'))
    with pytest.raises(errors.UniqueViolation, match='uq_users_oidc'):
        super_conn.execute(statement, ('https://idp-a.test', 'sub-1'))


def test_there_is_exactly_one_install_owner(super_conn) -> None:
    with pytest.raises(errors.UniqueViolation, match='uq_users_owner'):
        super_conn.execute(
            "INSERT INTO users (role, state, is_owner) VALUES ('admin', 'active', true)"
        )


def test_a_project_has_one_owner_member(super_conn, world) -> None:
    with pytest.raises(errors.UniqueViolation, match='uq_project_members_owner'):
        member(super_conn, world['project'], person(super_conn))
    with pytest.raises(errors.CheckViolation, match='ck_project_members_role'):
        super_conn.execute(
            "INSERT INTO project_members (project_id, user_key, role) VALUES (%s, %s, 'editor')",
            (world['project'], person(super_conn)),
        )


# --- sessions, keys, passkeys, flows, audit -----------------------------------------------------


def test_a_session_hash_is_32_bytes_and_unique(super_conn, world) -> None:
    statement = (
        'INSERT INTO user_sessions (user_key, token_sha256, auth_method, idle_expires_at, expires_at) '
        'VALUES (%s, %s, %s, now(), now())'
    )
    with pytest.raises(errors.CheckViolation, match='ck_user_sessions_token_len'):
        super_conn.execute(statement, (world['alice'], b'short', 'password'))
    with pytest.raises(errors.CheckViolation, match='ck_user_sessions_auth_method'):
        super_conn.execute(statement, (world['alice'], b'x' * 32, 'magic'))
    super_conn.execute(statement, (world['alice'], b'u' * 32, 'setup'))
    with pytest.raises(errors.UniqueViolation, match='uq_user_sessions_token_sha256'):
        super_conn.execute(statement, (world['alice'], b'u' * 32, 'setup'))


@pytest.mark.parametrize(
    ('kind', 'user', 'service', 'job', 'expires', 'prefix', 'scopes', 'name'),
    [
        (
            'person',
            None,
            None,
            None,
            False,
            'abcd1234',
            ['library.read'],
            'ck_api_keys_service_no_user',
        ),
        (
            'service',
            1,
            'jobs-worker',
            None,
            False,
            'abcd1234',
            ['events.publish'],
            'ck_api_keys_service_no_user',
        ),
        (
            'service',
            None,
            None,
            None,
            False,
            'abcd1234',
            ['events.publish'],
            'ck_api_keys_service_name',
        ),
        (
            'person',
            1,
            None,
            uuid.uuid4(),
            False,
            'abcd1234',
            ['library.read'],
            'ck_api_keys_job_id',
        ),
        (
            'job',
            1,
            None,
            uuid.uuid4(),
            False,
            'abcd1234',
            ['library.read'],
            'ck_api_keys_job_expires',
        ),
        ('person', 1, None, None, False, 'short', ['library.read'], 'ck_api_keys_prefix_len'),
        ('person', 1, None, None, False, 'abcd1234', [], 'ck_api_keys_scopes'),
        ('person', 1, None, None, False, 'abcd1234', ['root'], 'ck_api_keys_scopes'),
        ('robot', 1, None, None, False, 'abcd1234', ['library.read'], 'ck_api_keys_kind'),
    ],
)
def test_an_api_key_that_breaks_a_rule_is_refused(
    super_conn, world, kind, user, service, job, expires, prefix, scopes, name
) -> None:
    user_key = world['alice'] if user else None
    with pytest.raises(errors.CheckViolation, match=name):
        super_conn.execute(
            'INSERT INTO api_keys (kind, user_key, service_name, job_id, name, prefix, secret_sha256, '
            'scopes, expires_at) '
            "VALUES (%s, %s, %s, %s, 'k', %s, sha256(convert_to(gen_random_uuid()::text, 'UTF8')), "
            '%s, CASE WHEN %s THEN now() END)',
            (kind, user_key, service, job, prefix, scopes, expires),
        )


def test_a_service_key_and_a_job_key_are_valid_shapes(super_conn, world) -> None:
    secret = "sha256(convert_to(gen_random_uuid()::text, 'UTF8'))"
    service = super_conn.execute(
        'INSERT INTO api_keys (kind, service_name, name, prefix, secret_sha256, scopes) '
        f"VALUES ('service', 'jobs-worker', 'svc', 'svc12345', {secret}, ARRAY['events.publish']) "
        'RETURNING kind, user_key, job_id'
    ).fetchone()
    assert service == ('service', None, None)
    # a job key acts for a person: its starter, or the project's owner when a tick started the job
    # (``ck_api_keys_service_no_user``: only a service key has no person)
    job = super_conn.execute(
        'INSERT INTO api_keys (kind, user_key, job_id, name, prefix, secret_sha256, scopes, '
        f"expires_at) VALUES ('job', %s, gen_random_uuid(), 'job', 'job12345', {secret}, "
        "ARRAY['library.write'], now() + interval '1 hour') RETURNING kind, user_key",
        (world['alice'],),
    ).fetchone()
    assert job == ('job', world['alice'])


@pytest.mark.parametrize(
    'value', ['/\\evil.test', '//evil.test', 'https://evil.test', '/a\\b', 'evil.test', '/a b']
)
def test_a_return_to_that_leaves_the_site_is_refused(super_conn, value: str) -> None:
    with pytest.raises(errors.CheckViolation, match='ck_auth_flows_return_to'):
        super_conn.execute(_FLOW, (value,))


@pytest.mark.parametrize('value', [None, '/', '/library?x=1', '/p/trip/library'])
def test_a_relative_return_to_is_accepted(super_conn, value) -> None:
    stored = super_conn.execute(f'{_FLOW} RETURNING return_to', (value,)).fetchone()
    assert stored == (value,)


def test_a_setup_flow_names_a_person_and_a_provider_flow_is_bound_to_a_browser(
    super_conn, world
) -> None:
    hashed = "sha256(convert_to(gen_random_uuid()::text, 'UTF8'))"
    soon = "now() + interval '5 minutes'"
    with pytest.raises(errors.CheckViolation, match='ck_auth_flows_setup_link'):
        super_conn.execute(
            f"INSERT INTO auth_flows (kind, token_sha256, expires_at) VALUES ('setup', {hashed}, {soon})"
        )
    with pytest.raises(errors.CheckViolation, match='ck_auth_flows_oidc_bound'):
        super_conn.execute(
            f"INSERT INTO auth_flows (kind, token_sha256, expires_at) VALUES ('oidc_sign_in', {hashed}, {soon})"
        )
    with pytest.raises(errors.CheckViolation, match='ck_auth_flows_oidc_bound'):
        super_conn.execute(
            f"INSERT INTO auth_flows (kind, browser_sha256, expires_at) VALUES ('oidc_reauth', {hashed}, {soon})"
        )
    super_conn.execute(
        'INSERT INTO auth_flows (kind, token_sha256, browser_sha256, expires_at) '
        f"VALUES ('oidc_sign_in', {hashed}, {hashed}, {soon})"
    )
    super_conn.execute(
        'INSERT INTO auth_flows (kind, token_sha256, user_key, expires_at) '
        f"VALUES ('setup', {hashed}, %s, {soon})",
        (world['alice'],),
    )


def test_a_passkey_credential_is_unique_and_its_name_is_bounded(super_conn, world) -> None:
    statement = (
        'INSERT INTO passkeys (user_key, credential_id, public_key, sign_count, backup_eligible, '
        'backed_up, name) VALUES (%s, %s, %s, %s, false, false, %s)'
    )
    with pytest.raises(errors.CheckViolation, match='ck_passkeys_sign_count'):
        super_conn.execute(statement, (world['alice'], b'c1', b'k', -1, 'a'))
    with pytest.raises(errors.CheckViolation, match='ck_passkeys_name_len'):
        super_conn.execute(statement, (world['alice'], b'c2', b'k', 0, ''))
    with pytest.raises(errors.CheckViolation, match='ck_passkeys_name_len'):
        super_conn.execute(statement, (world['alice'], b'c3', b'k', 0, 'x' * 101))
    super_conn.execute(statement, (world['alice'], b'c4', b'k', 0, 'phone'))
    with pytest.raises(errors.UniqueViolation, match='uq_passkeys_credential_id'):
        super_conn.execute(statement, (world['bob'], b'c4', b'k', 0, 'phone'))


def test_a_source_root_name_is_a_short_slug(super_conn, world) -> None:
    statement = 'INSERT INTO user_source_roots (user_key, root_name) VALUES (%s, %s)'
    for bad in ('', 'Upper', 'a/b', 'x' * 65):
        with pytest.raises(errors.CheckViolation, match='ck_user_source_roots_root_name'):
            super_conn.execute(statement, (world['alice'], bad))
    super_conn.execute(statement, (world['alice'], 'family-photos_1'))


def test_an_audit_event_has_a_closed_kind_and_outcome_and_a_bounded_detail(super_conn) -> None:
    statement = 'INSERT INTO audit_events (kind, outcome, detail) VALUES (%s, %s, %s::jsonb)'
    with pytest.raises(errors.CheckViolation, match='ck_audit_events_kind'):
        super_conn.execute(statement, ('coffee', 'ok', '{}'))
    with pytest.raises(errors.CheckViolation, match='ck_audit_events_outcome'):
        super_conn.execute(statement, ('sign_in', 'maybe', '{}'))
    with pytest.raises(errors.CheckViolation, match='ck_audit_events_detail_len'):
        super_conn.execute(statement, ('sign_in', 'ok', '{"x": "' + 'y' * 2100 + '"}'))
    super_conn.execute(statement, ('sign_in', 'ok', '{"method": "password"}'))


def test_an_audit_event_names_a_project_with_no_foreign_key(super_conn) -> None:
    """A deleted project's events stay, so ``project_id`` references nothing."""
    assert super_conn.execute(
        "SELECT count(*) FROM pg_constraint WHERE conrelid = 'audit_events'::regclass "
        "AND contype = 'f' AND confrelid = 'projects'::regclass"
    ).fetchone() == (0,)


# --- row security as the application role -------------------------------------------------------


@pytest.mark.parametrize(
    ('table', 'key'),
    [('user_sessions', 'session'), ('passkeys', 'passkey'), ('api_keys', 'key')],
)
def test_a_person_sees_only_their_own_credential_rows(pg, world, table: str, key: str) -> None:
    own = {'user_sessions': 'session_key', 'passkeys': 'passkey_key', 'api_keys': 'key_key'}[table]
    for scope, pid in (('deployment', None), ('project', world['project'])):
        with _bound(pg, scope, pid, 'user', world['alice']) as conn:
            found = {r[0] for r in conn.execute(f'SELECT {own} FROM {table}').fetchall()}
        assert world['rows']['alice'][key] in found
        assert world['rows']['bob'][key] not in found


def test_a_person_sees_their_own_users_row_and_no_other_in_a_deployment_transaction(
    pg, world
) -> None:
    with _bound(pg, 'deployment', None, 'user', world['alice']) as conn:
        keys = {r[0] for r in conn.execute('SELECT user_key FROM users').fetchall()}
    assert keys == {world['alice']}


def test_the_system_actor_reads_every_persons_rows_in_a_deployment_transaction(pg, world) -> None:
    with _bound(pg, 'deployment', None, 'system', None) as conn:
        keys = {r[0] for r in conn.execute('SELECT user_key FROM users').fetchall()}
        sessions = {r[0] for r in conn.execute('SELECT session_key FROM user_sessions').fetchall()}
    assert {world['alice'], world['bob']} <= keys
    assert {world['rows']['alice']['session'], world['rows']['bob']['session']} <= sessions


def test_a_system_actor_inside_one_project_does_not_see_other_peoples_credentials(
    pg, world
) -> None:
    with _bound(pg, 'project', world['project'], 'system', None) as conn:
        assert conn.execute('SELECT count(*) FROM user_sessions').fetchone() == (0,)


def test_a_person_cannot_write_another_persons_row(pg, world) -> None:
    with _bound(pg, 'deployment', None, 'user', world['alice']) as conn:
        done = conn.execute(
            "UPDATE users SET display_name = 'taken' WHERE user_key = %s", (world['bob'],)
        ).rowcount
        assert done == 0
        with pytest.raises(errors.InsufficientPrivilege):
            conn.execute(
                'INSERT INTO passkeys (user_key, credential_id, public_key, sign_count, '
                "backup_eligible, backed_up, name) VALUES (%s, 'cx', 'k', 0, false, false, 'n')",
                (world['bob'],),
            )


def test_membership_rows_are_visible_to_their_person_and_to_their_project(pg, world) -> None:
    with _bound(pg, 'project', world['project'], 'user', world['alice']) as conn:
        assert conn.execute('SELECT user_key FROM project_members').fetchall() == [
            (world['alice'],)
        ]
    with _bound(pg, 'deployment', None, 'user', world['bob']) as conn:
        assert world['alice'] in {
            r[0] for r in conn.execute('SELECT user_key FROM project_members')
        }


def test_an_audit_row_is_written_in_any_bound_scope_and_read_by_its_subject_only(pg, world) -> None:
    insert = (
        "INSERT INTO audit_events (kind, outcome, subject_user_key) VALUES ('sign_in', 'ok', %s)"
    )
    with _bound(pg, 'project', world['project'], 'user', world['alice']) as conn:
        conn.execute(insert, (world['alice'],))
        conn.execute(insert, (world['bob'],))
        seen = {r[0] for r in conn.execute('SELECT subject_user_key FROM audit_events').fetchall()}
        conn.commit()
    assert seen == {world['alice']}
    with _bound(pg, 'deployment', None, 'system', None) as conn:
        everyone = {r[0] for r in conn.execute('SELECT subject_user_key FROM audit_events')}
    assert {world['alice'], world['bob']} <= everyone


def test_an_audit_row_cannot_be_written_with_no_scope_bound(pg) -> None:
    with psycopg.connect(pg.conninfo('app')) as conn, pytest.raises(errors.InsufficientPrivilege):
        conn.execute("INSERT INTO audit_events (kind, outcome) VALUES ('sign_in', 'ok')")


# --- the attribution columns, filled by the database ---------------------------------------------


_FAVOURITE = (
    'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, photo_key, payload) '
    "VALUES (%s, 'human', 'api', 'favourite_set', 'photo', %s, '{\"value\": true}'::jsonb) "
    'RETURNING actor_user_key'
)


def test_a_claim_carries_the_person_who_made_it_and_none_under_the_system(
    pg, super_conn, world
) -> None:
    project = world['project']
    photo_key = photo(super_conn, project, f'seam-{uuid.uuid4().hex[:6]}')
    with _bound(pg, 'project', project, 'user', world['alice']) as conn:
        assert conn.execute(_FAVOURITE, (project, photo_key)).fetchone() == (world['alice'],)
    with _bound(pg, 'project', project, 'system', None) as conn:
        assert conn.execute(_FAVOURITE, (project, photo_key)).fetchone() == (None,)


def test_a_claim_naming_no_person_is_refused_by_the_foreign_key(super_conn, world) -> None:
    photo_key = photo(super_conn, world['project'], f'seamfk-{uuid.uuid4().hex[:6]}')
    with pytest.raises(errors.ForeignKeyViolation, match='fk_claims_actor_user_key_users'):
        super_conn.execute(
            'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, photo_key, '
            "actor_user_key, payload) VALUES (%s, 'human', 'api', 'favourite_set', 'photo', %s, "
            '987654321, \'{"value": true}\'::jsonb)',
            (world['project'], photo_key),
        )


def test_a_job_carries_the_person_who_requested_it(pg, world) -> None:
    insert = (
        'INSERT INTO jobs (project_id, kind, queue, status, max_queue_wait, requested_by) '
        "VALUES (%s, 'noop', 'jobs', 'queued', interval '1 hour', 'test') "
        'RETURNING requested_by_user_key'
    )
    with _bound(pg, 'project', world['project'], 'user', world['alice']) as conn:
        assert conn.execute(insert, (world['project'],)).fetchone() == (world['alice'],)
    with _bound(pg, 'project', world['project'], 'system', None) as conn:
        assert conn.execute(insert, (world['project'],)).fetchone() == (None,)


def test_a_changed_document_names_the_person_who_changed_it(pg, super_conn, world) -> None:
    config_id, _ = make_profile(super_conn, world['project'])
    update = "UPDATE config_documents SET updated_by = 'edit' WHERE id = %s RETURNING updated_by_user_key"
    with _bound(pg, 'project', world['project'], 'user', world['alice']) as conn:
        assert conn.execute(update, (config_id,)).fetchone() == (world['alice'],)
        conn.commit()
    assert super_conn.execute(
        'SELECT updated_by_user_key FROM config_documents WHERE id = %s', (config_id,)
    ).fetchone() == (world['alice'],)
    with _bound(pg, 'project', world['project'], 'system', None) as conn:
        assert conn.execute(update, (config_id,)).fetchone() == (None,)


# --- the audit log is append only ------------------------------------------------------------------


def _audit_rows(conn: Any, ages_days: tuple[int, ...]) -> list[int]:
    return [
        conn.execute(
            'INSERT INTO audit_events (at, kind, outcome) VALUES (now() - make_interval(days => %s), '
            "'sign_in', 'ok') RETURNING event_key",
            (age,),
        ).fetchone()[0]
        for age in ages_days
    ]


def test_the_owner_role_cannot_change_or_delete_an_audit_row_the_trigger_refuses(pg) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        (key,) = _audit_rows(conn, (1,))
    with psycopg.connect(pg.conninfo('owner'), autocommit=True) as owner:
        with pytest.raises(errors.IntegrityConstraintViolation, match='audit_events_append_only'):
            owner.execute("UPDATE audit_events SET outcome = 'failed' WHERE event_key = %s", (key,))
        with pytest.raises(errors.IntegrityConstraintViolation, match='audit_events_append_only'):
            owner.execute('DELETE FROM audit_events WHERE event_key = %s', (key,))
        # a forged setting does not open the delete: the owner's session user is its current user
        owner.execute("SELECT set_config('op.audit_prune', 'on', false)")
        with pytest.raises(errors.IntegrityConstraintViolation, match='audit_events_append_only'):
            owner.execute('DELETE FROM audit_events WHERE event_key = %s', (key,))


def test_the_application_role_changes_and_deletes_no_audit_row(pg, world, super_conn) -> None:
    """Refused outright (no right), not a silent zero rows; appending and reading still work."""
    app_role = pg.settings.app_user
    (key,) = _audit_rows(super_conn, (500,))
    for right in ('UPDATE', 'DELETE', 'TRUNCATE'):
        assert super_conn.execute(
            'SELECT has_table_privilege(%s, %s, %s)', (app_role, 'audit_events', right)
        ).fetchone() == (False,), right
    refused = (
        "UPDATE audit_events SET outcome = 'failed' WHERE event_key = %s",
        'DELETE FROM audit_events WHERE event_key = %s',
    )
    for statement in refused:
        # the privilege check comes before row security, so the statement is refused, not a silent zero rows
        with _bound(pg, 'deployment', None, 'system', None) as app:
            app.execute("SELECT set_config('op.audit_prune', 'on', true)")  # forged
            with pytest.raises(errors.InsufficientPrivilege):
                app.execute(statement, (key,))
    with (
        pytest.raises(errors.InsufficientPrivilege),
        _bound(pg, 'deployment', None, 'system', None) as app,
    ):
        app.execute('TRUNCATE audit_events')
    with _bound(pg, 'deployment', None, 'system', None) as app:
        assert app.execute(
            'INSERT INTO audit_events (kind, outcome) VALUES (%s, %s) RETURNING event_key',
            ('sign_in', 'ok'),
        ).fetchone()
        assert app.execute(
            'SELECT count(*) FROM audit_events WHERE event_key = %s', (key,)
        ).fetchone() == (1,)


def test_the_prune_removes_only_rows_older_than_the_retention(pg, world) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        old, edge, young, fresh = _audit_rows(conn, (900, 401, 399, 0))
    with _bound(pg, 'deployment', None, 'system', None) as app:
        # asking for "everything up to now" still keeps what is inside the retention
        removed = app.execute('SELECT op_audit_prune(now())').fetchone()[0]
        left = {
            r[0]
            for r in app.execute(
                'SELECT event_key FROM audit_events WHERE event_key = ANY(%s)',
                ([old, edge, young, fresh],),
            )
        }
        app.commit()
    assert removed >= 2
    assert left == {young, fresh}


def test_the_prune_honours_an_earlier_cut(pg, world) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        older, old = _audit_rows(conn, (1000, 450))
    with _bound(pg, 'deployment', None, 'system', None) as app:
        app.execute("SELECT op_audit_prune(now() - interval '700 days')")
        left = {
            r[0]
            for r in app.execute(
                'SELECT event_key FROM audit_events WHERE event_key = ANY(%s)', ([older, old],)
            )
        }
        app.commit()
    assert left == {old}


def test_the_vector_role_cannot_call_the_prune(pg) -> None:
    with (
        psycopg.connect(pg.conninfo('vector')) as conn,
        pytest.raises(errors.InsufficientPrivilege),
    ):
        conn.execute('SELECT op_audit_prune(now())')


# --- the locked folder and the uploaded-bytes counter -----------------------------------------------


def test_the_claim_kind_locked_set_is_seeded_for_photos(super_conn) -> None:
    assert super_conn.execute(
        "SELECT subject_kind, layer, pins_geometry, asserts_object FROM claim_kinds WHERE kind = 'locked_set'"
    ).fetchone() == ('photo', 'photo', False, False)


def test_a_locked_photo_must_be_hidden_too(super_conn, world) -> None:
    key = photo(super_conn, world['project'], f'lock-{uuid.uuid4().hex[:6]}')
    insert = (
        'INSERT INTO photo_state (photo_key, project_id, revision, updated_at, hidden, locked, locked_at) '
        'VALUES (%s, %s, 1, now(), %s, %s, now())'
    )
    with pytest.raises(errors.CheckViolation, match='ck_photo_state_locked_hidden'):
        super_conn.execute(insert, (key, world['project'], False, True))
    super_conn.execute(insert, (key, world['project'], True, True))
    with pytest.raises(errors.CheckViolation, match='ck_photo_state_locked_hidden'):
        super_conn.execute('UPDATE photo_state SET hidden = false WHERE photo_key = %s', (key,))


def test_an_ordinary_photo_state_row_is_not_locked(super_conn, world) -> None:
    key = photo(super_conn, world['project'], f'plain-{uuid.uuid4().hex[:6]}')
    super_conn.execute(
        'INSERT INTO photo_state (photo_key, project_id, revision, updated_at) VALUES (%s, %s, 1, now())',
        (key, world['project']),
    )
    assert super_conn.execute(
        'SELECT locked, locked_at FROM photo_state WHERE photo_key = %s', (key,)
    ).fetchone() == (False, None)


_STORED = 'store/projects/7/originals/ab/' + 'a' * 64
_UPLOADED = (
    'SELECT coalesce(sum(bytes), 0)::bigint, coalesce(sum(rows), 0)::bigint FROM project_data_sizes '
    "WHERE project_id = %s AND kind = 'uploaded_originals'"
)


def _insert_photo(conn: Any, project: uuid.UUID, key: str, size: int) -> int:
    return conn.execute(
        'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, height, '
        "frame, decode_route, source) VALUES (%s, gen_random_uuid(), decode(repeat('01', 16), 'hex'), "
        "%s, %s, 640, 480, 1, 'gpu', 'test') RETURNING photo_key",
        (project, key, size),
    ).fetchone()[0]


def test_the_counter_adds_an_uploaded_photo_and_not_a_folder_photo(super_conn) -> None:
    project = make_project(super_conn, f'cnt-{uuid.uuid4().hex[:8]}')
    stored = [
        _insert_photo(super_conn, project, f'{_STORED[:-8]}{n:08x}', size)
        for n, size in enumerate((100, 200, 300))
    ]
    folder = [_insert_photo(super_conn, project, f'source/family/{n}.jpg', 1000) for n in range(2)]
    assert super_conn.execute(_UPLOADED, (project,)).fetchone() == (600, 3)
    # a size change moves the sum; a folder photo's change moves nothing
    super_conn.execute('UPDATE photos SET size_bytes = 150 WHERE photo_key = %s', (stored[0],))
    super_conn.execute('UPDATE photos SET size_bytes = 5 WHERE photo_key = %s', (folder[0],))
    assert super_conn.execute(_UPLOADED, (project,)).fetchone() == (650, 3)
    # a photo that moves into the store is counted from then on, and out of it, not
    super_conn.execute(
        'UPDATE photos SET storage_key = %s WHERE photo_key = %s',
        (f'{_STORED[:-8]}ffffffff', folder[1]),
    )
    assert super_conn.execute(_UPLOADED, (project,)).fetchone() == (1650, 4)
    super_conn.execute(
        "UPDATE photos SET storage_key = 'source/family/back.jpg' WHERE photo_key = %s",
        (folder[1],),
    )
    assert super_conn.execute(_UPLOADED, (project,)).fetchone() == (650, 3)
    super_conn.execute('DELETE FROM photos WHERE photo_key = %s', (stored[1],))
    super_conn.execute('DELETE FROM photos WHERE photo_key = %s', (folder[0],))
    assert super_conn.execute(_UPLOADED, (project,)).fetchone() == (450, 2)


def test_the_counter_equals_the_recount_of_the_reconcile_job(super_conn) -> None:
    """The recount (``repos.project_sizes.recount_window``) and the trigger read one expression."""
    from src.db.repos.project_sizes import counted_table

    project = make_project(super_conn, f'rec-{uuid.uuid4().hex[:8]}')
    for n in range(4):
        _insert_photo(super_conn, project, f'{_STORED[:-8]}{n:08x}', 10 * (n + 1))
    _insert_photo(super_conn, project, 'source/x/y.jpg', 999)
    table, key, size, keep = counted_table('uploaded_originals')
    recount = super_conn.execute(
        f'SELECT coalesce(sum({size}), 0)::bigint, count(*) FROM {table} r '
        f'WHERE r.project_id = %s AND r.{key} >= 0 AND {keep}',
        (project,),
    ).fetchone()
    assert recount == super_conn.execute(_UPLOADED, (project,)).fetchone() == (100, 4)


def test_the_older_counted_kinds_still_count_after_the_function_was_replaced(super_conn) -> None:
    project = make_project(super_conn, f'old-{uuid.uuid4().hex[:8]}')
    photo_key = _insert_photo(super_conn, project, 'source/x/z.jpg', 1)
    super_conn.execute(
        'INSERT INTO items (project_id, photo_key, crop_id) VALUES (%s, %s, gen_random_uuid())',
        (project, photo_key),
    )
    assert super_conn.execute(
        "SELECT sum(rows) FROM project_data_sizes WHERE project_id = %s AND kind = 'items'",
        (project,),
    ).fetchone() == (1,)


# --- the upgrade of an install -------------------------------------------------------------------


def _downgrade(pg: PgDatabase, revision: str) -> None:
    engine = pg.engine('owner')
    with engine.connect() as conn:
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        command.downgrade(cfg, revision)
        conn.commit()
    engine.dispose()


def _upgrade(pg: PgDatabase) -> None:
    migrate.upgrade(pg.settings, super_user=pg.server.super_user)


def test_the_upgrade_makes_the_owner_and_a_membership_of_every_project_and_the_downgrade_removes_them(
    pg, super_conn
) -> None:
    probe = "SELECT to_regclass('users') IS NULL, to_regproc('op_bind_scope') IS NULL"
    _downgrade(pg, PREVIOUS_HEAD)
    assert super_conn.execute(probe).fetchone() == (True, True)
    assert migrate.current(pg.settings) == PREVIOUS_HEAD
    assert super_conn.execute(_USER_ID_COLUMNS).fetchone() == (len(SEAM_TABLES),)
    files = super_conn.execute(_FILENODES, (list(SEAM_TABLES),)).fetchall()
    _upgrade(pg)
    # a stable default is stored in the catalogue: no seam table is rewritten (PostgreSQL 18 ALTER TABLE, notes);
    # the privacy row of the seam list was another table before the later revisions renamed it, so only the tables
    # the downgrade left are compared
    kept = [name for name, _ in files]
    assert super_conn.execute(_FILENODES, (kept,)).fetchall() == files
    assert super_conn.execute(_USER_ID_COLUMNS).fetchone() == (0,)
    assert super_conn.execute(
        "SELECT convalidated FROM pg_constraint WHERE conname = 'fk_claims_actor_user_key_users'"
    ).fetchone() == (True,)
    assert migrate.current(pg.settings) == HEAD
    assert super_conn.execute(
        'SELECT role, is_owner, state, email, password_hash, pin_hash, oidc_subject FROM users '
        'WHERE is_owner'
    ).fetchall() == [('admin', True, 'pending', None, None, None, None)]
    assert super_conn.execute('SELECT count(*) FROM users').fetchone() == (1,)
    _downgrade(pg, PREVIOUS_HEAD)
    first, second = (make_project(super_conn, f'up-{uuid.uuid4().hex[:8]}') for _ in range(2))
    super_conn.execute("UPDATE projects SET status = 'archived' WHERE id = %s", (second,))
    everything = {r[0] for r in super_conn.execute('SELECT id FROM projects').fetchall()}
    assert {first, second} <= everything
    _upgrade(pg)
    owner = owner_key(super_conn)
    members = super_conn.execute(
        'SELECT project_id, user_key, role FROM project_members'
    ).fetchall()
    assert {(p, u, r) for p, u, r in members} == {(p, owner, 'owner') for p in everything}
    assert len(members) == len(everything)
    assert super_conn.execute('SELECT count(*) FROM users').fetchone() == (1,)


def test_a_second_upgrade_changes_nothing(pg, super_conn) -> None:
    before = super_conn.execute('SELECT count(*) FROM project_members').fetchone()
    _upgrade(pg)
    assert super_conn.execute('SELECT count(*) FROM project_members').fetchone() == before
    assert super_conn.execute('SELECT count(*) FROM users WHERE is_owner').fetchone() == (1,)


def test_the_downgrade_refuses_while_a_locked_set_claim_exists_and_changes_nothing(
    pg, super_conn, world
) -> None:
    """Claims are never deleted, so a lock cannot be removed: the way back is the backup taken before the
    upgrade. The refusal names the count and changes nothing of 0036. The revisions that chain after it
    (chapters 14 and 16) step back first, each in its own transaction (``transaction_per_migration`` in
    ``src/db/migrations/env.py``), so the refusal leaves the schema at 0036_accounts; the test upgrades to
    the head again, so the tests after it on this database find every table."""
    key = photo(super_conn, world['project'], f'locked-{uuid.uuid4().hex[:6]}')
    super_conn.execute(
        'INSERT INTO claims (project_id, actor_kind, actor, kind, subject_kind, photo_key, payload) '
        "VALUES (%s, 'human', 'api', 'locked_set', 'photo', %s, '{\"value\": true}'::jsonb)",
        (world['project'], key),
    )
    try:
        with pytest.raises(Exception, match=r'downgrade refused: 1 locked_set claims exist'):
            _downgrade(pg, PREVIOUS_HEAD)
        assert migrate.current(pg.settings) == ACCOUNTS
        assert super_conn.execute("SELECT to_regclass('users') IS NOT NULL").fetchone() == (True,)
        assert super_conn.execute(
            "SELECT count(*) FROM information_schema.columns WHERE table_name = 'photo_state' "
            "AND column_name = 'locked'"
        ).fetchone() == (1,)
    finally:
        _upgrade(pg)
    assert migrate.current(pg.settings) == HEAD
