"""Plans of the account repositories' own statements (pending the wave run: needs PostgreSQL 18).

Every case runs one function of ``src/db/repos`` (``accounts``, ``account_pin``, ``account_usage``, ``api_keys``,
``audit_events``) against a recording session, so the statement planned is the one the function sends, and explains
it as the application role under row-level security on the world of ``test_accounts_plans`` (100,000 people,
200,000 sessions and flows, 300,000 audit rows, 200,000 memberships). A case names the index its plan must read
and the tables it must not read in full. An insert reads no table: its case proves the plan is built.
"""

from __future__ import annotations

import datetime as dt
import uuid
from typing import Any

import pytest
import test_accounts_plans as world
from _site_plan import assert_plan, plan_of, plan_of_call

from src.db.repos import (
    account_deletion,
    account_pin,
    account_usage,
    accounts,
    api_keys,
    audit_events,
)


pytestmark = pytest.mark.db

PG_SEED = world.PG_SEED
planner = world.planner
NOW = dt.datetime(2026, 12, 1, tzinfo=dt.UTC)
LATER = NOW + dt.timedelta(hours=1)
PUBLIC = uuid.uuid4()
DIGEST = b'\x01' * 32
USER = 1_000_000 + 7
PERSON_KEYS = 'ix_api_keys_user_created|ix_api_keys_user_live'
"""A person's live keys are reached by the person's key either through the ordered person-key index or, since 0097,
through the live-key index (job keys too: a few, they expire); a person holds at most ``MAX_KEYS_PER_PERSON`` (50)
live keys, so either read is bounded, and on the seeded person's one key the planner counts them equal."""
SESSION = 150_000
SESSIONS = 'user_sessions'
USERS = 'users'


def _user(**kw: Any) -> dict[str, Any]:
    return {
        'email': 'a@b.c', 'display_name': 'A', 'role': 'user', 'state': 'active', 'quota_bytes': None,
        'require_passkey': False, 'oidc_issuer': None, 'oidc_subject': None,
        'created_by_user_key': None, 'now': NOW, **kw,
    }  # fmt: skip


def _session(**kw: Any) -> dict[str, Any]:
    return {
        'user_key': USER, 'token_sha256': DIGEST, 'auth_method': 'password', 'now': NOW,
        'idle_expires_at': LATER, 'expires_at': LATER, 'ip': '10.0.0.1', 'user_agent': 'x', **kw,
    }  # fmt: skip


def _passkey(**kw: Any) -> dict[str, Any]:
    return {
        'user_key': USER, 'credential_id': DIGEST, 'public_key': DIGEST, 'sign_count': 0,
        'transports': ['usb'], 'aaguid': None, 'backup_eligible': False, 'backed_up': False,
        'name': 'k', 'now': NOW, **kw,
    }  # fmt: skip


# (case, call of one session, the indexes (a|b: either) it reads, the tables it never reads in full)
INSERTS = frozenset({'insert_session', 'insert_user', 'insert_passkey', 'insert_key'})

CASES: tuple[tuple[str, Any, tuple[str, ...], tuple[str, ...]], ...] = (
    ('owner_state', lambda s: accounts.owner_state(s), ('uq_users_owner',), (USERS,)),
    (
        'count_passkeys',
        lambda s: accounts.count_passkeys(s, USER),
        ('ix_passkeys_user',),
        ('passkeys',),
    ),
    ('mark_signed_in', lambda s: accounts.mark_signed_in(s, USER, NOW), ('pk_users',), (USERS,)),
    ('set_password', lambda s: accounts.set_password(s, USER, 'h', NOW), ('pk_users',), (USERS,)),
    ('store_rehash', lambda s: accounts.store_rehash(s, USER, 'h'), ('pk_users',), (USERS,)),
    ('activate', lambda s: accounts.activate(s, USER, NOW), ('pk_users',), (USERS,)),
    ('oidc_linked', lambda s: accounts.oidc_linked(s, USER), ('pk_users',), (USERS,)),
    ('set_profile', lambda s: accounts.set_profile(s, USER, 'n', 'e@x.y'), ('pk_users',), (USERS,)),
    (
        'session_by_key',
        lambda s: accounts.session_by_key(s, SESSION),
        ('pk_user_sessions',),
        (SESSIONS,),
    ),
    ('insert_session', lambda s: accounts.insert_session(s, **_session()), (), (SESSIONS,)),
    (
        'revoke_user_sessions',
        lambda s: accounts.revoke_user_sessions(s, USER, 'x', NOW, except_session_key=SESSION),
        ('ix_user_sessions_user_seen',),
        (SESSIONS,),
    ),
    (
        'sessions_page',
        lambda s: accounts.sessions_page(s, USER, now=NOW, after=(NOW, 5), limit=20),
        ('ix_user_sessions_user_seen',),
        (SESSIONS,),
    ),
    (
        'live_session_key',
        lambda s: accounts.live_session_key(s, USER, PUBLIC),
        ('uq_user_sessions_id',),
        (SESSIONS,),
    ),
    (
        'end_elevation',
        lambda s: accounts.end_elevation(s, SESSION),
        ('pk_user_sessions',),
        (SESSIONS,),
    ),
    (
        'key_by_secret',
        lambda s: accounts.key_by_secret(s, DIGEST),
        ('uq_api_keys_secret_sha256',),
        ('api_keys',),
    ),
    (
        'revoke_user_keys',
        lambda s: accounts.revoke_user_keys(s, USER, NOW),
        ('ix_api_keys_user_live',),
        ('api_keys',),
    ),
    (
        'touch_key',
        lambda s: accounts.touch_key(s, 5, now=NOW, older_than=NOW),
        ('pk_api_keys',),
        ('api_keys',),
    ),
    (
        'setup_link_by_token',
        lambda s: accounts.setup_link_by_token(s, DIGEST, NOW),
        ('uq_auth_flows_token_sha256',),
        ('auth_flows',),
    ),
    ('insert_user', lambda s: accounts.insert_user(s, **_user()), (), ()),
    ('set_role', lambda s: accounts.set_role(s, USER, 'admin', NOW), ('pk_users',), (USERS,)),
    ('set_quota', lambda s: accounts.set_quota(s, USER, 10, NOW), ('pk_users',), (USERS,)),
    (
        'set_user_state',
        lambda s: accounts.set_user_state(s, USER, 'disabled', NOW, NOW),
        ('pk_users',),
        (USERS,),
    ),
    (
        'has_sign_in_method',
        lambda s: accounts.has_sign_in_method(s, USER),
        ('pk_users', 'ix_passkeys_user'),
        (USERS, 'passkeys'),
    ),
    (
        'people_page',
        lambda s: accounts.people_page(s, state='active', q=None, after=(NOW, 5), limit=20),
        ('ix_users_created|ix_users_state_created',),
        (USERS,),
    ),
    ('person_by_id', lambda s: accounts.person_by_id(s, PUBLIC), ('uq_users_id',), (USERS,)),
    (
        'person_by_id_locked',
        lambda s: accounts.person_by_id(s, PUBLIC, lock=True),
        ('uq_users_id',),
        (USERS,),
    ),
    ('user_key_of', lambda s: accounts.user_key_of(s, PUBLIC), ('uq_users_id',), (USERS,)),
    (
        'passkey_counts',
        lambda s: accounts.passkey_counts(s, [USER, USER + 1]),
        ('ix_passkeys_user',),
        ('passkeys',),
    ),
    (
        'set_display_name',
        lambda s: accounts.set_display_name(s, USER, 'n', NOW),
        ('pk_users',),
        (USERS,),
    ),
    (
        'set_require_passkey',
        lambda s: accounts.set_require_passkey(s, USER, True, NOW),
        ('pk_users',),
        (USERS,),
    ),
    (
        'schedule_deletion',
        lambda s: account_deletion.schedule_deletion(s, USER, NOW, LATER),
        ('pk_users',),
        (USERS,),
    ),
    (
        'cancel_deletion',
        lambda s: account_deletion.cancel_deletion(s, USER, 'active', NOW),
        ('pk_users',),
        (USERS,),
    ),
    (
        'people_due_for_deletion',
        lambda s: account_deletion.people_due_for_deletion(s, NOW, 50),
        ('ix_users_delete_after',),
        (USERS,),
    ),
    (
        'tombstone_user',
        lambda s: account_deletion.tombstone_user(s, USER, NOW),
        ('pk_users',),
        (USERS,),
    ),
    (
        'passkey_page',
        lambda s: accounts.passkey_page(s, USER, limit=20, after=(NOW, 5)),
        ('ix_passkeys_user',),
        ('passkeys',),
    ),
    (
        'passkey_descriptors',
        lambda s: accounts.passkey_descriptors(s, USER, limit=20),
        ('ix_passkeys_user',),
        ('passkeys',),
    ),
    (
        'passkey_by_credential_id',
        lambda s: accounts.passkey_by_credential_id(s, DIGEST),
        ('uq_passkeys_credential_id',),
        ('passkeys',),
    ),
    (
        'passkey_of_user',
        lambda s: accounts.passkey_of_user(s, USER, PUBLIC),
        ('uq_passkeys_id|ix_passkeys_user',),
        ('passkeys',),
    ),
    ('insert_passkey', lambda s: accounts.insert_passkey(s, **_passkey()), (), ()),
    (
        'use_passkey',
        lambda s: accounts.use_passkey(
            s, 5, expected_count=1, new_count=2, backed_up=False, now=NOW
        ),
        ('pk_passkeys',),
        ('passkeys',),
    ),
    (
        'delete_sign_in_leftovers',
        lambda s: accounts.delete_sign_in_leftovers(s, USER),
        ('ix_passkeys_user',),
        ('passkeys',),
    ),
    (
        'rename_passkey',
        lambda s: accounts.rename_passkey(s, USER, PUBLIC, 'n'),
        ('uq_passkeys_id|ix_passkeys_user',),
        ('passkeys',),
    ),
    (
        'delete_passkey',
        lambda s: accounts.delete_passkey(s, USER, PUBLIC),
        ('uq_passkeys_id|ix_passkeys_user',),
        ('passkeys',),
    ),
    (
        'sign_in_ways',
        lambda s: accounts.sign_in_ways(s, USER, excluding=PUBLIC),
        ('pk_users|uq_users_id', 'ix_passkeys_user'),
        (USERS, 'passkeys'),
    ),
    (
        'insert_flow',
        lambda s: accounts.insert_flow(
            s,
            kind='passkey_login',
            challenge=DIGEST,
            user_key=USER,
            session_key=None,
            now=NOW,
            expires_at=LATER,
        ),
        (),
        (),
    ),
    (
        'consume_flow',
        lambda s: accounts.consume_flow(s, PUBLIC, 'passkey_login', NOW),
        ('uq_auth_flows_id',),
        ('auth_flows',),
    ),
    (
        'prune_audit',
        lambda s: accounts.prune_audit(s, NOW),
        (),
        (),
    ),
    # the locked folder's PIN and its elevation
    (
        'set_pin_hash',
        lambda s: account_pin.set_pin_hash(s, USER, 'h', NOW),
        ('pk_users',),
        (USERS,),
    ),
    (
        'open_elevation',
        lambda s: account_pin.open_elevation(s, SESSION, NOW, LATER),
        ('pk_user_sessions',),
        (SESSIONS,),
    ),
    (
        'extend_elevation',
        lambda s: account_pin.extend_elevation(s, SESSION, read_until=NOW, until=LATER),
        ('pk_user_sessions',),
        (SESSIONS,),
    ),
    (
        'end_user_elevation',
        lambda s: account_pin.end_user_elevation(s, USER),
        ('ix_user_sessions_user_seen',),
        (SESSIONS,),
    ),
    # the person who holds a quota is serialised by an advisory lock that reads no table
    ('lock quota', lambda s: account_usage.lock_quota(s, USER), (), ()),
    # what an account owns and may use
    (
        'owned_project_refs',
        lambda s: account_usage.owned_project_refs(s, USER),
        ('ix_project_members_user',),
        ('project_members',),
    ),
    (
        'owned_projects',
        lambda s: account_usage.owned_projects(s, [USER, USER + 1]),
        ('ix_project_members_user',),
        ('project_members',),
    ),
    (
        'waiting_library_names',
        lambda s: account_usage.waiting_library_names(s, [USER, USER + 1]),
        ('ix_project_members_user',),
        ('project_members',),
    ),
    (
        'uploaded_bytes',
        lambda s: account_usage.uploaded_bytes(s, [PUBLIC]),
        ('pk_project_data_sizes|project_data_sizes_pkey',),
        ('project_data_sizes',),
    ),
    ('limit_of', lambda s: account_usage.limit_of(s, USER), ('pk_users',), (USERS,)),
    (
        'source_roots_of',
        lambda s: account_usage.source_roots_of(s, [USER, USER + 1]),
        ('user_source_roots',),
        ('user_source_roots',),
    ),
    # a person's keys
    (
        'list_person_keys',
        lambda s: api_keys.list_person_keys(s, USER, after=None, limit=20),
        (PERSON_KEYS,),
        ('api_keys',),
    ),
    (
        'count_person_keys',
        lambda s: api_keys.count_person_keys(s, USER),
        (PERSON_KEYS,),
        ('api_keys',),
    ),
    (
        'owned_libraries',
        lambda s: api_keys.owned_libraries(s, USER),
        ('ix_project_members_user',),
        ('project_members',),
    ),
    (
        'owned_library',
        lambda s: api_keys.owned_library(s, USER, PUBLIC),
        ('pk_project_members|uq_project_members_owner',),
        ('project_members',),
    ),
    (
        'revoke_person_key',
        lambda s: api_keys.revoke_person_key(s, USER, PUBLIC, NOW),
        (f'uq_api_keys_id|{PERSON_KEYS}',),
        ('api_keys',),
    ),
    (
        'insert_key',
        lambda s: api_keys.insert_key(
            s,
            kind='person',
            user_key=USER,
            service_name=None,
            project_id=None,
            name='k',
            prefix='op_',
            secret_sha256=DIGEST,
            scopes=['read'],
            created_at=NOW,
            expires_at=None,
        ),
        (),
        (),
    ),
    # the audit log
    (
        'audit_insert',
        lambda s: audit_events.insert_event(
            s,
            kind='sign_in',
            outcome='ok',
            actor_user_key=None,
            subject_user_key=USER,
            session_id=None,
            api_key_id=None,
            project_id=None,
            ip=None,
            user_agent='',
            detail={},
        ),
        (),
        (),
    ),
    (
        'audit_page',
        lambda s: audit_events.page(s, subject_user_key=USER, kind=None, limit=20, after=(NOW, 5)),
        ('ix_audit_events_subject',),
        ('audit_events',),
    ),
    (
        'audit_count_capped',
        lambda s: audit_events.count_capped(s, kind='sign_in', cap=1000),
        ('ix_audit_events_kind',),
        ('audit_events',),
    ),
)


def test_the_quota_lock_is_an_advisory_lock_on_the_person(planner) -> None:
    conn, _ = planner
    plan = plan_of(conn, account_usage.LOCK_QUOTA, {'user': USER})
    assert 'Result' in plan, plan
    assert 'Scan' not in plan, plan


def test_the_owner_of_a_project_is_found_by_the_unique_owner_index(planner) -> None:
    conn, _ = planner
    plan = plan_of_call(conn, lambda s: api_keys.project_owner(s, PUBLIC), sync=True)
    assert_plan(plan, ('uq_project_members_owner',), never_scanned=('project_members',))


@pytest.mark.parametrize(('case', 'call', 'uses', 'never'), CASES, ids=[c[0] for c in CASES])
def test_the_statement_of_an_account_function_reads_its_index(
    planner, case, call, uses, never
) -> None:
    conn, _ = planner
    plan = plan_of_call(conn, call, tolerate=case in INSERTS)
    assert_plan(plan, uses, never_scanned=never)
