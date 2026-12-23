"""Plans of the statements a restore sends to the account tables (pending the wave run: needs PostgreSQL 18).

``src/db/repos/backup_accounts.py`` reads the live database's people, keys and audit log and writes them onto the
restored one. Each case runs one of its functions against a recording blocking session, so the statement planned is
the one it sends, on the world of ``test_accounts_plans`` (100,000 people, 200,000 sessions, 100,000 keys, 300,000
audit rows). The reads that take a whole table by design (every person, to compare with the backup) are named: each
reads its table in one pass.
"""

from __future__ import annotations

import datetime as dt
import uuid

import pytest
import test_accounts_plans as world
from _site_plan import assert_plan, plan_of, plan_of_call

from src.db.repos import backup_accounts as repo


pytestmark = pytest.mark.db

PG_SEED = world.PG_SEED
planner = world.planner
NOW = dt.datetime(2026, 12, 1, tzinfo=dt.UTC)
ID = uuid.uuid4()
USER = 1_000_000 + 7


def _call(function, *args, **kwargs):
    return lambda session: function(session, *args, **kwargs)


# (case, call of one blocking session, indexes (a|b: either) the plan reads, tables it never reads in full)
CASES = (
    (
        'passkeys of people',
        _call(repo.passkeys_of, [USER, USER + 1]),
        ('ix_passkeys_user',),
        ('passkeys',),
    ),
    (
        'audit page from a time',
        _call(repo.audit_page, lower=NOW, after=None),
        ('ix_audit_events_at',),
        ('audit_events',),
    ),
    (
        'audit page after a row',
        _call(repo.audit_page, lower=None, after=(NOW, 5)),
        ('ix_audit_events_at',),
        ('audit_events',),
    ),
    ('newest audit row', _call(repo.newest_audit_at), ('ix_audit_events_at',), ('audit_events',)),
    (
        'audit rows present',
        _call(repo.audit_ids_present, [ID]),
        ('uq_audit_events_id',),
        ('audit_events',),
    ),
    ('keys present', _call(repo.keys_present, [ID]), ('uq_api_keys_id',), ('api_keys',)),
    ('projects present', _call(repo.projects_present, [ID]), ('projects_pkey|pk_projects',), ()),
    ('update people', _call(repo.update_people, [{'b_key': USER}]), ('pk_users',), ('users',)),
    ('insert people', _call(repo.insert_people, [{'email': 'a@b.c'}]), (), ()),
    (
        'created by of people',
        _call(repo.set_created_by, [{'b_key': USER, 'by': 1}]),
        ('pk_users',),
        ('users',),
    ),
    ('disable people', _call(repo.disable_people, [USER, USER + 1]), ('pk_users',), ('users',)),
    (
        'replace passkeys',
        _call(repo.replace_passkeys, [USER], []),
        ('ix_passkeys_user',),
        ('passkeys',),
    ),
    ('insert keys', _call(repo.insert_keys, [{'name': 'k'}]), (), ()),
    (
        'revoke keys',
        _call(repo.revoke_keys, [{'b_id': ID, 'at': NOW}]),
        ('uq_api_keys_id',),
        ('api_keys',),
    ),
    (
        'stale service keys',
        _call(repo.revoke_services_not_in, [ID]),
        ('ix_api_keys_service_live',),
        ('api_keys',),
    ),
    ('insert audit rows', _call(repo.append_audit, [{'kind': 'x'}]), (), ()),
    ('restore audit row', _call(repo.append_restore_audit, ID, 3), (), ()),
)


@pytest.mark.parametrize(
    ('call', 'uses', 'never'), [c[1:] for c in CASES], ids=[c[0] for c in CASES]
)
def test_a_restore_statement_on_the_accounts_reads_its_index(planner, call, uses, never) -> None:
    conn, _ = planner
    assert_plan(plan_of_call(conn, call, sync=True), uses, never_scanned=never)


def test_the_live_owner_is_one_row_of_users_and_its_sessions_are_read_by_the_foreign_key(
    planner,
) -> None:
    conn, _ = planner
    plan = plan_of(conn, repo.LIVE_OWNER_USED_SQL)
    assert_plan(plan, ('uq_users_owner',), never_scanned=('users',))
    # a check once per restore: each table of the sign-in methods is read once at most, never per person
    for table in ('passkeys', 'user_sessions', 'api_keys'):
        assert plan.count(f'Scan on {table}') <= 1, plan


def test_the_people_and_the_keys_a_restore_compares_are_read_in_key_order_in_pages(planner) -> None:
    conn, _ = planner
    people = plan_of_call(conn, _call(repo.people), sync=True)
    assert_plan(people, ('pk_users',))
    keys = plan_of_call(conn, lambda s: list(repo.keys_made_for_people_and_services(s)), sync=True)
    assert_plan(keys, ('pk_api_keys',))


def test_the_people_the_backup_holds_are_read_in_one_pass(planner) -> None:
    conn, _ = planner
    plan = plan_of_call(conn, _call(repo.restored_people), sync=True)
    assert plan.count('Scan on users') == 1, plan


def test_the_sequences_of_every_account_table_are_raised_from_the_highest_key(planner) -> None:
    conn, _ = planner
    for nth, table in enumerate(('users', 'user_sessions', 'api_keys', 'passkeys', 'audit_events')):
        plan = plan_of_call(conn, _call(repo.advance_sequences), sync=True, nth=nth)
        assert 'Index Only Scan Backward' in plan or 'Index Scan Backward' in plan, plan
        assert f'Seq Scan on {table}' not in plan, plan


def test_the_flows_sessions_and_job_keys_a_restore_ends_use_their_partial_indexes(planner) -> None:
    conn, _ = planner
    # every live session of the install, once per restore: no key narrows it, so the table is read in one pass
    sessions = plan_of(conn, repo.REVOKE_SESSIONS_SQL)
    assert sessions.count('Scan on user_sessions') == 1, sessions
    job_keys = plan_of(conn, repo.REVOKE_JOB_KEYS_SQL)
    assert_plan(job_keys, ('ix_api_keys_job',))
    flows = plan_of_call(conn, _call(repo.clear_auth_flows), sync=True)
    assert flows.count('Scan on auth_flows') == 1, flows
    codes = plan_of_call(conn, _call(repo.clear_connect_codes), sync=True)
    assert codes.count('Scan on phone_connect_codes') == 1, codes
