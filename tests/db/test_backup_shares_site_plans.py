"""Plans of the statements a restore sends to the sharing tables (pending the wave run: needs PostgreSQL 18).

``src/db/repos/backup_shares.py`` reads the live database's sharing and narrows the restored one to it. Each case
runs one of its functions against a recording blocking session, so the statement planned is the one it sends, on
the world of ``test_sharing_plans`` with exit rows, opt-outs, source grants, model shares and calendar accounts
added.
"""

from __future__ import annotations

import uuid

import pytest
import test_sharing_plans as sharing
from _plan_seed import analyse
from _site_plan import assert_plan, plan_of_call

from src.db.repos import backup_shares as repo


pytestmark = pytest.mark.db

PG_SEED = sharing.PG_SEED
world = sharing.world
ID = uuid.uuid4()
KEY = 7
ROWS = 20_000
MODEL = uuid.UUID('00000000-0000-0000-0001-000000000001')
CONSUMER = uuid.UUID('00000000-0000-0000-0002-000000000004')
"""A share of ``planner``: its fourth row (4 // 4, 4 % 100)."""


@pytest.fixture(scope='module')
def planner(world):
    """The sharing world's connection, with the tables it leaves empty filled."""
    conn = world['conn']
    conn.execute('SET session_replication_role = replica')
    conn.execute(
        'INSERT INTO share_grant_exits (share_key, user_key, project_id) '
        'SELECT share_key, %s, project_id FROM album_shares ON CONFLICT DO NOTHING',
        (world['alice'],),
    )
    conn.execute(
        'INSERT INTO person_share_optouts (project_id, person_entity_key) '
        'SELECT project_id, entity_key FROM entities ON CONFLICT DO NOTHING'
    )
    conn.execute(
        "INSERT INTO user_source_roots (user_key, root_name) SELECT user_key, 'photos' FROM users "
        'ON CONFLICT DO NOTHING'
    )
    conn.execute(
        'INSERT INTO model_shares (model_id, consumer_project_id, created_by) '
        # a project takes many models, a model goes to a few projects
        "SELECT ('00000000-0000-0000-0001-' || lpad((n / 4)::text, 12, '0'))::uuid, "
        "('00000000-0000-0000-0002-' || lpad((n %% 100)::text, 12, '0'))::uuid, 'plan' "
        'FROM generate_series(1, %s) n',
        (ROWS,),
    )
    conn.execute(
        'INSERT INTO calendar_accounts (project_id, provider, display_name, status, secret_ciphertext, '
        "secret_key_id) SELECT %s, 'caldav', 'a', 'active', 'x'::bytea, 'k' FROM generate_series(1, %s)",
        (world['lib'].project, ROWS),
    )
    conn.execute('RESET session_replication_role')
    analyse(
        conn,
        'share_grant_exits',
        'person_share_optouts',
        'user_source_roots',
        'model_shares',
        'calendar_accounts',
    )
    return conn


def _call(function, *args):
    return lambda session: function(session, *args)


def _paged(function, *args):
    return lambda session: list(function(session, *args))


TABLES = (
    (repo.ALBUM_SHARES, 'uq_album_shares_share_id', 'pk_album_shares'),
    (repo.SHARE_GRANTS, 'uq_share_grants_grant_id', 'pk_share_grants'),
    (repo.SHARE_LINKS, 'uq_share_links_link_id', 'pk_share_links'),
    (repo.PARTNER_SHARES, 'uq_partner_shares_partner_id', 'pk_partner_shares'),
    (repo.USER_GROUPS, 'uq_user_groups_group_id', 'pk_user_groups'),
)


@pytest.mark.parametrize(
    ('shared', 'by_wire', 'by_key'), TABLES, ids=[t[0].table.name for t in TABLES]
)
def test_a_restore_reads_and_narrows_a_sharing_table_by_its_keys(
    planner, shared, by_wire, by_key
) -> None:
    name = shared.table.name
    for call, index in (
        (_paged(repo.row_pages, shared), by_key),
        (_call(repo.live_rows, shared, [ID, uuid.uuid4()]), by_wire),
        (_call(repo.wires_present, shared, [ID, uuid.uuid4()]), by_wire),
        (_call(repo.delete_rows, shared, [KEY, KEY + 1]), by_key),
    ):
        assert_plan(plan_of_call(planner, call, sync=True), (index,), never_scanned=(name,))
    if shared.limits:
        limit = shared.limits[-1]
        changed = plan_of_call(
            planner, _call(repo.set_limits, shared, [{'b_key': KEY, limit: None}]), sync=True
        )
        assert_plan(changed, (by_key,), never_scanned=(name,))


@pytest.mark.parametrize(
    ('call', 'uses', 'never'),
    [
        (
            _call(repo.members_of, [ID, uuid.uuid4()]),
            ('uq_user_groups_group_id', 'pk_user_group_members'),
            ('user_groups', 'user_group_members'),
        ),
        (
            _call(repo.remove_members, [{'b_group': KEY, 'b_user': KEY}]),
            ('pk_user_group_members|ix_user_group_members_user',),
            ('user_group_members',),
        ),
        (_paged(repo.exit_pages), ('pk_share_grant_exits',), ('share_grant_exits',)),
        (
            _call(repo.add_exits, [{'share_id': ID, 'user_key': KEY}]),
            ('uq_album_shares_share_id',),
            ('album_shares',),
        ),
        (_paged(repo.optout_pages), ('pk_person_share_optouts',), ('person_share_optouts',)),
        (
            _call(repo.add_optouts, [{'project_id': ID, 'entity_id': ID}]),
            ('uq_entities_entity_id',),
            ('entities',),
        ),
        (_paged(repo.source_grant_pages), ('pk_user_source_roots',), ('user_source_roots',)),
        (
            _call(repo.remove_source_grants, [{'b_user': KEY, 'b_root': 'photos'}]),
            ('pk_user_source_roots',),
            ('user_source_roots',),
        ),
        (_paged(repo.model_share_pages), ('pk_model_shares',), ('model_shares',)),
        (
            _call(repo.remove_model_shares, [{'b_model': MODEL, 'b_consumer': CONSUMER}]),
            ('pk_model_shares',),
            ('model_shares',),
        ),
        (_paged(repo.calendar_secret_pages), ('pk_calendar_accounts',), ('calendar_accounts',)),
        (
            _call(repo.set_calendar_secrets, [{'b_key': KEY, 'status': 'disabled'}]),
            ('pk_calendar_accounts',),
            ('calendar_accounts',),
        ),
    ],
    ids=[
        'members',
        'remove members',
        'exit pages',
        'add exits',
        'opt-out pages',
        'add opt-outs',
        'source grant pages',
        'remove source grants',
        'model share pages',
        'remove model shares',
        'calendar secret pages',
        'set calendar secrets',
    ],
)
def test_a_restore_statement_on_members_and_restrictions_reads_its_index(
    planner, call, uses, never
) -> None:
    assert_plan(plan_of_call(planner, call, sync=True), uses, never_scanned=never)
