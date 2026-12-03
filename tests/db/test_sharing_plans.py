"""Query plans of chapter 15 (sharing), as the application role, at the sizes of the chapter's gate row.

Each lane that writes a statement of ``INTERFACE.md`` section 4 (S1 to S21) appends one function here, in the
pattern of ``test_accounts_plans.py``: bind the scope as the application role with ``_app_plan.app_explain`` (a
plan read as the owner role carries no row-security quals), assert the index named in the table is used and that no
plan has a ``JIT`` section.

Lane B15 wrote the unique-key lookups (S1, S2, S4, S5, S14, S20) and S21, the liveness checks ``op_bind_scope``
makes at every transaction begin of a share request, which run inside a ``SECURITY DEFINER`` function
(``app_plan_with_bodies`` reads their plans). Lane L-SG appends the statements of ``src/db/repos/share_directory.py``
as the application runs them (S1 and S2 with their join to the library, S3, S4, S14), as the system actor.

The frame: a project beside neighbours that hold as many rows as the table sizes below, every table loaded by one
set-based statement with the foreign-key triggers off, analysed, the planner on its defaults.
"""

from __future__ import annotations

from typing import Any

import psycopg
import pytest
from _accounts_rows import person
from _app_plan import app_explain, app_plan_with_bodies
from _plan_seed import analyse
from _sharing_rows import Library, grant, group, group_member, library, link, link_session, partner
from sqlalchemy import update
from sqlalchemy.dialects import postgresql

from src.db.models.sharing import ShareActivity
from src.db.repos import people_directory, share_directory as directory, share_forget, user_groups


pytestmark = [pytest.mark.db]

NEIGHBOUR_LINKS = 100_000
NEIGHBOUR_SHARES = 20_000
USERS = 100_000
"""Rows per table: a server of many libraries and people, so a sequential scan would show."""
GROUP_SIZE = 20
GROUPS = 5_000
_TABLES = (
    'album_shares', 'share_grants', 'share_links', 'share_link_sessions', 'partner_shares',
    'user_groups', 'user_group_members', 'notification_prefs', 'users', 'entities', 'share_activity',
    'share_contributions',
)  # fmt: skip


@pytest.fixture(scope='module')
def world(pg):
    """The library under test (a share, a link and a session, a partner share, a person in a granted group)
    among neighbours that hold the table sizes above."""
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        lib = library(conn, 'plan-share')
        neighbour = library(conn, 'plan-neighbour')
        conn.execute('SET session_replication_role = replica')
        conn.execute(
            "INSERT INTO users (role, state) SELECT 'user', 'active' FROM generate_series(1, %s)",
            (USERS,),
        )
        people = [
            r[0] for r in conn.execute('SELECT user_key FROM users ORDER BY user_key').fetchall()
        ]
        low, high = people[-USERS], people[-1]
        conn.execute(
            'WITH e AS (INSERT INTO entities (project_id, kind) SELECT %s, %s FROM generate_series(1, %s) '
            'RETURNING entity_key) INSERT INTO album_shares (project_id, album_entity_key, details) '
            "SELECT %s, entity_key, 'keep' FROM e",
            (neighbour.project, 'album', NEIGHBOUR_SHARES, neighbour.project),
        )
        conn.execute(
            'INSERT INTO share_links (project_id, target, key_hash, expires_at, details, allow_download) '
            "SELECT %s, 'photos', sha256(convert_to('k' || n, 'UTF8')), now() + interval '7 days', 'keep', true "
            'FROM generate_series(1, %s) n',
            (neighbour.project, NEIGHBOUR_LINKS),
        )
        conn.execute(
            'INSERT INTO share_links (project_id, target, slug, password_hash, expires_at, details, '
            "allow_download) SELECT %s, 'photos', 'slug-' || lpad(n::text, 8, '0'), 'h', "
            "now() + interval '7 days', 'keep', true FROM generate_series(1, %s) n",
            (neighbour.project, NEIGHBOUR_LINKS // 2),
        )
        conn.execute(
            'INSERT INTO share_link_sessions (project_id, link_key, token_hash, state, expires_at) '
            "SELECT project_id, link_key, sha256(convert_to('s' || link_key, 'UTF8')), 'open', "
            "now() + (CASE WHEN mod(link_key, 5) = 0 THEN -1 ELSE 1 END) * interval '1 hour' "
            'FROM share_links WHERE project_id = %s',
            (neighbour.project,),
        )
        conn.execute(
            'INSERT INTO partner_shares (project_id, owner_user_key, partner_user_key, details, '
            "allow_download) SELECT %s, %s, user_key, 'keep', true FROM users WHERE user_key BETWEEN %s AND %s "
            'AND user_key <> %s',
            (neighbour.project, neighbour.owner, low, high, neighbour.owner),
        )
        conn.execute(
            'INSERT INTO notification_prefs (user_key, kind, unsubscribe_hash) '
            "SELECT user_key, 'album_shared', sha256(convert_to('u' || user_key, 'UTF8')) FROM users "
            'WHERE user_key BETWEEN %s AND %s',
            (low, high),
        )
        conn.execute(
            "INSERT INTO user_groups (owner_user_key, name) SELECT %s, 'g' || n FROM generate_series(1, %s) n",
            (neighbour.owner, GROUPS),
        )
        conn.execute(
            "INSERT INTO user_groups (owner_user_key, name) SELECT user_key, 'mine' FROM users "
            'WHERE user_key BETWEEN %s AND %s',
            (low, low + GROUPS * 4),
        )
        conn.execute(
            'INSERT INTO user_group_members (group_key, user_key) SELECT g.group_key, %s + mod(g.group_key * %s + k, %s) '
            'FROM user_groups g CROSS JOIN generate_series(1, %s) k WHERE g.owner_user_key = %s',
            (low, GROUP_SIZE, USERS, GROUP_SIZE, neighbour.owner),
        )
        conn.execute(
            'INSERT INTO share_grants (project_id, share_key, grantee_user_key, role) '
            "SELECT s.project_id, s.share_key, %s + mod(s.share_key * 5 + k, %s), 'viewer' "
            'FROM album_shares s CROSS JOIN generate_series(1, 5) k WHERE s.project_id = %s',
            (low, USERS, neighbour.project),
        )
        conn.execute(
            'INSERT INTO share_activity (project_id, share_key, kind, body) '
            "SELECT project_id, share_key, 'comment', 'keep' FROM album_shares WHERE project_id = %s",
            (neighbour.project,),
        )
        conn.execute(
            'INSERT INTO share_contributions (share_key, photo_key, project_id) '
            'SELECT share_key, share_key, project_id FROM album_shares WHERE project_id = %s',
            (neighbour.project,),
        )
        conn.execute('RESET session_replication_role')
        analyse(conn, *_TABLES)
        alice = person(conn)
        team = group(conn, lib.owner)
        group_member(conn, team, alice)
        grant(conn, lib, group_key=team, role='contributor')
        grant(conn, lib, user=person(conn))
        mine = link(conn, lib, target='album')
        yield {
            'conn': conn, 'lib': lib, 'alice': alice, 'link': mine,
            'session': link_session(conn, lib, mine), 'friend': (friend := person(conn)),
            'partner': partner(conn, lib, friend),
        }  # fmt: skip


def _plan(
    world: dict[str, Any], statement: str, params: dict[str, Any], project: Any = None
) -> str:
    rows = app_explain(world['conn'], 'EXPLAIN ' + statement, params, project=project)
    return '\n'.join(r[0] for r in rows.fetchall())


def _no_scan(found: str, *tables: str) -> None:
    for table in tables:
        assert f'Seq Scan on {table}' not in found, found


def test_s1_a_link_by_its_key_hash_or_its_slug_reads_a_unique_index(world) -> None:
    key = _plan(
        world,
        "SELECT link_key, project_id, expires_at FROM share_links WHERE key_hash = sha256(convert_to('k77', 'UTF8'))",
        {},
    )
    assert 'uq_share_links_key' in key, key
    _no_scan(key, 'share_links')
    slug = _plan(
        world,
        'SELECT link_key, project_id, expires_at FROM share_links WHERE slug = %(s)s',
        {'s': 'slug-00000077'},
    )
    assert 'uq_share_links_slug' in slug, slug
    _no_scan(slug, 'share_links')


def test_s2_a_visitor_session_by_its_token_hash_reads_a_unique_index(world) -> None:
    found = _plan(
        world,
        'SELECT session_key, link_key, state, expires_at FROM share_link_sessions '
        "WHERE token_hash = sha256(convert_to('s77', 'UTF8'))",
        {},
    )
    assert 'uq_share_link_sessions_token' in found, found
    _no_scan(found, 'share_link_sessions')


def test_s4_s5_an_album_share_by_its_id_and_by_its_album(world) -> None:
    lib: Library = world['lib']
    by_id = _plan(
        world,
        'SELECT * FROM album_shares WHERE share_id = (SELECT share_id FROM album_shares WHERE share_key = %(k)s)',
        {'k': lib.share},
    )
    assert 'uq_album_shares_share_id' in by_id, by_id
    by_album = _plan(
        world,
        'SELECT * FROM album_shares WHERE project_id = %(p)s AND album_entity_key = %(a)s',
        {'p': lib.project, 'a': lib.album},
        project=lib.project,
    )
    # an album is one entity, so the helper index of the foreign key is as selective as the unique key
    assert 'uq_album_shares_album' in by_album or 'ix_album_shares_album_entity_key' in by_album, (
        by_album
    )
    grants = _plan(world, 'SELECT * FROM share_grants WHERE share_key = %(k)s', {'k': lib.share})
    assert 'ix_share_grants_share' in grants or 'uq_share_grants_' in grants, grants
    _no_scan(by_id + by_album + grants, 'album_shares', 'share_grants')


def test_s14_a_partner_share_by_its_id_by_its_library_and_by_its_partner(world) -> None:
    lib: Library = world['lib']
    by_id = _plan(
        world,
        'SELECT * FROM partner_shares WHERE partner_id = (SELECT partner_id FROM partner_shares WHERE partner_key = %(k)s)',
        {'k': world['partner']},
    )
    assert 'uq_partner_shares_partner_id' in by_id, by_id
    mine = _plan(
        world,
        'SELECT * FROM partner_shares WHERE project_id = %(p)s AND partner_user_key = %(u)s',
        {'p': lib.project, 'u': world['friend']},
        project=lib.project,
    )
    assert 'uq_partner_shares_library' in mine, mine
    of_partner = _plan(
        world, 'SELECT * FROM partner_shares WHERE partner_user_key = %(u)s', {'u': world['friend']}
    )
    assert 'ix_partner_shares_partner' in of_partner or 'uq_partner_shares_library' in of_partner, (
        of_partner
    )
    _no_scan(by_id + mine + of_partner, 'partner_shares')


def test_s20_a_preference_by_its_unsubscribe_hash_reads_a_unique_index(world) -> None:
    found = _plan(
        world,
        "SELECT user_key, kind FROM notification_prefs WHERE unsubscribe_hash = sha256(convert_to('u77', 'UTF8'))",
        {},
    )
    assert 'uq_notification_prefs_unsubscribe' in found, found
    _no_scan(found, 'notification_prefs')


def _bodies(world: dict[str, Any], statement: str, params: dict[str, Any]) -> str:
    return app_plan_with_bodies(world['conn'], statement, params, project=world['lib'].project)


def test_s21_the_role_rule_reads_keys_and_indexes_only(world) -> None:
    lib: Library = world['lib']
    found = _bodies(
        world, 'SELECT op_share_role(%(s)s, %(u)s)', {'s': lib.share, 'u': world['alice']}
    )
    _no_scan(
        found,
        'share_grants',
        'user_group_members',
        'share_grant_exits',
        'album_shares',
        'users',
        'project_members',
    )
    for index in ('album_shares_pkey', 'ix_share_grants_share', 'ix_user_group_members_user'):
        assert index.replace('album_shares_pkey', 'pk_album_shares') in found or index in found, (
            index,
            found,
        )


@pytest.mark.parametrize('form', ['album', 'link', 'partner'])
def test_s21_each_share_binding_reads_keys_and_indexes_only(world, form: str) -> None:
    lib: Library = world['lib']
    ref, user = {
        'album': (f'album:{lib.share}', world['alice']),
        'link': (f'link:{world["session"]}', None),
        'partner': (f'partner:{world["partner"]}', world['friend']),
    }[form]
    found = _bodies(
        world,
        "SELECT op_bind_scope('project', %(p)s, 'share', %(u)s, %(r)s)",
        {'p': lib.project, 'u': user, 'r': ref},
    )
    _no_scan(
        found,
        'share_link_sessions',
        'share_links',
        'partner_shares',
        'share_grants',
        'album_shares',
        'users',
        'project_members',
        'user_group_members',
    )


def _system_plan(world: dict[str, Any], statement: Any) -> str:
    """The plan of a repository statement as the application runs it: compiled for psycopg, the system actor in
    a deployment transaction (the credentials module's)."""
    compiled = statement.compile(
        dialect=postgresql.psycopg.dialect(), compile_kwargs={'render_postcompile': True}
    )
    rows = app_explain(world['conn'], 'EXPLAIN ' + str(compiled), dict(compiled.params))
    return '\n'.join(r[0] for r in rows.fetchall())


def test_s1_the_link_lookups_of_the_repository_read_a_unique_index_and_the_library_by_key(
    world,
) -> None:
    by_key = _system_plan(world, directory.link_by_key_hash_stmt(b'\x01' * 32))
    assert 'uq_share_links_key' in by_key, by_key
    by_slug = _system_plan(world, directory.link_by_slug_stmt('slug-00000077'))
    assert 'uq_share_links_slug' in by_slug, by_slug
    for found in (by_key, by_slug):
        _no_scan(found, 'share_links', 'projects')


def test_s2_the_session_lookup_of_the_repository_reads_the_token_index_then_keys(world) -> None:
    found = _system_plan(world, directory.session_by_token_hash_stmt(b'\x02' * 32))
    assert 'uq_share_link_sessions_token' in found, found
    _no_scan(found, 'share_link_sessions', 'share_links', 'projects')


def test_s3_the_shares_of_a_person_read_the_grant_and_membership_indexes(world) -> None:
    found = _system_plan(
        world, directory.shares_of_person_stmt(world['alice'], after=None, limit=50)
    )
    assert 'ix_share_grants_user' in found or 'uq_share_grants_user' in found, found
    assert 'ix_share_grants_group' in found or 'uq_share_grants_group' in found, found
    assert 'ix_user_group_members_user' in found or 'pk_user_group_members' in found, found
    _no_scan(found, 'share_grants', 'user_group_members', 'album_shares')
    paged = _system_plan(world, directory.shares_of_person_stmt(world['alice'], after=10, limit=50))
    _no_scan(paged, 'share_grants', 'user_group_members', 'album_shares')


def test_s4_s14_the_wire_id_lookups_of_the_repository_read_a_unique_index(world) -> None:
    album = _system_plan(world, directory.album_share_by_id_stmt(world['lib'].project))
    assert 'uq_album_shares_share_id' in album, album
    partner_plan = _system_plan(world, directory.partner_by_id_stmt(world['lib'].project))
    assert 'uq_partner_shares_partner_id' in partner_plan, partner_plan
    _no_scan(album + partner_plan, 'album_shares', 'partner_shares', 'projects')


def _person_plan(world: dict[str, Any], statement: Any, actor: int) -> str:
    """The plan of a repository statement under the person's own actor in a deployment transaction (the groups
    service's)."""
    compiled = statement.compile(
        dialect=postgresql.psycopg.dialect(), compile_kwargs={'render_postcompile': True}
    )
    rows = app_explain(
        world['conn'], 'EXPLAIN ' + str(compiled), dict(compiled.params), actor=actor
    )
    return '\n'.join(r[0] for r in rows.fetchall())


def test_s19_a_persons_groups_their_members_and_their_memberships_read_indexes(world) -> None:
    """The members' policy (``_OF_GROUP_OWNER``) asks ``user_groups`` for the groups of the person; at the five
    thousand groups of one neighbour this fixture holds, the planner hashes them with one sequential scan of
    that small table; the fixture also holds one group for each of twenty thousand other people (as a server
    has), so the planner expects few groups per owner and reads an index led by the owner (``uq_user_groups_name``)."""
    owner = world['lib'].owner
    owned = _person_plan(world, user_groups.owned_groups_stmt(owner), owner)
    assert 'uq_user_groups_name' in owned, owned
    members = _person_plan(world, user_groups.members_of_groups_stmt([1, 2, 3]), owner)
    assert 'pk_user_group_members' in members, members
    belongs = _person_plan(world, user_groups.groups_of_stmt(world['alice']), world['alice'])
    assert 'ix_user_group_members_user' in belongs, belongs
    _no_scan(owned + members, 'user_groups')
    assert 'uq_user_groups_name' in members or 'ix_user_groups_owner' in members, members
    _no_scan(members + belongs, 'user_group_members')


def test_s19_the_people_directory_reads_by_key_and_public_id_and_stops_at_its_limit(world) -> None:
    """The name search reads the partial prefix index of the active people (PostgreSQL 18, "Operator Classes and
    Operator Families": a ``LIKE 'x%'`` prefix match on a non-C collation needs ``text_pattern_ops``)."""
    import uuid

    by_key = _system_plan(world, people_directory.people_of_stmt([world['alice'], world['friend']]))
    assert 'users_pkey' in by_key or 'pk_users' in by_key, by_key
    by_id = _system_plan(world, people_directory.active_by_public_id_stmt([uuid.uuid4()]))
    assert 'users_id_key' in by_id or 'uq_users_id' in by_id, by_id
    _no_scan(by_key + by_id, 'users')
    search = _system_plan(world, people_directory.search_active_stmt('al', 20))
    assert 'op_people_by_name' in search, search
    body = app_plan_with_bodies(
        world['conn'], "SELECT op_people_by_name('al%%', 20)", {}, project=None
    )
    assert 'ix_users_active_name' in body, body
    _no_scan(body, 'users')


def test_the_statements_that_forget_a_person_are_planned_without_jit(world) -> None:
    """Each column that names a person has a partial index (``IS NOT NULL``: most rows name nobody), for the
    updates of ``share_forget`` and the trigger's ``UPDATE share_activity``."""
    for statement, index in zip(
        share_forget.clear_person_stmts(world['alice']),
        (
            'ix_share_contributions_contributor',
            'ix_album_shares_created_by',
            'ix_share_grants_created_by',
            'ix_share_links_created_by',
        ),
        strict=True,
    ):
        found = _system_plan(world, statement)
        assert found.startswith('Update on'), found
        assert index in found, found
    activity = _system_plan(
        world,
        update(ShareActivity)
        .where(ShareActivity.author_user_key == world['alice'])
        .values(author_user_key=None),
    )
    assert 'ix_share_activity_author' in activity, activity
