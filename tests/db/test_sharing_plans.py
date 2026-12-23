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

import datetime as dt
import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _accounts_rows import person
from _plan_seed import analyse
from _sharing_rows import (
    Library,
    album_share,
    bulk_photos,
    entity,
    grant,
    group,
    group_member,
    library,
    link,
    link_session,
    partner,
)  # fmt: skip
from _site_plan import assert_plan, explain, plan_of, run_real
from fixtures.seed_cache import Seed, seed_handle
from sqlalchemy import text, update

from src.db.models.sharing import ShareActivity
from src.db.queries.library_filter import LibraryScope, summary_buckets_sql
from src.db.repos import (
    album_shares,
    library_zip,
    notifications,
    partner_shares,
    people_directory,
    person_links,
    share_activity,
    share_directory as directory,
    share_forget,
    share_links,
    share_reads,
    share_uploads,
    user_groups,
)
from src.domain.library_filter import LibraryFilterSpec
from src.services.library import query


if TYPE_CHECKING:
    from src.db.queries.keyset import Segment


pytestmark = [pytest.mark.db]

NEIGHBOUR_LINKS = 100_000
NEIGHBOUR_SHARES = 20_000
USERS = 100_000
"""Rows per table: a server of many libraries and people, so a sequential scan would show."""
PARTNER_LIBRARIES = 1_000
PARTNERS_PER_LIBRARY = 100
"""Partner shares as a server holds them: many libraries, at most 100 partners in each."""
GROUP_SIZE = 20
GROUPS = 5_000
_TABLES = (
    'album_shares', 'share_grants', 'share_links', 'share_link_sessions', 'partner_shares',
    'user_groups', 'user_group_members', 'notification_prefs', 'users', 'entities', 'share_activity',
    'share_contributions',
)  # fmt: skip


def _seed(conn: psycopg.Connection) -> dict[str, Any]:
    """The library under test (a share, a link and a session, a partner share, a person in a granted group)
    among neighbours that hold the table sizes above."""
    lib = library(conn, 'plan-share')
    neighbour = library(conn, 'plan-neighbour')
    conn.execute('SET session_replication_role = replica')
    conn.execute(
        "INSERT INTO users (role, state) SELECT 'user', 'active' FROM generate_series(1, %s)",
        (USERS,),
    )
    people = [r[0] for r in conn.execute('SELECT user_key FROM users ORDER BY user_key').fetchall()]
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
        "allow_download) SELECT md5('partner-library-' || g)::uuid, %s, %s + mod(g * 7 + k, %s), 'keep', true "
        'FROM generate_series(1, %s) g CROSS JOIN generate_series(1, %s) k '
        'WHERE %s + mod(g * 7 + k, %s) <> %s',
        (
            neighbour.owner,
            low,
            USERS,
            PARTNER_LIBRARIES,
            PARTNERS_PER_LIBRARY,
            low,
            USERS,
            neighbour.owner,
        ),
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
    friend = person(conn)
    return {
        'project': str(lib.project),
        'owner': lib.owner,
        'album': lib.album,
        'share': lib.share,
        'alice': alice,
        'link': mine,
        'session': link_session(conn, lib, mine),
        'friend': friend,
        'partner': partner(conn, lib, friend),
    }


PG_SEED = Seed(_seed)


@pytest.fixture(scope='module')
def world(pg):
    """The seeded library under test and its connection."""
    handle = seed_handle(pg, PG_SEED)
    lib = Library(uuid.UUID(handle['project']), handle['owner'], handle['album'], handle['share'])
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        yield {
            'conn': conn, 'lib': lib, 'alice': handle['alice'], 'link': handle['link'],
            'session': handle['session'], 'friend': handle['friend'], 'partner': handle['partner'],
        }  # fmt: skip


def _no_scan(found: str, *tables: str) -> None:
    for table in tables:
        assert f'Seq Scan on {table}' not in found, found


def test_s1_a_link_by_its_key_hash_or_its_slug_reads_a_unique_index(world) -> None:
    key = explain(
        world['conn'],
        "SELECT link_key, project_id, expires_at FROM share_links WHERE key_hash = sha256(convert_to('k77', 'UTF8'))",
        {},
        project=None,
    )
    assert 'uq_share_links_key' in key, key
    _no_scan(key, 'share_links')
    slug = explain(
        world['conn'],
        'SELECT link_key, project_id, expires_at FROM share_links WHERE slug = %(s)s',
        {'s': 'slug-00000077'},
        project=None,
    )
    assert 'uq_share_links_slug' in slug, slug
    _no_scan(slug, 'share_links')


def test_s2_a_visitor_session_by_its_token_hash_reads_a_unique_index(world) -> None:
    found = explain(
        world['conn'],
        'SELECT session_key, link_key, state, expires_at FROM share_link_sessions '
        "WHERE token_hash = sha256(convert_to('s77', 'UTF8'))",
        {},
        project=None,
    )
    assert 'uq_share_link_sessions_token' in found, found
    _no_scan(found, 'share_link_sessions')


def test_s4_s5_an_album_share_by_its_id_and_by_its_album(world) -> None:
    lib: Library = world['lib']
    by_id = explain(
        world['conn'],
        'SELECT * FROM album_shares WHERE share_id = (SELECT share_id FROM album_shares WHERE share_key = %(k)s)',
        {'k': lib.share},
        project=None,
    )
    assert 'uq_album_shares_share_id' in by_id, by_id
    by_album = explain(
        world['conn'],
        'SELECT * FROM album_shares WHERE project_id = %(p)s AND album_entity_key = %(a)s',
        {'p': lib.project, 'a': lib.album},
        project=lib.project,
    )
    # an album is one entity, so the helper index of the foreign key is as selective as the unique key
    assert 'uq_album_shares_album' in by_album or 'ix_album_shares_album_entity_key' in by_album, (
        by_album
    )
    grants = explain(
        world['conn'],
        'SELECT * FROM share_grants WHERE share_key = %(k)s',
        {'k': lib.share},
        project=None,
    )
    assert 'ix_share_grants_share' in grants or 'uq_share_grants_' in grants, grants
    _no_scan(by_id + by_album + grants, 'album_shares', 'share_grants')


def test_s14_a_partner_share_by_its_id_by_its_library_and_by_its_partner(world) -> None:
    lib: Library = world['lib']
    by_id = explain(
        world['conn'],
        'SELECT * FROM partner_shares WHERE partner_id = (SELECT partner_id FROM partner_shares WHERE partner_key = %(k)s)',
        {'k': world['partner']},
        project=None,
    )
    assert 'uq_partner_shares_partner_id' in by_id, by_id
    mine = explain(
        world['conn'],
        'SELECT * FROM partner_shares WHERE project_id = %(p)s AND partner_user_key = %(u)s',
        {'p': lib.project, 'u': world['friend']},
        project=lib.project,
    )
    assert 'uq_partner_shares_library' in mine, mine
    of_partner = explain(
        world['conn'],
        'SELECT * FROM partner_shares WHERE partner_user_key = %(u)s',
        {'u': world['friend']},
        project=None,
    )
    assert 'ix_partner_shares_partner' in of_partner or 'uq_partner_shares_library' in of_partner, (
        of_partner
    )
    _no_scan(by_id + mine + of_partner, 'partner_shares')


def test_s20_a_preference_by_its_unsubscribe_hash_reads_a_unique_index(world) -> None:
    found = explain(
        world['conn'],
        "SELECT user_key, kind FROM notification_prefs WHERE unsubscribe_hash = sha256(convert_to('u77', 'UTF8'))",
        {},
        project=None,
    )
    assert 'uq_notification_prefs_unsubscribe' in found, found
    _no_scan(found, 'notification_prefs')


def test_s21_the_role_rule_reads_keys_and_indexes_only(world) -> None:
    lib: Library = world['lib']
    found = explain(
        world['conn'],
        'SELECT op_share_role(%(s)s, %(u)s)',
        {'s': lib.share, 'u': world['alice']},
        project=world['lib'].project,
        bodies=True,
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
    found = explain(
        world['conn'],
        "SELECT op_bind_scope('project', %(p)s, 'share', %(u)s, %(r)s)",
        {'p': lib.project, 'u': user, 'r': ref},
        project=world['lib'].project,
        bodies=True,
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


def test_s1_the_link_lookups_of_the_repository_read_a_unique_index_and_the_library_by_key(
    world,
) -> None:
    by_key = plan_of(world['conn'], directory.link_by_key_hash_stmt(b'\x01' * 32))
    assert 'uq_share_links_key' in by_key, by_key
    by_slug = plan_of(world['conn'], directory.link_by_slug_stmt('slug-00000077'))
    assert 'uq_share_links_slug' in by_slug, by_slug
    for found in (by_key, by_slug):
        _no_scan(found, 'share_links', 'projects')


def test_s2_the_session_lookup_of_the_repository_reads_the_token_index_then_keys(world) -> None:
    found = plan_of(world['conn'], directory.session_by_token_hash_stmt(b'\x02' * 32))
    assert 'uq_share_link_sessions_token' in found, found
    _no_scan(found, 'share_link_sessions', 'share_links', 'projects')


def test_s3_the_shares_of_a_person_read_the_grant_and_membership_indexes(world) -> None:
    found = plan_of(
        world['conn'], directory.shares_of_person_stmt(world['alice'], after=None, limit=50)
    )
    assert 'ix_share_grants_user' in found or 'uq_share_grants_user' in found, found
    assert 'ix_share_grants_group' in found or 'uq_share_grants_group' in found, found
    assert 'ix_user_group_members_user' in found or 'pk_user_group_members' in found, found
    _no_scan(found, 'share_grants', 'user_group_members', 'album_shares')
    paged = plan_of(
        world['conn'], directory.shares_of_person_stmt(world['alice'], after=10, limit=50)
    )
    _no_scan(paged, 'share_grants', 'user_group_members', 'album_shares')


def test_s22_the_audience_of_a_share_reads_its_grants_and_their_groups_by_index(world) -> None:
    """The people an upload or an owner's add tells: one page of candidates by key, each judged by ``op_share_role``
    (whose own plan S21 reads), among 100,000 people and 20,000 shares."""
    share = world['lib'].share
    first = plan_of(world['conn'], directory.grantees_of_share_stmt(share, after=0, limit=500))
    assert 'ix_share_grants_share' in first or 'uq_share_grants_' in first, first
    assert 'pk_user_group_members' in first or 'ix_user_group_members' in first, first
    _no_scan(first, 'share_grants', 'user_group_members', 'users')
    paged = plan_of(world['conn'], directory.grantees_of_share_stmt(share, after=10, limit=500))
    _no_scan(paged, 'share_grants', 'user_group_members', 'users')


def test_s4_s14_the_wire_id_lookups_of_the_repository_read_a_unique_index(world) -> None:
    album = plan_of(world['conn'], directory.album_share_by_id_stmt(world['lib'].project))
    assert 'uq_album_shares_share_id' in album, album
    partner_plan = plan_of(world['conn'], directory.partner_by_id_stmt(world['lib'].project))
    assert 'uq_partner_shares_partner_id' in partner_plan, partner_plan
    _no_scan(album + partner_plan, 'album_shares', 'partner_shares', 'projects')


PERSONS = 20_000
LINKS_ASKED = 50


ALBUM_PHOTOS = 30_000
ALBUM_MEMBERS = 1_000


def _shared_album(conn: Any, project: Any) -> int:
    """A library of ``ALBUM_PHOTOS`` photos, each with one face that a person owns, and an album of the first ``ALBUM_MEMBERS``."""
    photos = bulk_photos(conn, project, ALBUM_PHOTOS)
    conn.execute(
        'INSERT INTO photo_state (photo_key, project_id, revision, updated_at) '
        'SELECT photo_key, project_id, 1, now() FROM photos WHERE photo_key = ANY(%s)',
        (photos,),
    )
    album = entity(conn, project)
    conn.execute(
        'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, source, position) '
        "SELECT %s, %s, 'photo', photo_key, 'human', photo_key FROM photos WHERE photo_key = ANY(%s)",
        (album, project, photos[:ALBUM_MEMBERS]),
    )
    analyser = (
        conn.execute(
            "INSERT INTO analysers (kind, name, version, config_sha256) VALUES ('face_detector', 'plan-people', '1', %s) "
            'ON CONFLICT DO NOTHING RETURNING analyser_id',
            ('c' * 64,),
        ).fetchone()
        or conn.execute("SELECT analyser_id FROM analysers WHERE name = 'plan-people'").fetchone()
    )
    conn.execute(
        'INSERT INTO faces (project_id, photo_key, face_id, analyser_id, bbox, landmarks, det_score, side_px) '
        "SELECT %s, photo_key, gen_random_uuid(), %s, '{0.1,0.1,0.3,0.3}', array_fill(0.5::real, ARRAY[10]), 0.9, 80 "
        'FROM photos WHERE photo_key = ANY(%s)',
        (project, analyser[0], photos),
    )
    analyse(conn, 'faces')
    conn.execute(
        'INSERT INTO face_state (face_key, project_id, person_entity_key, person_state) '
        "SELECT f.face_key, f.project_id, p.entity_key, 'assigned' FROM faces f "
        "JOIN (SELECT entity_key, row_number() OVER (ORDER BY entity_key) AS n FROM entities WHERE project_id = %s AND kind = 'person') p "
        'ON p.n = 1 + mod(f.face_key, 1000) WHERE f.project_id = %s',
        (project, project),
    )
    return album


@pytest.fixture(scope='module')
def people_world(world):
    """The recipient's library and the library shared with them, each with the persons of a library of
    thousands, every one of the recipient's linked and accepted to one of the owner's; one in ten of the owner's
    never shared."""
    conn, lib = world['conn'], world['lib']
    owner = library(conn, 'plan-people-owner')
    conn.execute('SET session_replication_role = replica')
    for project in (lib.project, owner.project):
        conn.execute(
            "WITH e AS (INSERT INTO entities (project_id, kind) SELECT %s, 'person' "
            'FROM generate_series(1, %s) RETURNING entity_key, project_id) '
            'INSERT INTO entity_state (entity_key, project_id, kind, name, state, revision, updated_at) '
            "SELECT entity_key, project_id, 'person', 'p' || entity_key, 'active', 1, now() FROM e",
            (project, PERSONS),
        )
    # without it the planner takes the new persons for one row and joins them in a nested loop: 20,000 x 20,000
    analyse(conn, 'entities')
    conn.execute(
        'INSERT INTO person_links (project_id, person_entity_key, other_project_id, other_person_entity_id, state) '
        "SELECT %s, m.entity_key, %s, o.entity_id, 'accepted' FROM "
        "(SELECT entity_key, row_number() OVER (ORDER BY entity_key) AS n FROM entities WHERE project_id = %s AND kind = 'person') m "
        "JOIN (SELECT entity_id, row_number() OVER (ORDER BY entity_key) AS n FROM entities WHERE project_id = %s AND kind = 'person') o USING (n)",
        (lib.project, owner.project, lib.project, owner.project),
    )
    conn.execute(
        'INSERT INTO person_share_optouts (project_id, person_entity_key) SELECT project_id, entity_key '
        "FROM entities WHERE project_id = %s AND kind = 'person' AND mod(entity_key, 10) = 0",
        (owner.project,),
    )
    album = _shared_album(conn, owner.project)
    conn.execute('RESET session_replication_role')
    analyse(
        conn, 'entities', 'entity_state', 'person_links', 'person_share_optouts', 'photos',
        'photo_state', 'membership_state', 'faces', 'face_state',
    )  # fmt: skip
    asked = [
        r[0]
        for r in conn.execute(
            'SELECT entity_id FROM entities WHERE project_id = %s AND kind = %s LIMIT %s',
            (owner.project, 'person', LINKS_ASKED),
        ).fetchall()
    ]
    keys = [
        r[0]
        for r in conn.execute(
            'SELECT entity_key FROM entities WHERE project_id = %s AND kind = %s LIMIT %s',
            (owner.project, 'person', LINKS_ASKED),
        ).fetchall()
    ]
    return {**world, 'owner': owner, 'asked': asked, 'keys': keys, 'album': album}


def test_s17_the_names_of_linked_persons_read_the_link_index_of_the_other_library(
    people_world,
) -> None:
    lib: Library = people_world['lib']
    statement = person_links.NAMES_OF_LINKED.bindparams(
        p=lib.project, other=people_world['owner'].project, ids=people_world['asked']
    )
    found = plan_of(people_world['conn'], statement, project=lib.project)
    assert 'ix_person_links_other' in found, found
    _no_scan(found, 'person_links', 'entity_state')


def test_s17_the_persons_nobody_kept_out_are_read_by_key_and_by_the_opt_out_index(
    people_world,
) -> None:
    owner: Library = people_world['owner']
    statement = person_links._SHAREABLE.bindparams(p=owner.project, keys=people_world['keys'])
    found = plan_of(people_world['conn'], statement, project=owner.project)
    assert 'pk_entities' in found, found
    assert 'pk_person_share_optouts' in found or 'ix_person_share_optouts_person' in found, found
    _no_scan(found, 'entities', 'person_share_optouts')


def test_s17_the_links_of_a_person_read_the_person_index(people_world) -> None:
    lib: Library = people_world['lib']
    statement = person_links.LINKS_OF_PERSON.bindparams(
        p=lib.project, person=people_world['keys'][0]
    )
    found = plan_of(people_world['conn'], statement, project=lib.project)
    assert 'ix_person_links_person' in found, found
    _no_scan(found, 'person_links')


def test_s17_a_link_is_found_by_its_wire_id_through_an_index(people_world) -> None:
    lib: Library = people_world['lib']
    link_id, person = (
        people_world['conn']
        .execute(
            'SELECT link_id, person_entity_key FROM person_links WHERE project_id = %s LIMIT 1',
            (lib.project,),
        )
        .fetchone()
    )
    statement = person_links.LINK_OF_PERSON.bindparams(
        p=lib.project, person=person, link_id=link_id
    )
    found = plan_of(people_world['conn'], statement, project=lib.project)
    assert 'uq_person_links_link_id' in found or 'ix_person_links_person' in found, found
    _no_scan(found, 'person_links')


def test_s17_the_persons_of_a_shared_album_are_read_by_the_album_members_and_their_faces(
    people_world,
) -> None:
    owner: Library = people_world['owner']
    rule = (
        's.trashed_at IS NULL', 'NOT s.hidden', 'NOT s.archived', "s.media_kind = 'photo'",
    )  # fmt: skip
    statement = person_links.persons_in_albums_stmt(rule).bindparams(
        p=owner.project, albums=[people_world['album']], states=['assigned', 'confirmed']
    )
    found = plan_of(people_world['conn'], statement, project=owner.project)
    assert 'Index Scan using ix_membership_state' in found or 'pk_membership_state' in found, found
    _no_scan(found, 'membership_state', 'photo_state', 'faces', 'face_state')


def test_s17_a_persons_of_wire_ids_and_a_decision_read_the_person_keys(people_world) -> None:
    lib: Library = people_world['lib']
    ids = people_world['asked']
    found = plan_of(
        people_world['conn'],
        person_links._PERSON_KEYS.bindparams(p=lib.project, ids=ids),
        project=lib.project,
    )
    assert 'uq_entities_entity_id' in found, found
    _no_scan(found, 'entities')
    decide = plan_of(
        people_world['conn'],
        person_links._DECIDE.bindparams(
            p=lib.project,
            person=people_world['keys'][0],
            link=1,
            to='accepted',
            from_states=['proposed'],
        ),
        project=lib.project,
    )
    assert 'ix_person_links_person' in decide, decide
    _no_scan(decide, 'person_links')


def test_s17_a_shared_photo_that_shows_a_person_is_found_by_the_album_members(people_world) -> None:
    owner: Library = people_world['owner']
    rule = ('s.trashed_at IS NULL', 'NOT s.hidden', 'NOT s.archived', "s.media_kind = 'photo'")
    person = (
        people_world['conn']
        .execute(
            'SELECT person_entity_key FROM face_state WHERE project_id = %s LIMIT 1',
            (owner.project,),
        )
        .fetchone()[0]
    )
    statement = person_links.photo_of_person_stmt(rule).bindparams(
        p=owner.project, albums=[people_world['album']], person=person, states=['assigned']
    )
    found = plan_of(people_world['conn'], statement, project=owner.project)
    _no_scan(found, 'membership_state', 'photo_state', 'faces', 'face_state', 'photos')


def test_s17_the_persons_of_a_whole_library_are_probed_one_by_one_through_the_face_indexes(
    people_world,
) -> None:
    """A partner share shows the whole library: each person of it (30,000 photos, a thousand persons here) looks for
    one face of a shared photo through the person's face index and stops at the first, so no pass over the library's
    faces or photos is read."""
    owner: Library = people_world['owner']
    statement = person_links.persons_in_library_stmt(SHARE_RULE).bindparams(
        p=owner.project, states=['assigned', 'confirmed']
    )
    found = plan_of(people_world['conn'], statement, project=owner.project)
    assert 'ix_face_state_person_entity_key' in found, found
    _no_scan(found, 'photo_state', 'faces', 'face_state')


def test_s17_a_photo_of_the_whole_library_that_shows_a_person_is_found_by_the_persons_faces(
    people_world,
) -> None:
    owner: Library = people_world['owner']
    person = (
        people_world['conn']
        .execute(
            'SELECT person_entity_key FROM face_state WHERE project_id = %s LIMIT 1',
            (owner.project,),
        )
        .fetchone()[0]
    )
    statement = person_links.photo_of_person_in_library_stmt(SHARE_RULE).bindparams(
        p=owner.project, person=person, states=['assigned', 'confirmed']
    )
    found = plan_of(people_world['conn'], statement, project=owner.project)
    assert 'ix_face_state_person_entity_key' in found, found
    _no_scan(found, 'photo_state', 'faces', 'face_state', 'photos')


# --- the share read path: S6 to S10 ---------------------------------------------------------------------------
SHARE_RULE = ('s.trashed_at IS NULL', 'NOT s.hidden', 'NOT s.archived', "s.media_kind = 'photo'")
SHARE_MEDIA_RULE = SHARE_RULE[:-1]
"""The rule of the share lists once they serve videos (plan 15 Q19): the same without the photo-only test."""
LINK_PHOTOS = 500


@pytest.fixture(scope='module')
def read_world(people_world):
    """The shared library of the people world (30,000 photos, an album of 1,000), half of it dated over a year,
    and a link of 500 of its photos."""
    conn, owner = people_world['conn'], people_world['owner']
    conn.execute(
        "UPDATE photo_state SET taken_local = now() - mod(photo_key, 8000) * interval '1 hour' "
        'WHERE project_id = %s AND mod(photo_key, 2) = 0',
        (owner.project,),
    )
    mine = link(conn, owner, target='photos')
    conn.execute(
        'INSERT INTO share_link_photos (link_key, photo_key, project_id, position) '
        'SELECT %s, photo_key, project_id, row_number() OVER (ORDER BY photo_key) FROM photo_state '
        'WHERE project_id = %s ORDER BY photo_key LIMIT %s',
        (mine, owner.project, LINK_PHOTOS),
    )
    conn.execute('SET session_replication_role = replica')
    conn.execute(
        'INSERT INTO share_links (project_id, target, key_hash, expires_at, details, allow_download) '
        "SELECT %s, 'photos', sha256(convert_to('rw' || n, 'UTF8')), now() + interval '7 days', 'keep', true "
        'FROM generate_series(1, 100) n',
        (owner.project,),
    )
    conn.execute(
        'INSERT INTO share_link_photos (link_key, photo_key, project_id, position) '
        'SELECT l.link_key, p.photo_key, l.project_id, p.n FROM share_links l CROSS JOIN LATERAL '
        '(SELECT photo_key, row_number() OVER (ORDER BY photo_key) AS n FROM photo_state '
        'WHERE project_id = l.project_id LIMIT %s) p WHERE l.project_id = %s AND l.link_key <> %s',
        (LINK_PHOTOS, owner.project, mine),
    )
    conn.execute(
        'INSERT INTO photo_places (photo_key, project_id, analyser_id, locality) '
        "SELECT photo_key, project_id, (SELECT min(analyser_id) FROM analysers), 'Lisbon' "
        'FROM photo_state WHERE project_id = %s',
        (owner.project,),
    )
    conn.execute(
        'INSERT INTO share_contributions (share_key, photo_key, project_id, guest_name) '
        "SELECT s.share_key, p.photo_key, s.project_id, 'g' FROM album_shares s CROSS JOIN LATERAL "
        '(SELECT photo_key FROM photos WHERE project_id = %s LIMIT 5) p WHERE s.project_id = %s',
        (owner.project, owner.project),
    )
    conn.execute(
        "WITH e AS (INSERT INTO entities (project_id, kind) SELECT %s, 'album' "
        'FROM generate_series(1, 100) RETURNING entity_key) '
        'INSERT INTO membership_state (entity_key, project_id, subject_kind, subject_key, source, position) '
        "SELECT e.entity_key, %s, 'photo', p.photo_key, 'human', p.photo_key FROM e CROSS JOIN LATERAL "
        '(SELECT photo_key FROM photo_state WHERE project_id = %s LIMIT 1000) p',
        (owner.project, owner.project, owner.project),
    )
    conn.execute('RESET session_replication_role')
    analyse(
        conn,
        'photo_state',
        'share_link_photos',
        'photo_places',
        'share_contributions',
        'photos',
        'membership_state',
        'entities',
    )
    return {**people_world, 'link_key': mine}


def _page_statement(world: dict[str, Any], spec: query.ListSpec, seg: Segment, after: Any) -> Any:
    owner: Library = world['owner']
    built = query.build(LibraryScope(project_id=owner.project, location_policy='store'), spec)
    sql, params = built.statement(seg, after, 51)
    return text(sql).bindparams(**params)


def test_s6_a_page_of_an_albums_photos_in_its_order_reads_the_position_index(read_world) -> None:
    spec = query.ListSpec(
        LibraryFilterSpec(),
        'album_position',
        order_key=read_world['album'],
        also=query.Also(SHARE_RULE),
    )
    first = plan_of(
        read_world['conn'],
        _page_statement(read_world, spec, 'v', None),
        project=read_world['owner'].project,
    )
    later = plan_of(
        read_world['conn'],
        _page_statement(read_world, spec, 'v', [500, read_world['album'] + 500]),
        project=read_world['owner'].project,
    )
    for found in (first, later):
        assert 'ix_membership_state_position' in found, found
        _no_scan(found, 'membership_state', 'photo_state')


def test_s7_a_page_of_a_links_photos_by_position_reads_the_position_index(read_world) -> None:
    owner: Library = read_world['owner']
    for after in (False, True):
        statement = share_reads.link_page_stmt(SHARE_RULE, after=after).bindparams(
            p=owner.project, link=read_world['link_key'], limit=51,
            **({'after_position': 100, 'after_key': 1} if after else {}),
        )  # fmt: skip
        found = plan_of(read_world['conn'], statement, project=owner.project)
        assert 'ix_share_link_photos_position' in found, found
        _no_scan(found, 'share_link_photos', 'photo_state')
    count = share_reads.link_count_stmt(SHARE_RULE).bindparams(
        p=owner.project, link=read_world['link_key'], cap=2001
    )
    found = plan_of(read_world['conn'], count, project=owner.project)
    assert 'pk_share_link_photos' in found or 'ix_share_link_photos_position' in found, found
    _no_scan(found, 'share_link_photos', 'photo_state')


def test_q19_the_share_lists_with_videos_read_the_same_indexes_as_the_photo_lists(
    read_world,
) -> None:
    """The list, count and is-it-in-the-share statements under the media rule: the photo-only conjunct left out
    changes no index (it was a filter on ``photo_state``)."""
    owner: Library = read_world['owner']
    spec = query.ListSpec(
        LibraryFilterSpec(),
        'album_position',
        order_key=read_world['album'],
        also=query.Also(SHARE_MEDIA_RULE),
    )
    found = plan_of(
        read_world['conn'],
        _page_statement(read_world, spec, 'v', None),
        project=read_world['owner'].project,
    )
    assert 'ix_membership_state_position' in found, found
    _no_scan(found, 'membership_state', 'photo_state')
    page = share_reads.link_page_stmt(SHARE_MEDIA_RULE, after=False).bindparams(
        p=owner.project, link=read_world['link_key'], limit=51
    )
    found = plan_of(read_world['conn'], page, project=owner.project)
    assert 'ix_share_link_photos_position' in found, found
    _no_scan(found, 'share_link_photos', 'photo_state')
    count = share_reads.link_count_stmt(SHARE_MEDIA_RULE).bindparams(
        p=owner.project, link=read_world['link_key'], cap=2001
    )
    _no_scan(
        plan_of(read_world['conn'], count, project=owner.project),
        'share_link_photos',
        'photo_state',
    )
    one = (
        read_world['conn']
        .execute(
            'SELECT p.image_id FROM photos p JOIN share_link_photos l ON l.photo_key = p.photo_key LIMIT 1'
        )
        .fetchone()[0]
    )
    inside = share_reads.photo_in_share_stmt('link', SHARE_MEDIA_RULE).bindparams(
        p=owner.project, image_id=one, link=read_world['link_key']
    )
    found = plan_of(read_world['conn'], inside, project=owner.project)
    assert 'uq_photos_image_id' in found, found
    _no_scan(found, 'photos', 'photo_state', 'share_link_photos')


@pytest.fixture(scope='module')
def months_world(read_world):
    """The read world (30,000 photos of one library) as a library really is: its month summary, a few hundred
    videos (``ix_photo_state_videos``) and a few hundred photos whose faces are not yet processed
    (``ix_analysis_ledger_open``, among a ledger of done rows)."""
    conn, owner = read_world['conn'], read_world['owner']
    conn.execute(
        "UPDATE photo_state SET media_kind = 'video' WHERE project_id = %s AND mod(photo_key, 100) = 1",
        (owner.project,),
    )
    conn.execute(
        'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
        "SELECT photo_key, project_id, 'face_detector', (SELECT min(analyser_id) FROM analysers), "
        "CASE WHEN mod(photo_key, 100) = 2 THEN 'pending' ELSE 'done' END "
        'FROM photo_state WHERE project_id = %s',
        (owner.project,),
    )
    conn.execute(
        'INSERT INTO sum_timeline (project_id, bucket, vis, n) '
        "SELECT project_id, coalesce(date_trunc('month', taken_local)::date, DATE '0001-01-01'), 0, count(*) "
        'FROM photo_state WHERE project_id = %s GROUP BY 1, 2',
        (owner.project,),
    )
    analyse(conn, 'photo_state', 'analysis_ledger', 'sum_timeline')
    return read_world


def test_s8_the_months_of_a_partners_library_read_the_summary_and_only_the_photos_the_rule_may_leave_out(
    months_world,
) -> None:
    """The month counts are the summary (a few rows) less the shown photos the share rule leaves out, each found
    from the videos index and the open face work and probed by the primary key of ``photo_state``; no pass over the
    library's photos is read (30,000 here)."""
    owner: Library = months_world['owner']
    statement, params = share_reads.left_out_months_stmt(
        (), LibraryScope(project_id=owner.project, location_policy='store'), SHARE_RULE, {}
    )
    found = plan_of(months_world['conn'], statement.bindparams(**params), project=owner.project)
    assert 'ix_photo_state_videos' in found, found
    assert 'ix_analysis_ledger_open' in found, found
    assert 'pk_photo_state' in found, found
    _no_scan(found, 'photo_state', 'analysis_ledger')
    assert 'JIT' not in found, found
    summary = plan_of(
        months_world['conn'],
        text(summary_buckets_sql('vis')).bindparams(sum_project=owner.project, vis=[0]),
        project=owner.project,
    )
    assert 'Seq Scan on photo_state' not in summary, summary


def test_s8_a_page_of_a_partners_library_reads_the_taken_index_dated_then_undated(
    read_world,
) -> None:
    spec = query.ListSpec(LibraryFilterSpec(), 'taken', also=query.Also(SHARE_RULE))
    dated = plan_of(
        read_world['conn'],
        _page_statement(read_world, spec, 'v', None),
        project=read_world['owner'].project,
    )
    undated = plan_of(
        read_world['conn'],
        _page_statement(read_world, spec, 'n', None),
        project=read_world['owner'].project,
    )
    for found in (dated, undated):
        assert 'ix_photo_state_taken' in found, found
        _no_scan(found, 'photo_state')


def test_s9_is_this_photo_in_this_share_reads_primary_keys_and_the_image_index(read_world) -> None:
    owner: Library = read_world['owner']
    one = (
        read_world['conn']
        .execute(
            'SELECT p.image_id FROM photos p JOIN share_link_photos l ON l.photo_key = p.photo_key LIMIT 1'
        )
        .fetchone()[0]
    )
    refs = {
        'album': {'album': read_world['album']},
        'link': {'link': read_world['link_key']},
        'link_album': {'share': 1},
        'library': {},
    }
    for source, bound in refs.items():
        statement = share_reads.photo_in_share_stmt(source, SHARE_RULE).bindparams(
            p=owner.project, image_id=one, **bound
        )
        found = plan_of(read_world['conn'], statement, project=owner.project)
        assert 'uq_photos_image_id' in found, (source, found)
        _no_scan(found, 'photos', 'photo_state', 'membership_state', 'share_link_photos')


def test_s10_what_an_album_leaves_out_reads_the_albums_members_by_key(read_world) -> None:
    owner: Library = read_world['owner']
    statement = share_reads.not_shared_stmt(
        SHARE_RULE[0], 'TRUE', 'TRUE', ' AND '.join(SHARE_RULE)
    ).bindparams(p=owner.project, album=read_world['album'])
    found = plan_of(read_world['conn'], statement, project=owner.project)
    assert 'ix_membership_state_' in found or 'pk_membership_state' in found, found
    assert 'ix_photo_state_added' in found or 'pk_photo_state' in found, found
    _no_scan(found, 'membership_state', 'photo_state')


def test_s10_the_tiles_of_a_page_and_the_names_read_primary_keys(read_world) -> None:
    owner: Library = read_world['owner']
    keys = [
        r[0]
        for r in read_world['conn']
        .execute(
            'SELECT photo_key FROM photo_state WHERE project_id = %s LIMIT 50', (owner.project,)
        )
        .fetchall()
    ]
    found = plan_of(
        read_world['conn'],
        share_reads._TILES.bindparams(keys=keys, p=owner.project, share=1),
        project=owner.project,
    )
    assert 'ix_photo_state_added' in found or 'pk_photo_state' in found, found
    _no_scan(
        found, 'photo_state', 'photos', 'photo_places', 'share_contributions', 'library_videos'
    )
    users = [
        r[0] for r in read_world['conn'].execute('SELECT user_key FROM users LIMIT 20').fetchall()
    ]
    names = plan_of(read_world['conn'], directory.display_names_stmt(users))
    assert 'users_pkey' in names or 'pk_users' in names, names


def test_s19_a_persons_groups_their_members_and_their_memberships_read_indexes(world) -> None:
    """The members' policy (``_OF_GROUP_OWNER``) asks ``user_groups`` for the groups of the person; at the five
    thousand groups of one neighbour this fixture holds, the planner hashes them with one sequential scan of
    that small table; the fixture also holds one group for each of twenty thousand other people (as a server
    has), so the planner expects few groups per owner and reads an index led by the owner (``uq_user_groups_name``)."""
    owner = world['lib'].owner
    owned = plan_of(world['conn'], user_groups.owned_groups_stmt(owner), actor=owner)
    assert 'uq_user_groups_name' in owned, owned
    members = plan_of(world['conn'], user_groups.members_of_groups_stmt([1, 2, 3]), actor=owner)
    assert 'pk_user_group_members' in members, members
    belongs = plan_of(
        world['conn'], user_groups.groups_of_stmt(world['alice']), actor=world['alice']
    )
    assert 'ix_user_group_members_user' in belongs, belongs
    _no_scan(owned + members, 'user_groups')
    assert 'uq_user_groups_name' in members or 'ix_user_groups_owner' in members, members
    _no_scan(members + belongs, 'user_group_members')


def test_s19_the_people_directory_reads_by_key_and_public_id_and_stops_at_its_limit(world) -> None:
    """The name search reads the partial prefix index of the active people (PostgreSQL 18, "Operator Classes and
    Operator Families": a ``LIKE 'x%'`` prefix match on a non-C collation needs ``text_pattern_ops``)."""
    import uuid

    by_key = plan_of(
        world['conn'], people_directory.people_of_stmt([world['alice'], world['friend']])
    )
    assert 'users_pkey' in by_key or 'pk_users' in by_key, by_key
    by_id = plan_of(world['conn'], people_directory.active_by_public_id_stmt([uuid.uuid4()]))
    assert 'users_id_key' in by_id or 'uq_users_id' in by_id, by_id
    _no_scan(by_key + by_id, 'users')
    search = plan_of(world['conn'], people_directory.search_active_stmt('al', 20))
    assert 'op_people_by_name' in search, search
    body = explain(
        world['conn'], "SELECT op_people_by_name('al%%', 20)", {}, project=None, bodies=True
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
        found = plan_of(world['conn'], statement)
        assert found.startswith('Update on'), found
        assert index in found, found
    activity = plan_of(
        world['conn'],
        update(ShareActivity)
        .where(ShareActivity.author_user_key == world['alice'])
        .values(author_user_key=None),
    )
    assert 'ix_share_activity_author' in activity, activity


OUTBOX_SENT = 200_000
OUTBOX_PENDING = 400


def test_s18_the_due_rows_read_the_partial_index_and_the_person_by_key(world) -> None:
    """The outbox at the size of a server that has mailed for years (most rows sent), a few hundred pending."""
    conn = world['conn']
    conn.execute('SET session_replication_role = replica')
    conn.execute(
        'INSERT INTO notification_outbox (user_key, kind, payload, dedupe_key, send_after, sent_at) '
        "SELECT u.user_key, 'album_shared', '{}'::jsonb, 'sent-' || n, now() - interval '3 days', "
        "now() - interval '3 days' FROM generate_series(1, %s) n "
        'JOIN (SELECT user_key, row_number() OVER (ORDER BY user_key) - 1 AS at FROM users '
        'ORDER BY user_key LIMIT 1000) u ON u.at = n %% 1000',
        (OUTBOX_SENT,),
    )
    conn.execute(
        'INSERT INTO notification_outbox (user_key, kind, payload, dedupe_key, send_after) '
        "SELECT (SELECT min(user_key) FROM users), 'photos_added', '{}'::jsonb, 'due-' || n, "
        "now() - interval '1 minute' FROM generate_series(1, %s) n",
        (OUTBOX_PENDING,),
    )
    conn.execute('RESET session_replication_role')
    analyse(conn, 'notification_outbox')
    now = dt.datetime.now(dt.UTC)
    found = plan_of(world['conn'], notifications.due_rows_stmt(now, 200))
    assert 'ix_notification_outbox_due' in found, found
    _no_scan(found, 'notification_outbox', 'users')


def test_s20_the_unsubscribe_lookup_of_the_repository_reads_a_unique_index(world) -> None:
    found = plan_of(world['conn'], notifications.kind_by_hash_stmt(b'\x03' * 32))
    assert 'uq_notification_prefs_unsubscribe' in found, found
    _no_scan(found, 'notification_prefs')


# --- S15: a share's activity ------------------------------------------------------------------------------------
ACTIVITY_ROWS = 400


def test_s15_a_shares_activity_reads_its_index_and_its_photos_by_key(read_world) -> None:
    """A page of comments and likes (``ix_share_activity_share``, the photos tested by one ``EXISTS`` over the
    album's members and the primary key of ``photo_state``) and a page of added-photos lines (the primary key of
    ``share_contributions``), first page and a later one."""
    conn, owner = read_world['conn'], read_world['owner']
    conn.execute(
        'INSERT INTO share_activity (project_id, share_key, photo_key, kind, body) '
        'SELECT %s, %s, CASE WHEN mod(n, 2) = 0 THEN (SELECT min(photo_key) + mod(n, 900) FROM photos '
        "WHERE project_id = %s) END, 'comment', 'c' FROM generate_series(1, %s) n",
        (owner.project, owner.share, owner.project, ACTIVITY_ROWS),
    )
    other = album_share(conn, owner.project, entity(conn, owner.project))
    conn.execute('SET session_replication_role = replica')
    conn.execute(
        'INSERT INTO share_contributions (share_key, photo_key, project_id, guest_name) '
        "SELECT %s, photo_key, project_id, 'g' FROM photos WHERE project_id = %s "
        'ORDER BY photo_key LIMIT %s',
        (other, owner.project, ACTIVITY_ROWS * 5),
    )
    conn.execute(
        'INSERT INTO share_contributions (share_key, photo_key, project_id, guest_name) '
        "SELECT %s, photo_key, project_id, 'g' FROM photos WHERE project_id = %s "
        'ORDER BY photo_key DESC LIMIT %s ON CONFLICT DO NOTHING',
        (owner.share, owner.project, ACTIVITY_ROWS),
    )
    conn.execute('RESET session_replication_role')
    analyse(conn, 'share_activity', 'share_contributions')
    later = [__import__('datetime').datetime.now(__import__('datetime').UTC), 1, 10**9]
    for after in (None, later):
        for build in (share_activity.activity_stmt, share_activity.added_stmt):
            statement, params = build(SHARE_RULE, after)
            bound = statement.bindparams(
                p=owner.project, share=owner.share, album=read_world['album'], limit=51, **params
            )
            found = plan_of(read_world['conn'], bound, project=owner.project)
            if build is share_activity.activity_stmt:
                assert 'ix_share_activity_share' in found, found
                _no_scan(found, 'share_activity', 'photo_state', 'membership_state', 'photos')
            else:
                assert 'pk_share_contributions' in found, found
                _no_scan(found, 'share_contributions', 'photo_state', 'membership_state', 'photos')
            assert 'JIT' not in found, found


def test_s14_the_partner_statements_of_the_repository_read_the_library_and_partner_indexes(
    world,
) -> None:
    """A library's partners and one by its wire id (the owner's side, under the library's scope) and a
    person's partner shares (the partner's side, as the system, newest first by share key)."""
    import uuid

    lib: Library = world['lib']
    mine = plan_of(
        world['conn'],
        partner_shares.partners_of_library_stmt(lib.project, 100),
        project=lib.project,
    )
    assert 'uq_partner_shares_library' in mine, mine
    one = plan_of(
        world['conn'],
        partner_shares.partner_of_library_stmt(lib.project, uuid.uuid4()),
        project=lib.project,
    )
    assert 'uq_partner_shares_partner_id' in one, one
    of_person = plan_of(
        world['conn'], partner_shares.partners_of_person_stmt(world['friend'], after=None, limit=20)
    )
    assert 'ix_partner_shares_partner' in of_person, of_person
    paged = plan_of(
        world['conn'], partner_shares.partners_of_person_stmt(world['friend'], after=10, limit=20)
    )
    _no_scan(mine + one + of_person + paged, 'partner_shares', 'projects')
    assert 'JIT' not in mine + one + of_person + paged


# --- public links (lane L-SL): S11 to S13 and the statements around them ----------------------------------

ZIP_JOBS = 20_000
OTHER_JOBS = 50_000


LIBRARY_LINKS = 20_000
ALBUM_LINKS = 30


@pytest.fixture(scope='module')
def link_world(world):
    """The library under test holds the links of a household that shares a lot: 20,000 of chosen photos and 30 of
    one album, so the planner chooses by what the library holds and not by a one-row table."""
    conn, lib = world['conn'], world['lib']
    conn.execute('SET session_replication_role = replica')
    conn.execute(
        'INSERT INTO share_links (project_id, target, key_hash, expires_at, details, allow_download) '
        "SELECT %s, 'photos', sha256(convert_to('own' || n, 'UTF8')), now() + interval '7 days', 'keep', true "
        'FROM generate_series(1, %s) n',
        (lib.project, LIBRARY_LINKS),
    )
    conn.execute(
        'INSERT INTO share_links (project_id, share_key, target, key_hash, expires_at, details, allow_download) '
        "SELECT %s, %s, 'album', sha256(convert_to('alb' || n, 'UTF8')), now() + interval '7 days', 'keep', true "
        'FROM generate_series(1, %s) n',
        (lib.project, lib.share, ALBUM_LINKS),
    )
    conn.execute('RESET session_replication_role')
    analyse(conn, 'share_links')
    return world


def test_s11_s12_a_librarys_links_read_the_recent_index_and_an_albums_links_the_share_index(
    link_world,
) -> None:
    world = link_world
    lib: Library = world['lib']
    newest = plan_of(
        world['conn'],
        share_links.links_page_stmt(lib.project, share_key=None, after=None, limit=51),
        project=lib.project,
    )
    paged = plan_of(
        world['conn'],
        share_links.links_page_stmt(lib.project, share_key=None, after=10**9, limit=51),
        project=lib.project,
    )
    for found in (newest, paged):
        assert 'ix_share_links_recent' in found, found
        _no_scan(found, 'share_links')
    shared = plan_of(
        world['conn'],
        share_links.links_page_stmt(lib.project, share_key=lib.share, after=None, limit=51),
        project=lib.project,
    )
    assert 'ix_share_links_share' in shared, shared
    _no_scan(shared, 'share_links')


def test_a_link_by_its_wire_id_reads_a_unique_index(link_world) -> None:
    world = link_world
    lib: Library = world['lib']
    found = plan_of(
        world['conn'], share_links.link_by_id_stmt(lib.project, uuid.uuid4()), project=lib.project
    )
    assert 'uq_share_links_link_id' in found, found
    _no_scan(found, 'share_links')


def test_the_photos_a_page_of_links_serve_are_counted_by_the_link_and_photo_keys(
    read_world,
) -> None:
    owner: Library = read_world['owner']
    on_links = share_links.photo_counts_stmt(SHARE_RULE).bindparams(
        p=owner.project, links=[read_world['link_key']]
    )
    found = plan_of(read_world['conn'], on_links, project=owner.project)
    assert 'ix_share_link_photos_position' in found or 'pk_share_link_photos' in found, found
    assert 'pk_photo_state' in found or 'ix_photo_state_added' in found, found
    _no_scan(found, 'share_link_photos', 'photo_state')
    on_albums = share_links.album_counts_stmt(SHARE_RULE).bindparams(
        p=owner.project, shares=[owner.share], cap=10_001
    )
    found = plan_of(read_world['conn'], on_albums, project=owner.project)
    assert 'ix_membership_state_' in found or 'pk_membership_state' in found, found
    _no_scan(found, 'membership_state', 'photo_state')
    found = plan_of(
        read_world['conn'],
        share_links.still_shared_stmt(SHARE_RULE).bindparams(p=owner.project, keys=[1, 2, 3]),
        project=owner.project,
    )
    assert 'pk_photo_state' in found or 'ix_photo_state_added' in found, found
    _no_scan(found, 'photo_state')


@pytest.fixture(scope='module')
def jobs_world(world):
    conn, lib = world['conn'], world['lib']
    conn.execute('SET session_replication_role = replica')
    # each job finishes 20 seconds after it was made, a minute apart over two weeks: a finish time older than a
    # day is most of the table, as in a library (one finish time for all would make it look like none)
    conn.execute(
        'INSERT INTO jobs (project_id, kind, scope, queue, status, max_queue_wait, requested_by, '
        "created_at, finished_at) SELECT %s, 'share_zip', gen_random_uuid()::text, 'library', 'completed', "
        "interval '2 hours', 'api', now() - n * interval '1 minute', now() - n * interval '1 minute' "
        "+ interval '20 seconds' FROM generate_series(1, %s) n",
        (lib.project, ZIP_JOBS),
    )
    # one in a hundred of the other jobs is an export zip
    conn.execute(
        'INSERT INTO jobs (project_id, kind, scope, queue, status, max_queue_wait, requested_by, '
        "created_at, finished_at) SELECT %s, CASE WHEN n %% 100 = 0 THEN 'library_zip' ELSE 'library_places' END, "
        "'', 'library', 'completed', "
        "interval '2 hours', 'api', now() - n * interval '1 minute', now() - n * interval '1 minute' "
        "+ interval '20 seconds' FROM generate_series(1, %s) n",
        (lib.project, OTHER_JOBS),
    )
    conn.execute('RESET session_replication_role')
    analyse(conn, 'jobs')
    return world


def test_the_zips_a_link_made_today_are_counted_by_the_library_kind_and_time_index(
    jobs_world,
) -> None:
    lib: Library = jobs_world['lib']
    since = dt.datetime.now(dt.UTC)
    found = plan_of(
        jobs_world['conn'],
        share_links.zips_made_stmt(lib.project, uuid.uuid4(), since),
        project=lib.project,
    )
    assert 'ix_jobs_project_recent' in found, found
    _no_scan(found, 'jobs')


def test_s13_the_sessions_to_delete_read_the_expiry_index_and_the_revoked_ones_the_link_key(
    world,
) -> None:
    now = dt.datetime.now(dt.UTC)
    expired = plan_of(world['conn'], share_links.delete_expired_sessions_stmt(now, 500))
    assert 'ix_share_link_sessions_expires' in expired, expired
    _no_scan(expired, 'share_link_sessions')
    revoked = plan_of(world['conn'], share_links.delete_revoked_link_sessions_stmt(500))
    assert 'ix_share_link_sessions_link_key' in revoked, revoked
    _no_scan(revoked, 'share_link_sessions')


def test_opening_a_gate_session_and_touching_a_link_read_primary_keys(world) -> None:
    now = dt.datetime.now(dt.UTC)
    opened = plan_of(
        world['conn'],
        share_links.open_link_session_stmt(
            world['session'], token_hash=b'\x04' * 32, expires_at=now, now=now
        ),
    )
    assert 'pk_share_link_sessions' in opened, opened
    _no_scan(opened, 'share_link_sessions', 'share_links')
    touched = plan_of(
        world['conn'], share_links.touch_link_stmt(world['link'], now, dt.timedelta(minutes=1))
    )
    assert 'pk_share_links' in touched, touched
    _no_scan(touched, 'share_links')


def test_the_share_zip_files_of_a_library_read_the_library_kind_and_time_index(jobs_world) -> None:
    lib: Library = jobs_world['lib']
    now = dt.datetime.now(dt.UTC)
    for before in (now - dt.timedelta(hours=24), None):
        found = plan_of(
            jobs_world['conn'],
            share_links.share_zip_files_stmt(lib.project, before),
            project=lib.project,
        )
        assert 'ix_jobs_project_recent' in found, found
        _no_scan(found, 'jobs')


def test_the_export_zip_jobs_of_a_library_read_the_library_and_kind_index(jobs_world) -> None:
    lib: Library = jobs_world['lib']
    found = plan_of(
        jobs_world['conn'], library_zip.library_zip_jobs_stmt(lib.project), project=lib.project
    )
    assert 'ix_jobs_project_recent' in found, found
    _no_scan(found, 'jobs')


def test_s4_s5_the_album_share_of_an_album_and_its_grants_read_their_indexes(read_world) -> None:
    owner: Library = read_world['owner']
    by_album = plan_of(
        read_world['conn'],
        album_shares.share_of_album_stmt(owner.project, owner.album),
        project=owner.project,
    )
    assert 'uq_album_shares_album' in by_album or 'ix_album_shares_album_entity_key' in by_album, (
        by_album
    )
    grants = plan_of(
        read_world['conn'], album_shares.grants_of_share_stmt(owner.share), project=owner.project
    )
    assert 'ix_share_grants_share' in grants or 'uq_share_grants_' in grants, grants
    _no_scan(by_album + grants, 'album_shares', 'share_grants', 'user_groups')


def test_s4_the_photos_a_person_may_take_out_of_an_album_read_primary_keys_and_the_image_index(
    read_world,
) -> None:
    import uuid

    owner: Library = read_world['owner']
    ids = [
        r[0]
        for r in read_world['conn']
        .execute(
            'SELECT p.image_id FROM photos p JOIN membership_state m ON m.subject_key = p.photo_key '
            'WHERE m.entity_key = %s LIMIT 200',
            (read_world['album'],),
        )
        .fetchall()
    ]
    for only_mine in (False, True):
        bound = {
            'p': owner.project,
            'album': read_world['album'],
            'ids': [uuid.UUID(str(i)) for i in ids],
        }
        if only_mine:
            bound.update(share=owner.share, user=owner.owner)
        statement = album_shares.removable_stmt(SHARE_RULE, only_mine=only_mine).bindparams(**bound)
        found = plan_of(read_world['conn'], statement, project=owner.project)
        assert 'uq_photos_image_id' in found, (only_mine, found)
        _no_scan(found, 'photos', 'photo_state', 'membership_state', 'share_contributions')


GUEST_PHOTOS = 2_000
"""The most a link takes (``LINK_UPLOAD_FILES_MAX``, enforced by the counted update of S16): a link of more
photos cannot exist, and beside the table's 20,000 other rows a bigger one made the planner walk ``photo_key``."""
MEMBER_CONTRIBUTIONS = 10_000
"""What the library's own members added to its shared albums (no link): beside the link's 2,000 rows the
library's project holds far more rows than the link, as a household's does, so the project index is no
near tie with the link index."""
LIBRARY_PHOTOS = 30_000


@pytest.fixture(scope='module')
def upload_world(world):
    """A link whose guests added the 2,000 photos a link takes, among the contributions of a household's members and other albums."""
    conn, lib = world['conn'], world['lib']
    conn.execute('SET session_replication_role = replica')
    conn.execute(
        'INSERT INTO share_contributions (share_key, photo_key, project_id, link_key, guest_name) '
        "SELECT %s, 900000000 + n, %s, %s, 'guest' || mod(n, 5) FROM generate_series(1, %s) n",
        (lib.share, lib.project, world['link'], GUEST_PHOTOS),
    )
    conn.execute(
        'INSERT INTO share_contributions (share_key, photo_key, project_id) '
        'SELECT %s, 800000000 + n, %s FROM generate_series(1, %s) n',
        (lib.share, lib.project, MEMBER_CONTRIBUTIONS),
    )
    conn.execute('RESET session_replication_role')
    photos = bulk_photos(conn, lib.project, LIBRARY_PHOTOS)
    conn.execute(
        'INSERT INTO photo_state (photo_key, project_id, taken_local, revision, updated_at) '
        "SELECT photo_key, project_id, now() - mod(photo_key, 8000) * interval '1 hour', 1, now() "
        'FROM photos WHERE photo_key = ANY(%s)',
        (photos,),
    )
    world['photos'] = photos[:3]
    analyse(conn, 'share_contributions', 'photo_state')
    return world


def test_s16_the_guests_of_a_link_and_its_photos_read_the_link_index(upload_world) -> None:
    lib: Library = upload_world['lib']
    key = upload_world['link']
    guests = plan_of(
        upload_world['conn'],
        share_uploads.guests_of_link_stmt(lib.project, key, 100),
        project=lib.project,
    )
    assert 'ix_share_contributions_link' in guests, guests
    _no_scan(guests, 'share_contributions')
    page = plan_of(
        upload_world['conn'],
        share_uploads.photo_keys_of_link_stmt(lib.project, key, 0, 2000),
        project=lib.project,
    )
    assert 'ix_share_contributions_link' in page, page
    _no_scan(page, 'share_contributions')


def test_the_counted_update_of_a_links_uploads_and_its_reads_use_the_primary_key(
    upload_world,
) -> None:
    lib: Library = upload_world['lib']
    key = upload_world['link']
    for statement in (
        share_uploads.reserve_stmt(lib.project, key, 3, 300),
        share_uploads.refund_stmt(lib.project, key, 3, 300),
        share_uploads.counters_stmt(lib.project, key),
        share_uploads.album_of_link_stmt(lib.project, key),
    ):
        found = plan_of(upload_world['conn'], statement, project=lib.project)
        # one row by its key: the primary key, or ``ix_share_links_recent`` whose (project_id, link_key)
        # equals both bound values
        assert any(
            n in found for n in ('pk_share_links', 'share_links_pkey', 'ix_share_links_recent')
        ), found
        _no_scan(found, 'share_links', 'album_shares')


def test_the_photos_that_pass_the_share_rule_are_read_by_the_primary_key_of_photo_state(
    upload_world,
) -> None:
    lib: Library = upload_world['lib']
    statement = share_uploads.passing_stmt(SHARE_RULE).bindparams(
        p=lib.project, keys=upload_world['photos']
    )
    found = plan_of(upload_world['conn'], statement, project=lib.project)
    # a row by its key: the primary key, or ``ix_photo_state_added`` whose (project_id, photo_key) equals
    # both bound values; never the timeline index, which would skip across the photos' dates
    assert any(
        n in found for n in ('pk_photo_state', 'photo_state_pkey', 'ix_photo_state_added')
    ), found
    assert 'ix_photo_state_taken' not in found, found
    _no_scan(found, 'photo_state')


def test_s8_the_months_function_reads_the_summary_and_the_rule_only(
    months_world, bound_async_engine
) -> None:
    """``share_reads.months`` as the application runs it (a real session in ``project_tx``): the summary buckets
    and the left-out count, two statements, neither reading ``photo_state`` in full."""
    owner: Library = months_world['owner']
    scope = LibraryScope(project_id=owner.project, location_policy='store')
    found, plans = run_real(
        months_world['conn'],
        owner.project,
        lambda s: share_reads.months(s, owner.project, scope, SHARE_RULE, {}),
    )
    assert found
    assert len(plans) == 2
    for plan in plans:
        assert_plan(
            plan,
            never_scanned=(
                'photo_state',
                'analysis_ledger',
            ),
        )
