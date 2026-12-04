"""Revision 0038_sharing on a real PostgreSQL (pending the wave run): checks, keys, cascades, row security, limits.

Rows are written as the superuser; row security is proved as the application role (``_app_plan.as_app`` binds the
scope through ``op_bind_scope``), because the owner and the superuser bypass it. PostgreSQL 18:
https://www.postgresql.org/docs/18/ddl-rowsecurity.html, https://www.postgresql.org/docs/18/sql-createpolicy.html.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _accounts_rows import person
from _app_plan import as_app
from _sharing_rows import (
    bulk_photos,
    entity,
    exit_row,
    grant,
    group,
    group_member,
    library,
    link,
    link_session,
    partner,
)
from _storage_seed import photo
from alembic import command
from psycopg import errors

from scripts.db import migrate


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

PREVIOUS_HEAD = '0037b_library_video_cutover'
SHARING = '0038_sharing'
HEAD = '0050_ingest_source_errors_index'
TABLES = (
    'user_groups', 'user_group_members', 'album_shares', 'share_grants', 'share_grant_exits',
    'share_links', 'share_link_photos', 'share_link_sessions', 'share_activity',
    'share_contributions', 'partner_shares', 'person_links', 'person_share_optouts',
    'notification_outbox', 'notification_prefs',
)  # fmt: skip
USER_TABLES = ('user_groups', 'user_group_members', 'notification_outbox', 'notification_prefs')
_KEY = "sha256(convert_to(gen_random_uuid()::text, 'UTF8'))"


@pytest.fixture(scope='module')
def super_conn(pg: PgDatabase):
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        yield conn


def _refused(conn: Any, statement: str, params: tuple[Any, ...], name: str) -> None:
    with pytest.raises(errors.CheckViolation, match=name):
        conn.execute(statement, params)


def test_every_table_forces_row_level_security_and_the_application_role_has_data_rights_only(
    pg, super_conn
) -> None:
    rows = super_conn.execute(
        'SELECT relname FROM pg_class WHERE relname = ANY(%s) AND relkind = %s '
        'AND relrowsecurity AND relforcerowsecurity',
        (list(TABLES), 'r'),
    ).fetchall()
    assert sorted(r[0] for r in rows) == sorted(TABLES)
    for table in TABLES:
        for right, expected in (('SELECT', True), ('DELETE', True), ('TRUNCATE', False)):
            assert super_conn.execute(
                'SELECT has_table_privilege(%s, %s, %s)', (pg.settings.app_user, table, right)
            ).fetchone() == (expected,), (table, right)


# --- the checks: each refuses its bad value ------------------------------------------------------------


def test_a_link_with_both_a_key_and_a_slug_or_with_neither_is_refused(super_conn) -> None:
    lib = library(super_conn, 'chk-key')
    insert = (
        'INSERT INTO share_links (project_id, target, key_hash, slug, password_hash, expires_at, details, '
        "allow_download) VALUES (%s, 'photos', %s, %s, 'h', now(), 'keep', true)"
    )
    key = bytes(32)
    _refused(super_conn, insert, (lib.project, key, 'both-given'), 'ck_share_links_key_or_slug')
    _refused(super_conn, insert, (lib.project, None, None), 'ck_share_links_key_or_slug')


def test_a_slug_needs_a_password_and_a_well_formed_name(super_conn) -> None:
    lib = library(super_conn, 'chk-slug')
    insert = (
        'INSERT INTO share_links (project_id, target, slug, password_hash, expires_at, details, '
        "allow_download) VALUES (%s, 'photos', %s, %s, now(), 'keep', true)"
    )
    _refused(
        super_conn, insert, (lib.project, 'holiday-2026', None), 'ck_share_links_slug_has_password'
    )
    for bad in (
        'short',
        'Has-Capital',
        '-leading-dash',
        'trailing-dash-',
        'has space here',
        'a' * 65,
    ):
        _refused(super_conn, insert, (lib.project, bad, 'h'), 'ck_share_links_slug_pattern')
    super_conn.execute(insert, (lib.project, 'holiday-2026', 'h'))


def test_an_upload_flag_on_a_photos_link_and_a_target_without_its_share_are_refused(
    super_conn,
) -> None:
    lib = library(super_conn, 'chk-upload')
    insert = (
        'INSERT INTO share_links (project_id, share_key, target, key_hash, expires_at, details, '
        f'allow_download, allow_upload) VALUES (%s, %s, %s, {_KEY}, now(), %s, true, %s)'
    )
    _refused(
        super_conn,
        insert,
        (lib.project, None, 'photos', 'keep', True),
        'ck_share_links_upload_album_only',
    )
    _refused(
        super_conn,
        insert,
        (lib.project, lib.share, 'photos', 'keep', False),
        'ck_share_links_album_has_share',
    )
    _refused(
        super_conn,
        insert,
        (lib.project, None, 'album', 'keep', False),
        'ck_share_links_album_has_share',
    )
    _refused(
        super_conn, insert, (lib.project, None, 'folder', 'keep', False), 'ck_share_links_target'
    )
    _refused(
        super_conn,
        insert,
        (lib.project, None, 'photos', 'everything', False),
        'ck_share_links_details',
    )
    super_conn.execute(insert, (lib.project, lib.share, 'album', 'keep', True))


def test_the_upload_limits_of_a_link_stay_inside_their_bounds(super_conn) -> None:
    lib = library(super_conn, 'chk-limits')
    insert = (
        'INSERT INTO share_links (project_id, target, key_hash, expires_at, details, allow_download, '
        f'upload_max_files, upload_max_bytes) VALUES (%s, %s, {_KEY}, now(), %s, true, %s, %s)'
    )
    for files, size in ((-1, 0), (2_001, 0), (0, -1), (0, 20 * 1024**3 + 1)):
        _refused(
            super_conn,
            insert,
            (lib.project, 'photos', 'keep', files, size),
            'ck_share_links_upload_limits',
        )
    super_conn.execute(insert, (lib.project, 'photos', 'keep', 2_000, 20 * 1024**3))


def test_a_grant_has_exactly_one_grantee_a_known_role_and_one_row_per_grantee(super_conn) -> None:
    lib = library(super_conn, 'chk-grant')
    alice, bob = person(super_conn), person(super_conn)
    team = group(super_conn, lib.owner)
    insert = (
        'INSERT INTO share_grants (project_id, share_key, grantee_user_key, grantee_group_key, role) '
        'VALUES (%s, %s, %s, %s, %s)'
    )
    _refused(
        super_conn,
        insert,
        (lib.project, lib.share, alice, team, 'viewer'),
        'ck_share_grants_one_grantee',
    )
    _refused(
        super_conn,
        insert,
        (lib.project, lib.share, None, None, 'viewer'),
        'ck_share_grants_one_grantee',
    )
    _refused(
        super_conn, insert, (lib.project, lib.share, alice, None, 'owner'), 'ck_share_grants_role'
    )
    grant(super_conn, lib, user=alice)
    grant(super_conn, lib, user=bob, role='editor')
    grant(super_conn, lib, group_key=team, role='contributor')
    with pytest.raises(errors.UniqueViolation, match='uq_share_grants_user'):
        grant(super_conn, lib, user=alice, role='editor')
    with pytest.raises(errors.UniqueViolation, match='uq_share_grants_group'):
        grant(super_conn, lib, group_key=team)


def test_a_like_has_no_body_a_comment_has_one_to_two_thousand_characters_and_a_like_is_once(
    super_conn,
) -> None:
    lib = library(super_conn, 'chk-activity')
    alice = person(super_conn)
    key = photo(super_conn, lib.project, f'act-{uuid.uuid4().hex[:6]}')
    insert = (
        'INSERT INTO share_activity (project_id, share_key, photo_key, kind, author_user_key, body) '
        'VALUES (%s, %s, %s, %s, %s, %s)'
    )
    row = (lib.project, lib.share, key)
    _refused(super_conn, insert, (*row, 'like', alice, 'nice'), 'ck_share_activity_body')
    _refused(super_conn, insert, (*row, 'comment', alice, None), 'ck_share_activity_body')
    _refused(super_conn, insert, (*row, 'comment', alice, ''), 'ck_share_activity_body')
    _refused(super_conn, insert, (*row, 'comment', alice, 'x' * 2_001), 'ck_share_activity_body')
    _refused(super_conn, insert, (*row, 'share', alice, 'a body'), 'ck_share_activity_(kind|body)')
    super_conn.execute(insert, (*row, 'comment', alice, 'x' * 2_000))
    super_conn.execute(insert, (*row, 'comment', alice, 'a second comment is fine'))
    super_conn.execute(insert, (*row, 'like', alice, None))
    with pytest.raises(errors.UniqueViolation, match='uq_share_activity_like'):
        super_conn.execute(insert, (*row, 'like', alice, None))
    super_conn.execute(insert, (lib.project, lib.share, None, 'like', alice, None))
    with pytest.raises(errors.UniqueViolation, match='uq_share_activity_like'):
        super_conn.execute(insert, (lib.project, lib.share, None, 'like', alice, None))


@pytest.mark.parametrize(
    ('statement', 'params', 'name'),
    [
        (
            'INSERT INTO user_groups (owner_user_key, name) VALUES (%s, %s)',
            ('',),
            'ck_user_groups_name_len',
        ),
        (
            'INSERT INTO user_groups (owner_user_key, name) VALUES (%s, %s)',
            ('x' * 81,),
            'ck_user_groups_name_len',
        ),
    ],
)
def test_a_group_name_is_one_to_eighty_characters(super_conn, statement, params, name) -> None:
    owner = person(super_conn)
    _refused(super_conn, statement, (owner, *params), name)


def test_a_group_name_is_unique_among_the_owner_s_groups_whatever_its_case(super_conn) -> None:
    owner, other = person(super_conn), person(super_conn)
    group(super_conn, owner, 'Family')
    with pytest.raises(errors.UniqueViolation, match='uq_user_groups_name'):
        group(super_conn, owner, 'FAMILY')
    group(super_conn, other, 'family')


def test_a_partner_share_is_between_two_people_one_per_library_and_partner(super_conn) -> None:
    lib = library(super_conn, 'chk-partner')
    other = person(super_conn)
    insert = (
        'INSERT INTO partner_shares (project_id, owner_user_key, partner_user_key, details, allow_download) '
        "VALUES (%s, %s, %s, 'keep', true)"
    )
    _refused(
        super_conn, insert, (lib.project, lib.owner, lib.owner), 'ck_partner_shares_two_people'
    )
    partner(super_conn, lib, other)
    with pytest.raises(errors.UniqueViolation, match='uq_partner_shares_library'):
        partner(super_conn, lib, other)


def test_a_person_link_state_and_an_outbox_kind_are_closed_lists(super_conn) -> None:
    lib = library(super_conn, 'chk-lists')
    person_key = entity(super_conn, lib.project, 'person')
    _refused(
        super_conn,
        'INSERT INTO person_links (project_id, person_entity_key, other_project_id, other_person_entity_id, '
        'state) VALUES (%s, %s, gen_random_uuid(), gen_random_uuid(), %s)',
        (lib.project, person_key, 'maybe'),
        'ck_person_links_state',
    )
    outbox = 'INSERT INTO notification_outbox (user_key, kind, dedupe_key) VALUES (%s, %s, %s)'
    _refused(
        super_conn,
        outbox,
        (lib.owner, 'newsletter', uuid.uuid4().hex),
        'ck_notification_outbox_kind',
    )
    dedupe = uuid.uuid4().hex
    super_conn.execute(outbox, (lib.owner, 'account_link', dedupe))
    with pytest.raises(errors.UniqueViolation, match='uq_notification_outbox_dedupe'):
        super_conn.execute(outbox, (lib.owner, 'album_shared', dedupe))
    prefs = (
        f'INSERT INTO notification_prefs (user_key, kind, unsubscribe_hash) VALUES (%s, %s, {_KEY})'
    )
    _refused(super_conn, prefs, (lib.owner, 'account_link'), 'ck_notification_prefs_kind')
    super_conn.execute(prefs, (lib.owner, 'album_shared'))


# --- the limits a check cannot count -----------------------------------------------------------------------


def test_a_group_holds_at_most_two_hundred_people(super_conn) -> None:
    owner = person(super_conn)
    team = group(super_conn, owner)
    members = [
        r[0]
        for r in super_conn.execute(
            "INSERT INTO users (role, state) SELECT 'user', 'active' FROM generate_series(1, 201) "
            'RETURNING user_key'
        ).fetchall()
    ]
    for user in members[:200]:
        group_member(super_conn, team, user)
    with pytest.raises(errors.CheckViolation, match='group_full'):
        group_member(super_conn, team, members[200])
    other = group(super_conn, owner)
    group_member(super_conn, other, members[200])


def test_a_photos_link_holds_at_most_two_thousand_photos(super_conn) -> None:
    lib = library(super_conn, 'limit-link')
    link_key = link(super_conn, lib)
    keys = bulk_photos(super_conn, lib.project, 2_001)
    super_conn.execute(
        'INSERT INTO share_link_photos (link_key, photo_key, project_id, position) '
        'SELECT %s, k, %s, n FROM unnest(%s::bigint[]) WITH ORDINALITY AS t(k, n) WHERE n <= 2000',
        (link_key, lib.project, keys),
    )
    with pytest.raises(errors.CheckViolation, match='link_full'):
        super_conn.execute(
            'INSERT INTO share_link_photos (link_key, photo_key, project_id, position) VALUES (%s, %s, %s, 2000)',
            (link_key, keys[2_000], lib.project),
        )


# --- what an erased photo or album takes with it -------------------------------------------------------------


def _count(conn: Any, table: str, where: str, *params: Any) -> int:
    return conn.execute(f'SELECT count(*) FROM {table} WHERE {where}', params).fetchone()[0]  # nosec B608


def test_erasing_a_photo_removes_its_link_activity_and_contribution_rows_only(super_conn) -> None:
    lib = library(super_conn, 'erase-photo')
    alice = person(super_conn)
    gone = photo(super_conn, lib.project, f'gone-{uuid.uuid4().hex[:6]}')
    kept = photo(super_conn, lib.project, f'kept-{uuid.uuid4().hex[:6]}')
    link_key = link(super_conn, lib)
    for key in (gone, kept):
        super_conn.execute(
            'INSERT INTO share_link_photos (link_key, photo_key, project_id, position) VALUES (%s, %s, %s, 0)',
            (link_key, key, lib.project),
        )
        super_conn.execute(
            'INSERT INTO share_activity (project_id, share_key, photo_key, kind, author_user_key, body) '
            "VALUES (%s, %s, %s, 'comment', %s, 'hello')",
            (lib.project, lib.share, key, alice),
        )
        super_conn.execute(
            'INSERT INTO share_contributions (share_key, photo_key, project_id, contributor_user_key) '
            'VALUES (%s, %s, %s, %s)',
            (lib.share, key, lib.project, alice),
        )
    super_conn.execute('DELETE FROM photos WHERE photo_key = %s', (gone,))
    for table in ('share_link_photos', 'share_activity', 'share_contributions'):
        assert _count(super_conn, table, 'photo_key = %s', gone) == 0, table
        assert _count(super_conn, table, 'photo_key = %s', kept) == 1, table
    assert _count(super_conn, 'share_links', 'link_key = %s', link_key) == 1
    assert _count(super_conn, 'album_shares', 'share_key = %s', lib.share) == 1


def test_erasing_an_album_removes_its_share_grants_links_sessions_and_activity(super_conn) -> None:
    lib = library(super_conn, 'erase-album')
    alice = person(super_conn)
    grant(super_conn, lib, user=alice)
    exit_row(super_conn, lib, alice)
    link_key = link(super_conn, lib, target='album')
    link_session(super_conn, lib, link_key)
    super_conn.execute(
        'INSERT INTO share_activity (project_id, share_key, kind, author_user_key) '
        "VALUES (%s, %s, 'like', %s)",
        (lib.project, lib.share, alice),
    )
    super_conn.execute('DELETE FROM entities WHERE entity_key = %s', (lib.album,))
    for table in (
        'album_shares',
        'share_grants',
        'share_grant_exits',
        'share_links',
        'share_activity',
    ):
        assert _count(super_conn, table, 'project_id = %s', lib.project) == 0, table
    assert _count(super_conn, 'share_link_sessions', 'link_key = %s', link_key) == 0


def test_erasing_a_person_of_the_library_removes_its_links_and_opt_out(super_conn) -> None:
    lib = library(super_conn, 'erase-person')
    person_key = entity(super_conn, lib.project, 'person')
    super_conn.execute(
        'INSERT INTO person_links (project_id, person_entity_key, other_project_id, other_person_entity_id, '
        "state) VALUES (%s, %s, gen_random_uuid(), gen_random_uuid(), 'proposed')",
        (lib.project, person_key),
    )
    super_conn.execute(
        'INSERT INTO person_share_optouts (project_id, person_entity_key) VALUES (%s, %s)',
        (lib.project, person_key),
    )
    super_conn.execute('DELETE FROM entities WHERE entity_key = %s', (person_key,))
    assert _count(super_conn, 'person_links', 'project_id = %s', lib.project) == 0
    assert _count(super_conn, 'person_share_optouts', 'project_id = %s', lib.project) == 0


# --- the person who leaves --------------------------------------------------------------------------------------


def test_a_person_who_becomes_a_tombstone_loses_what_they_held_and_their_comments_lose_the_author(
    super_conn,
) -> None:
    lib = library(super_conn, 'tombstone')
    leaver, other = person(super_conn), person(super_conn)
    mine = group(super_conn, leaver)
    theirs = group(super_conn, other)
    group_member(super_conn, theirs, leaver)
    grant(super_conn, lib, user=leaver)
    grant(super_conn, lib, group_key=mine)
    kept_grant = grant(super_conn, lib, user=other)
    exit_row(super_conn, lib, leaver)
    partner(super_conn, lib, leaver)
    super_conn.execute(
        'INSERT INTO notification_outbox (user_key, kind, dedupe_key) VALUES (%s, %s, %s)',
        (leaver, 'album_shared', uuid.uuid4().hex),
    )
    super_conn.execute(
        'INSERT INTO notification_prefs (user_key, kind, unsubscribe_hash) '
        f"VALUES (%s, 'album_shared', {_KEY})",
        (leaver,),
    )
    super_conn.execute(
        'INSERT INTO share_activity (project_id, share_key, kind, author_user_key, body) '
        "VALUES (%s, %s, 'comment', %s, 'bye')",
        (lib.project, lib.share, leaver),
    )
    super_conn.execute(
        "UPDATE users SET state = 'deleted', deleted_at = now(), email = NULL WHERE user_key = %s",
        (leaver,),
    )
    for table, column in (
        ('user_groups', 'owner_user_key'), ('user_group_members', 'user_key'),
        ('share_grants', 'grantee_user_key'), ('share_grant_exits', 'user_key'),
        ('partner_shares', 'partner_user_key'), ('notification_outbox', 'user_key'),
        ('notification_prefs', 'user_key'),
    ):  # fmt: skip
        assert _count(super_conn, table, f'{column} = %s', leaver) == 0, table
    assert _count(super_conn, 'share_grants', 'grantee_group_key = %s', mine) == 0
    assert _count(super_conn, 'share_grants', 'grant_key = %s', kept_grant) == 1
    assert _count(super_conn, 'user_groups', 'group_key = %s', theirs) == 1
    assert super_conn.execute(
        'SELECT author_user_key, body FROM share_activity WHERE share_key = %s', (lib.share,)
    ).fetchall() == [(None, 'bye')]


def test_a_person_who_only_changes_state_keeps_their_rows(super_conn) -> None:
    lib = library(super_conn, 'keeps')
    alice = person(super_conn)
    grant(super_conn, lib, user=alice)
    super_conn.execute("UPDATE users SET state = 'disabled' WHERE user_key = %s", (alice,))
    assert _count(super_conn, 'share_grants', 'grantee_user_key = %s', alice) == 1


# --- row security, as the application role ---------------------------------------------------------------------


def test_another_library_s_share_rows_are_invisible_and_unwritable(super_conn) -> None:
    mine, theirs = library(super_conn, 'rls-a'), library(super_conn, 'rls-b')
    alice = person(super_conn)
    grant(super_conn, theirs, user=alice)
    link(super_conn, theirs)
    partner(super_conn, theirs, alice)
    with as_app(super_conn, mine.project, actor=mine.owner) as app:
        for table in (
            'album_shares', 'share_grants', 'share_links', 'partner_shares',
        ):  # fmt: skip
            seen = {r[0] for r in app.execute(f'SELECT project_id FROM {table}').fetchall()}  # nosec B608
            assert seen <= {mine.project}, table
        assert app.execute(
            'SELECT count(*) FROM share_grants WHERE share_key = %s', (theirs.share,)
        ).fetchone() == (0,)
    with (
        as_app(super_conn, mine.project, actor=mine.owner) as app,
        pytest.raises(errors.InsufficientPrivilege),
    ):
        app.execute(
            "INSERT INTO share_grants (project_id, share_key, grantee_user_key, role) VALUES (%s, %s, %s, 'viewer')",
            (theirs.project, theirs.share, person(super_conn)),
        )


def test_a_library_s_owner_writes_its_share_rows_as_the_application_role(super_conn) -> None:
    lib = library(super_conn, 'rls-own')
    with as_app(super_conn, lib.project, actor=lib.owner) as app:
        app.execute(
            'INSERT INTO share_links (project_id, target, key_hash, expires_at, details, allow_download) '
            f"VALUES (%s, 'photos', {_KEY}, now(), 'keep', true)",
            (lib.project,),
        )
        assert app.execute('SELECT count(*) FROM share_links').fetchone() == (1,)


def test_a_person_sees_their_own_groups_and_nobody_else_s(super_conn) -> None:
    alice, bob = person(super_conn), person(super_conn)
    mine, theirs = group(super_conn, alice), group(super_conn, bob)
    for who, seen, hidden in ((alice, mine, theirs), (bob, theirs, mine)):
        lib = library(super_conn, 'rls-groups', owner=who)
        with as_app(super_conn, lib.project, actor=who) as app:
            keys = {r[0] for r in app.execute('SELECT group_key FROM user_groups').fetchall()}
        assert seen in keys
        assert hidden not in keys


def test_nobody_puts_themselves_into_another_person_s_group_but_the_owner_adds_people(
    super_conn,
) -> None:
    owner, intruder, friend = person(super_conn), person(super_conn), person(super_conn)
    team = group(super_conn, owner)
    statement = 'INSERT INTO user_group_members (group_key, user_key) VALUES (%s, %s)'
    lib = library(super_conn, 'rls-members-intruder', owner=intruder)
    with (
        as_app(super_conn, lib.project, actor=intruder) as app,
        pytest.raises(errors.InsufficientPrivilege),
    ):
        app.execute(statement, (team, intruder))
    lib = library(super_conn, 'rls-members-owner', owner=owner)
    with as_app(super_conn, lib.project, actor=owner) as app:
        app.execute(statement, (team, friend))
        assert app.execute(
            'SELECT count(*) FROM user_group_members WHERE group_key = %s', (team,)
        ).fetchone() == (1,)
    assert _count(super_conn, 'user_group_members', 'user_key = %s', intruder) == 0


def test_an_outbox_row_for_another_person_can_be_written_and_not_read_back_by_its_writer(
    pg, super_conn
) -> None:
    lib = library(super_conn, 'rls-outbox')
    recipient = person(super_conn)
    with psycopg.connect(pg.conninfo('app')) as app:
        app.execute(
            'SELECT op_bind_scope(%s, %s, %s, %s)', ('project', lib.project, 'user', lib.owner)
        )
        app.execute(
            'INSERT INTO notification_outbox (user_key, kind, dedupe_key) VALUES (%s, %s, %s)',
            (recipient, 'album_shared', uuid.uuid4().hex),
        )
        assert app.execute('SELECT count(*) FROM notification_outbox').fetchone() == (0,)
        app.execute(
            'INSERT INTO notification_outbox (user_key, kind, dedupe_key) VALUES (%s, %s, %s)',
            (lib.owner, 'photos_added', uuid.uuid4().hex),
        )
        assert app.execute('SELECT count(*) FROM notification_outbox').fetchone() == (1,)
        app.commit()
    assert _count(super_conn, 'notification_outbox', 'user_key = %s', recipient) == 1


# --- the upgrade and the way back -----------------------------------------------------------------------------


def _step(pg: PgDatabase, revision: str) -> None:
    engine = pg.engine('owner')
    with engine.connect() as conn:
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        command.downgrade(cfg, revision)
        conn.commit()
    engine.dispose()


def test_the_revision_downgrades_and_upgrades_again_on_an_empty_database(pg, super_conn) -> None:
    """The way back drops the fifteen tables and the functions, restores the four-argument binding and the old
    audit list; the way forward makes them again. The revision 0039 after it steps back first."""
    probe = (
        "SELECT to_regclass('album_shares') IS NULL, to_regproc('op_share_role') IS NULL, "
        "(SELECT count(*) FROM pg_proc WHERE proname = 'op_bind_scope' AND pronargs = 4)"
    )
    try:
        _step(pg, PREVIOUS_HEAD)
        assert migrate.current(pg.settings) == PREVIOUS_HEAD
        assert super_conn.execute(probe).fetchone() == (True, True, 1)
        assert (
            super_conn.execute(
                "SELECT pg_get_constraintdef(oid) FROM pg_constraint WHERE conname = 'ck_audit_events_kind'"
            )
            .fetchone()[0]
            .count('share_')
            == 0
        )
    finally:
        migrate.upgrade(pg.settings, super_user=pg.server.super_user)
    assert migrate.current(pg.settings) == HEAD
    assert super_conn.execute(probe).fetchone() == (False, False, 0)
    assert (
        super_conn.execute(
            "SELECT pg_get_constraintdef(oid) FROM pg_constraint WHERE conname = 'ck_audit_events_kind'"
        )
        .fetchone()[0]
        .count('share_')
        >= 9
    )
    assert super_conn.execute(
        'SELECT relrowsecurity FROM pg_class WHERE relname = %s', ('share_links',)
    ).fetchone() == (True,)
