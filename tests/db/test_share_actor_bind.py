"""The share actor of ``op_bind_scope`` and the role rule ``op_share_role`` on a real PostgreSQL (pending the wave run).

Chapter 15 INTERFACE section 4: ``op_bind_scope(scope, project, 'share', user, share_ref)`` binds an album, link or
partner share only while it is live, and raises ``share_not_live`` (SQLSTATE 42501) for everything else, so a request
maps it to the one 404. Chapter 13's rules for the actors ``user`` and ``system`` are in ``test_bind_scope.py`` and
stay green. Each case runs as the application role. PostgreSQL 18:
https://www.postgresql.org/docs/18/sql-createfunction.html#SQL-CREATEFUNCTION-SECURITY.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _accounts_rows import person
from _sharing_rows import (
    Library,
    exit_row,
    grant,
    group,
    group_member,
    library,
    link,
    link_session,
    partner,
)
from psycopg import errors

from src.config.database import VECTOR_USER


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

_BIND = 'SELECT op_bind_scope(%s, %s, %s, %s, %s)'
_SETTINGS = (
    "SELECT current_setting('op.scope', true), current_setting('op.actor_kind', true), "
    "current_setting('op.user_key', true), current_setting('op.share_ref', true)"
)
_ROLE = 'SELECT op_share_role(%s, %s)'


@pytest.fixture(scope='module')
def super_conn(pg: PgDatabase):
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        yield conn


def _bind(pg: PgDatabase, project: Any, user: int | None, ref: str | None) -> list[Any]:
    """Bind as the application role; the four settings after, or the refusal's message raised."""
    with psycopg.connect(pg.conninfo('app')) as conn:
        conn.execute(_BIND, ('project', project, 'share', user, ref))
        return list(conn.execute(_SETTINGS).fetchone() or ())


def _refused(pg: PgDatabase, project: Any, user: int | None, ref: str | None) -> None:
    with pytest.raises(errors.InsufficientPrivilege, match='share_not_live') as caught:
        _bind(pg, project, user, ref)
    assert caught.value.sqlstate == '42501'


def _set_state(conn: Any, user: int, state: str) -> None:
    conn.execute('UPDATE users SET state = %s WHERE user_key = %s', (state, user))


def _role(conn: Any, lib: Library, user: int) -> str | None:
    return conn.execute(_ROLE, (lib.share, user)).fetchone()[0]


# --- album:<share_key> -----------------------------------------------------------------------------------------


def test_an_album_share_binds_a_person_with_a_direct_grant_and_sets_the_four_settings(
    pg, super_conn
) -> None:
    lib = library(super_conn, 'bind-album')
    alice = person(super_conn)
    grant(super_conn, lib, user=alice)
    ref = f'album:{lib.share}'
    assert _bind(pg, lib.project, alice, ref) == ['project', 'share', str(alice), ref]


def test_an_album_share_binds_a_member_of_a_granted_group(pg, super_conn) -> None:
    lib = library(super_conn, 'bind-group')
    alice = person(super_conn)
    team = group(super_conn, lib.owner)
    group_member(super_conn, team, alice)
    grant(super_conn, lib, group_key=team)
    assert _bind(pg, lib.project, alice, f'album:{lib.share}')[1] == 'share'


def test_an_album_share_refuses_every_person_who_may_not_be_bound(pg, super_conn) -> None:
    lib, other = library(super_conn, 'bind-album-no'), library(super_conn, 'bind-album-other')
    stranger = person(super_conn)
    left = person(super_conn)
    team = group(super_conn, lib.owner)
    group_member(super_conn, team, left)
    grant(super_conn, lib, group_key=team)
    exit_row(super_conn, lib, left)
    disabled = person(super_conn, state='disabled')
    grant(super_conn, lib, user=disabled)
    ref = f'album:{lib.share}'
    _refused(pg, lib.project, stranger, ref)  # no grant
    _refused(pg, lib.project, left, ref)  # the group grant, and an exit row
    _refused(pg, lib.project, disabled, ref)  # a grant, and a disabled person
    _refused(pg, lib.project, None, ref)  # no person at all
    _refused(pg, lib.project, stranger, f'album:{lib.share + 100_000}')  # an unknown key
    granted = person(super_conn)
    grant(super_conn, lib, user=granted)
    _refused(pg, other.project, granted, ref)  # the share is another library's


@pytest.mark.parametrize('state', ['disabled', 'deleting', 'pending'])
def test_an_album_share_stops_when_the_library_s_owner_is_not_active(
    pg, super_conn, state: str
) -> None:
    lib = library(super_conn, f'bind-owner-{state}')
    alice = person(super_conn)
    grant(super_conn, lib, user=alice)
    ref = f'album:{lib.share}'
    assert _bind(pg, lib.project, alice, ref)[1] == 'share'
    _set_state(super_conn, lib.owner, state)
    _refused(pg, lib.project, alice, ref)


# --- link:<session_key> -------------------------------------------------------------------------------------------


def test_an_open_link_session_binds_with_no_person(pg, super_conn) -> None:
    lib = library(super_conn, 'bind-link')
    session = link_session(super_conn, lib, link(super_conn, lib))
    ref = f'link:{session}'
    assert _bind(pg, lib.project, None, ref) == ['project', 'share', '', ref]


def test_a_link_session_refuses_all_that_is_not_live(pg, super_conn) -> None:
    lib, other = library(super_conn, 'bind-link-no'), library(super_conn, 'bind-link-other')
    alive = link(super_conn, lib)
    gate = link_session(super_conn, lib, alive, state='gate')
    old = link_session(super_conn, lib, alive, expires="now() - interval '1 minute'")
    revoked = link_session(super_conn, lib, link(super_conn, lib, revoked=True))
    expired = link_session(
        super_conn, lib, link(super_conn, lib, expires="now() - interval '1 minute'")
    )
    fine = link_session(super_conn, lib, alive)
    for session in (gate, old, revoked, expired):
        _refused(pg, lib.project, None, f'link:{session}')
    _refused(pg, lib.project, None, f'link:{fine + 100_000}')
    _refused(pg, other.project, None, f'link:{fine}')  # the session is another library's
    _refused(pg, lib.project, person(super_conn), f'link:{fine}')  # a visitor is no person


def test_a_link_stops_the_moment_its_owner_is_disabled(pg, super_conn) -> None:
    lib = library(super_conn, 'bind-link-owner')
    ref = f'link:{link_session(super_conn, lib, link(super_conn, lib))}'
    assert _bind(pg, lib.project, None, ref)[1] == 'share'
    _set_state(super_conn, lib.owner, 'deleting')
    _refused(pg, lib.project, None, ref)


# --- partner:<partner_key> ------------------------------------------------------------------------------------------


def test_a_partner_share_binds_the_partner_only(pg, super_conn) -> None:
    lib = library(super_conn, 'bind-partner')
    friend, stranger = person(super_conn), person(super_conn)
    ref = f'partner:{partner(super_conn, lib, friend)}'
    assert _bind(pg, lib.project, friend, ref) == ['project', 'share', str(friend), ref]
    _refused(pg, lib.project, stranger, ref)
    _refused(pg, lib.project, None, ref)
    _refused(pg, library(super_conn, 'bind-partner-other').project, friend, ref)
    _set_state(super_conn, friend, 'disabled')
    _refused(pg, lib.project, friend, ref)


def test_a_partner_share_stops_when_the_library_s_owner_is_disabled(pg, super_conn) -> None:
    lib = library(super_conn, 'bind-partner-owner')
    friend = person(super_conn)
    ref = f'partner:{partner(super_conn, lib, friend)}'
    _set_state(super_conn, lib.owner, 'disabled')
    _refused(pg, lib.project, friend, ref)


# --- anything else ---------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    'ref',
    ['album:', 'album:abc', 'album:-1', 'folder:1', 'album:1:2', '1', 'album:1234567890123456789'],
)
def test_a_malformed_share_reference_is_not_live(pg, super_conn, ref: str) -> None:
    lib = library(super_conn, 'bind-malformed')
    _refused(pg, lib.project, person(super_conn), ref)


def test_a_share_actor_needs_a_project_scope_and_a_reference_and_no_other_actor_carries_one(
    pg, super_conn
) -> None:
    lib = library(super_conn, 'bind-shape')
    alice = person(super_conn)
    grant(super_conn, lib, user=alice)
    ref = f'album:{lib.share}'
    with (
        psycopg.connect(pg.conninfo('app')) as conn,
        pytest.raises(errors.InsufficientPrivilege, match='share_not_live'),
    ):
        conn.execute(_BIND, ('deployment', None, 'share', alice, ref))
    for kind, user in (('share', alice), ('user', alice), ('system', None)):
        given = None if kind == 'share' else ref
        with (
            psycopg.connect(pg.conninfo('app')) as conn,
            pytest.raises(errors.InsufficientPrivilege, match='actor_not_set'),
        ):
            conn.execute(_BIND, ('project', lib.project, kind, user, given))


def test_the_old_four_argument_call_still_binds_a_person_and_the_system_with_no_share_reference(
    pg, super_conn
) -> None:
    lib = library(super_conn, 'bind-old')
    with psycopg.connect(pg.conninfo('app')) as conn:
        conn.execute(
            'SELECT op_bind_scope(%s, %s, %s, %s)', ('project', lib.project, 'user', lib.owner)
        )
        assert conn.execute(_SETTINGS).fetchone() == ('project', 'user', str(lib.owner), '')
    with psycopg.connect(pg.conninfo('app')) as conn:
        conn.execute('SELECT op_bind_scope(%s, %s, %s, %s)', ('deployment', None, 'system', None))
        assert conn.execute(_SETTINGS).fetchone() == ('deployment', 'system', '', '')


def test_the_binding_stays_closed_to_public_and_has_one_form(pg, super_conn) -> None:
    rows = super_conn.execute(
        'SELECT pg_get_function_identity_arguments(p.oid), p.prosecdef, p.proconfig, '
        'has_function_privilege(%s, p.oid, %s), has_function_privilege(%s, p.oid, %s) '
        "FROM pg_proc p WHERE p.proname = 'op_bind_scope'",
        (pg.settings.app_user, 'EXECUTE', VECTOR_USER, 'EXECUTE'),
    ).fetchall()
    assert rows == [
        (
            'scope text, pid uuid, actor_kind text, actor_user bigint, share_ref text',
            True,
            ['search_path=public, pg_temp'],
            True,
            False,
        )
    ]


# --- op_share_role: the one rule for roles ---------------------------------------------------------------------------


def test_the_role_of_a_direct_grant_is_its_role(super_conn) -> None:
    lib = library(super_conn, 'role-direct')
    for role in ('viewer', 'contributor', 'editor'):
        who = person(super_conn)
        grant(super_conn, lib, user=who, role=role)
        assert _role(super_conn, lib, who) == role
    assert _role(super_conn, lib, person(super_conn)) is None


def test_the_role_of_a_group_grant_is_the_group_s_and_the_highest_of_two_wins(super_conn) -> None:
    lib = library(super_conn, 'role-group')
    alice, bob = person(super_conn), person(super_conn)
    team, club = group(super_conn, lib.owner), group(super_conn, lib.owner)
    for who in (alice, bob):
        group_member(super_conn, team, who)
    group_member(super_conn, club, bob)
    grant(super_conn, lib, group_key=team, role='contributor')
    grant(super_conn, lib, group_key=club, role='editor')
    assert _role(super_conn, lib, alice) == 'contributor'
    assert _role(super_conn, lib, bob) == 'editor'
    grant(super_conn, lib, user=alice, role='viewer')
    assert _role(super_conn, lib, alice) == 'contributor', (
        'a direct viewer grant does not lower a group grant'
    )


def test_an_exit_row_takes_the_group_grant_away_and_a_later_direct_grant_stays(super_conn) -> None:
    lib = library(super_conn, 'role-exit')
    alice = person(super_conn)
    team = group(super_conn, lib.owner)
    group_member(super_conn, team, alice)
    grant(super_conn, lib, group_key=team, role='editor')
    assert _role(super_conn, lib, alice) == 'editor'
    exit_row(super_conn, lib, alice)
    assert _role(super_conn, lib, alice) is None
    grant(super_conn, lib, user=alice, role='viewer')
    assert _role(super_conn, lib, alice) == 'viewer'


@pytest.mark.parametrize('state', ['disabled', 'deleting', 'pending'])
def test_no_role_for_a_person_or_an_owner_who_is_not_active(super_conn, state: str) -> None:
    lib = library(super_conn, f'role-state-{state}')
    alice = person(super_conn)
    grant(super_conn, lib, user=alice, role='editor')
    assert _role(super_conn, lib, alice) == 'editor'
    _set_state(super_conn, alice, state)
    assert _role(super_conn, lib, alice) is None
    _set_state(super_conn, alice, 'active')
    _set_state(super_conn, lib.owner, state)
    assert _role(super_conn, lib, alice) is None


def test_a_grant_that_names_another_library_than_its_share_gives_no_role(super_conn) -> None:
    lib, other = library(super_conn, 'role-cross-a'), library(super_conn, 'role-cross-b')
    alice = person(super_conn)
    super_conn.execute(
        "INSERT INTO share_grants (project_id, share_key, grantee_user_key, role) VALUES (%s, %s, %s, 'editor')",
        (other.project, lib.share, alice),
    )
    assert _role(super_conn, lib, alice) is None
