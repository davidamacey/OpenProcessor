"""The plan frame binds its scope through ``op_bind_scope`` with an actor (pending the wave run).

``_app_plan.as_app`` used to set ``op.scope`` and ``op.project_id`` with raw ``set_config`` and no actor, so
a plan of an account table, whose policies read the actor, saw nothing or everything. It now calls the
application's own binding (chapter 13 INTERFACE section 7): the system by default, a person when given a
``user_key``, and the binding's refusals (``not_a_member``, ``user_not_active``) reach the test.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _accounts_rows import person
from _app_plan import as_app
from _research_seed import make_project
from psycopg import errors


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

_SETTINGS = (
    "SELECT current_setting('op.scope', true), current_setting('op.actor_kind', true), "
    "current_setting('op.user_key', true)"
)


@pytest.fixture(scope='module')
def world(pg: PgDatabase):
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        project = make_project(conn, f'plan-actor-{uuid.uuid4().hex[:6]}')
        alice = person(conn)
        bob = person(conn)
        conn.execute(
            "INSERT INTO project_members (project_id, user_key, role) VALUES (%s, %s, 'owner')",
            (project, alice),
        )
        yield conn, {'project': project, 'alice': alice, 'bob': bob}


def test_the_default_actor_is_the_system(world: Any) -> None:
    conn, _ = world
    with as_app(conn, None) as app:
        assert app.execute(_SETTINGS).fetchone() == ('deployment', 'system', '')


def test_a_person_is_bound_and_sees_only_their_own_account_rows(world: Any) -> None:
    conn, w = world
    with as_app(conn, None, actor=w['alice']) as app:
        assert app.execute(_SETTINGS).fetchone() == ('deployment', 'user', str(w['alice']))
        assert app.execute('SELECT user_key FROM users').fetchall() == [(w['alice'],)]


def test_the_system_sees_every_person(world: Any) -> None:
    conn, w = world
    with as_app(conn, None) as app:
        keys = {row[0] for row in app.execute('SELECT user_key FROM users').fetchall()}
    assert {w['alice'], w['bob']} <= keys


def test_a_person_who_is_not_a_member_is_refused_a_project(world: Any) -> None:
    conn, w = world
    with (
        pytest.raises(errors.InsufficientPrivilege, match='not_a_member'),
        as_app(conn, w['project'], actor=w['bob']),
    ):
        pass


def test_a_member_binds_the_project(world: Any) -> None:
    conn, w = world
    with as_app(conn, w['project'], actor=w['alice']) as app:
        assert app.execute(_SETTINGS).fetchone() == ('project', 'user', str(w['alice']))
