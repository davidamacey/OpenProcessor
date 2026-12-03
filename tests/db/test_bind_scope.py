"""``op_bind_scope`` on a real PostgreSQL, as the application role (pending the wave run).

The rules of chapter 13 INTERFACE section 7: a person is bound only when active and, for a project, a member;
the system binds any scope; nothing binds without an actor. The four settings last one transaction.
PostgreSQL 18 row security and CREATE FUNCTION: https://www.postgresql.org/docs/18/ddl-rowsecurity.html,
https://www.postgresql.org/docs/18/sql-createfunction.html#SQL-CREATEFUNCTION-SECURITY.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import psycopg
import pytest
from _accounts_rows import member, owner_key, person
from _research_seed import make_project
from psycopg import errors


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = pytest.mark.db

_BIND = 'SELECT op_bind_scope(%s, %s, %s, %s)'
WHO = ('disabled', 'pending')
_SETTINGS = (
    "SELECT current_setting('op.scope', true), current_setting('op.project_id', true), "
    "current_setting('op.actor_kind', true), current_setting('op.user_key', true)"
)


@pytest.fixture(scope='module')
def world(pg: PgDatabase) -> dict[str, Any]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        a = make_project(conn, f'bind-a-{uuid.uuid4().hex[:6]}')
        b = make_project(conn, f'bind-b-{uuid.uuid4().hex[:6]}')
        reserved = make_project(conn, f'bind-r-{uuid.uuid4().hex[:6]}')
        conn.execute('UPDATE projects SET reserved = true WHERE id = %s', (reserved,))
        alice = person(conn)
        bob = person(conn)
        disabled = person(conn, state='disabled')
        pending = person(conn, state='pending')
        member(conn, a, alice)
        member(conn, b, bob)
        # A project has one member, its owner (``uq_project_members_owner``; MEMBER_ROLES is ('owner',)
        # until chapter 15), so each person who is not active owns a project of their own.
        owned = {who: make_project(conn, f'bind-{who}-{uuid.uuid4().hex[:6]}') for who in WHO}
        member(conn, owned['disabled'], disabled)
        member(conn, owned['pending'], pending)
        return {
            'a': a, 'b': b, 'reserved': reserved, 'alice': alice, 'bob': bob,
            'disabled': disabled, 'pending': pending, 'owner': owner_key(conn), 'owned': owned,
        }  # fmt: skip


def _app(pg: PgDatabase) -> psycopg.Connection[Any]:
    return psycopg.connect(pg.conninfo('app'))


def test_a_member_binds_the_project_and_the_four_settings_are_set(pg, world) -> None:
    with _app(pg) as conn:
        conn.execute(_BIND, ('project', world['a'], 'user', world['alice']))
        assert conn.execute(_SETTINGS).fetchone() == (
            'project', str(world['a']), 'user', str(world['alice']),
        )  # fmt: skip
        assert conn.execute('SELECT op_scope_user(), op_actor_is_system()').fetchone() == (
            world['alice'], False,
        )  # fmt: skip


def test_a_person_who_is_not_a_member_is_refused_with_42501(pg, world) -> None:
    with (
        _app(pg) as conn,
        pytest.raises(errors.InsufficientPrivilege, match='not_a_member') as caught,
    ):
        conn.execute(_BIND, ('project', world['b'], 'user', world['alice']))
    assert caught.value.sqlstate == '42501'


def test_a_refused_bind_leaves_no_setting_behind(pg, world) -> None:
    with _app(pg) as conn:
        with pytest.raises(errors.InsufficientPrivilege):
            conn.execute(_BIND, ('project', world['b'], 'user', world['alice']))
        conn.rollback()
        assert conn.execute(_SETTINGS).fetchone() in {(None, None, None, None), ('', '', '', '')}


def test_an_unknown_project_is_not_a_membership(pg, world) -> None:
    with _app(pg) as conn, pytest.raises(errors.InsufficientPrivilege, match='not_a_member'):
        conn.execute(_BIND, ('project', uuid.uuid4(), 'user', world['alice']))


@pytest.mark.parametrize('who', WHO)
def test_a_person_who_is_not_active_is_refused_even_as_a_member(pg, world, who: str) -> None:
    with (
        _app(pg) as conn,
        pytest.raises(errors.InsufficientPrivilege, match='user_not_active') as caught,
    ):
        conn.execute(_BIND, ('project', world['owned'][who], 'user', world[who]))
    assert caught.value.sqlstate == '42501'


def test_an_unknown_person_is_not_active(pg, world) -> None:
    with _app(pg) as conn, pytest.raises(errors.InsufficientPrivilege, match='user_not_active'):
        conn.execute(_BIND, ('deployment', None, 'user', 987654321))


@pytest.mark.parametrize(
    ('kind', 'user'),
    [(None, None), (None, 1), ('user', None), ('robot', 1), ('', None)],
)
def test_no_actor_is_refused_as_actor_not_set(pg, world, kind, user) -> None:
    with _app(pg) as conn, pytest.raises(errors.InsufficientPrivilege, match='actor_not_set'):
        conn.execute(_BIND, ('project', world['a'], kind, user))


def test_the_system_actor_binds_any_scope_and_carries_no_person(pg, world) -> None:
    with _app(pg) as conn:
        conn.execute(_BIND, ('project', world['b'], 'system', None))
        assert conn.execute(_SETTINGS).fetchone() == ('project', str(world['b']), 'system', '')
        assert conn.execute('SELECT op_scope_user(), op_actor_is_system()').fetchone() == (
            None,
            True,
        )
        conn.execute(_BIND, ('deployment', None, 'system', None))
        assert conn.execute(_SETTINGS).fetchone() == ('deployment', '', 'system', '')


def test_the_system_actor_ignores_a_person_key_it_was_given(pg, world) -> None:
    with _app(pg) as conn:
        conn.execute(_BIND, ('deployment', None, 'system', world['alice']))
        assert conn.execute('SELECT op_scope_user()').fetchone() == (None,)


def test_a_deployment_scope_needs_an_active_person_and_no_membership(pg, world) -> None:
    with _app(pg) as conn:
        conn.execute(_BIND, ('deployment', None, 'user', world['alice']))
        assert conn.execute(_SETTINGS).fetchone() == ('deployment', '', 'user', str(world['alice']))
    with _app(pg) as conn, pytest.raises(errors.InsufficientPrivilege, match='user_not_active'):
        conn.execute(_BIND, ('deployment', None, 'user', world['disabled']))


@pytest.mark.parametrize('scope', ['core', 'global', '', None])
def test_a_scope_that_is_not_project_or_deployment_is_refused(pg, world, scope) -> None:
    with _app(pg) as conn, pytest.raises(errors.InsufficientPrivilege, match='scope_not_set'):
        conn.execute(_BIND, (scope, None, 'system', None))


def test_the_built_in_library_belongs_to_the_install_owner_alone(pg, world) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute("UPDATE users SET state = 'active' WHERE user_key = %s", (world['owner'],))
    try:
        with _app(pg) as conn:
            conn.execute(_BIND, ('project', world['reserved'], 'user', world['owner']))
            assert conn.execute('SELECT op_scope_user()').fetchone() == (world['owner'],)
        with _app(pg) as conn, pytest.raises(errors.InsufficientPrivilege, match='not_a_member'):
            conn.execute(_BIND, ('project', world['reserved'], 'user', world['alice']))
    finally:
        with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
            conn.execute(
                "UPDATE users SET state = 'pending' WHERE user_key = %s", (world['owner'],)
            )


def test_the_settings_end_with_the_transaction(pg, world) -> None:
    with _app(pg) as conn:
        conn.execute(_BIND, ('project', world['a'], 'user', world['alice']))
        conn.commit()
        assert conn.execute(_SETTINGS).fetchone() in {(None, None, None, None), ('', '', '', '')}
        assert conn.execute('SELECT op_scope_user()').fetchone() == (None,)


def test_a_rebind_in_the_same_transaction_to_a_project_the_person_does_not_own_is_refused(
    pg, world
) -> None:
    with _app(pg) as conn:
        conn.execute(_BIND, ('project', world['a'], 'user', world['alice']))
        with pytest.raises(errors.InsufficientPrivilege, match='not_a_member'):
            conn.execute(_BIND, ('project', world['b'], 'user', world['alice']))


def test_the_vector_role_cannot_execute_the_binding(pg, world) -> None:
    with (
        psycopg.connect(pg.conninfo('vector')) as conn,
        pytest.raises(errors.InsufficientPrivilege),
    ):
        conn.execute(_BIND, ('deployment', None, 'system', None))


def test_the_definer_function_is_closed_to_public_and_pins_its_search_path(pg, world) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            'SELECT p.prosecdef, p.proconfig, pg_get_userbyid(p.proowner), '
            # grantee 0 is PUBLIC in an ACL; a revoked default leaves an explicit ACL without it
            'p.proacl IS NOT NULL AND NOT EXISTS ('
            'SELECT 1 FROM aclexplode(p.proacl) a WHERE a.grantee = 0) '
            "FROM pg_proc p WHERE p.proname = 'op_bind_scope'"
        ).fetchone()
    assert row is not None
    assert row == (True, ['search_path=public, pg_temp'], pg.settings.owner_user, True)


def test_the_application_role_may_execute_the_binding(pg, world) -> None:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        allowed = conn.execute(
            "SELECT has_function_privilege(%s, 'op_bind_scope(text, uuid, text, bigint, text)', 'EXECUTE')",
            (pg.settings.app_user,),
        ).fetchone()
    assert allowed == (True,)


# The Python side (L-RLS): ``project_tx`` and ``deployment_tx`` bind the actor of the context through
# ``op_bind_scope`` on the application role's engine, and the refusal reaches a request as 404.


def _rebind_from_combine(session: Any, project: uuid.UUID) -> Any:
    from src.db.session import rebound_project

    code = compile('result = rebound_project(session, project)', '/srv/combine/runs.py', 'exec')
    namespace = {
        '__name__': 'src.services.projects.combine.runs',
        'rebound_project': rebound_project,
        'session': session,
        'project': project,
    }
    exec(code, namespace)  # the allow list reads the caller frame's module name
    return namespace['result']


@pytest.mark.asyncio
async def test_project_tx_binds_the_person_of_the_context(bound_async_engine, world) -> None:
    from sqlalchemy import text

    from src.db.session import async_session_factory, bind_user_actor, project_tx

    with bind_user_actor(world['alice']):
        async with async_session_factory()() as session, project_tx(session, world['a']):
            row = (await session.execute(text(_SETTINGS))).one()
    assert tuple(row) == ('project', str(world['a']), 'user', str(world['alice']))


@pytest.mark.asyncio
async def test_project_tx_refuses_a_person_who_is_not_a_member(bound_async_engine, world) -> None:
    from sqlalchemy import text
    from sqlalchemy.exc import ProgrammingError

    from src.db.session import actor_refusal, async_session_factory, bind_user_actor, project_tx

    with bind_user_actor(world['alice']), pytest.raises(ProgrammingError) as caught:
        async with async_session_factory()() as session, project_tx(session, world['b']):
            await session.execute(text('SELECT 1'))
    assert actor_refusal(caught.value) == 'not_a_member'


@pytest.mark.asyncio
async def test_a_transaction_with_no_actor_is_refused_actor_not_set(
    bound_async_engine, world
) -> None:
    import asyncio
    import contextvars

    from sqlalchemy import text
    from sqlalchemy.exc import ProgrammingError

    from src.db.engine import bind_async_engine
    from src.db.session import actor_refusal, async_session_factory, project_tx

    async def body() -> None:
        # a fresh context carries no engine either: bind the fixture's (the API's own needs WEB_CONCURRENCY)
        with bind_async_engine(bound_async_engine):
            async with async_session_factory()() as session, project_tx(session, world['a']):
                await session.execute(text('SELECT 1'))

    loop = asyncio.get_running_loop()
    # a task copies the context it is created in: a fresh one carries no actor
    task = contextvars.Context().run(loop.create_task, body())
    with pytest.raises(ProgrammingError) as caught:
        await task
    assert actor_refusal(caught.value) == 'actor_not_set'


@pytest.mark.asyncio
async def test_a_rebound_project_of_another_person_is_refused(bound_async_engine, world) -> None:
    from sqlalchemy import text
    from sqlalchemy.exc import ProgrammingError

    from src.db.session import actor_refusal, async_session_factory, bind_user_actor, project_tx

    async def send_to_b() -> None:
        async with async_session_factory()() as session, project_tx(session, world['a']):
            await session.execute(text('SELECT 1'))
            async with _rebind_from_combine(session, world['b']):
                await session.execute(text('SELECT 1'))

    with bind_user_actor(world['alice']), pytest.raises(ProgrammingError) as caught:
        await send_to_b()
    assert actor_refusal(caught.value) == 'not_a_member'


@pytest.mark.asyncio
async def test_a_person_in_a_deployment_transaction_reads_only_their_own_users_row(
    bound_async_engine, world
) -> None:
    from sqlalchemy import text

    from src.db.session import async_session_factory, bind_user_actor, deployment_tx

    with bind_user_actor(world['alice']):
        async with async_session_factory()() as session, deployment_tx(session, 'project list'):
            seen = (await session.execute(text('SELECT user_key FROM users'))).scalars().all()
    assert seen == [world['alice']]


@pytest.mark.asyncio
async def test_the_system_in_a_deployment_transaction_reads_every_users_row(
    bound_async_engine, world
) -> None:
    from sqlalchemy import text

    from src.db.session import async_session_factory, deployment_tx

    async with async_session_factory()() as session, deployment_tx(session, 'admin list'):
        seen = set((await session.execute(text('SELECT user_key FROM users'))).scalars().all())
    assert {world['alice'], world['bob'], world['owner']} <= seen


def test_a_request_of_a_person_who_is_not_a_member_answers_404(api_async_engine, world) -> None:
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from sqlalchemy import text

    from src.core.db_session import install_database_error_handlers
    from src.db.session import async_session_factory, bind_user_actor, project_tx

    app = FastAPI()
    install_database_error_handlers(app)

    @app.get('/p/{project}')
    async def read(project: uuid.UUID) -> dict[str, int]:
        with bind_user_actor(world['alice']):
            async with async_session_factory()() as session, project_tx(session, project):
                return {'n': (await session.execute(text('SELECT 1'))).scalar_one()}

    client = TestClient(app, raise_server_exceptions=False)
    assert client.get(f'/p/{world["a"]}').json() == {'n': 1}
    refused = client.get(f'/p/{world["b"]}')
    assert refused.status_code == 404
    assert refused.json()['detail']['error'] == 'project_not_found'
