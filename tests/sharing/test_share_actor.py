"""``share_actor``: a share as the database actor of a request (chapter 15 INTERFACE section 4).

``op_bind_scope`` itself refuses a share that is not live (``share_not_live``, SQLSTATE 42501); its rules are
proved in ``tests/db/test_share_actor_bind.py``. These tests prove the Python side sends the right call and
that, through the application's own session helpers and the application role, each form binds when live and
raises the refusal otherwise, so a request can answer the one 404. The database cases (``-m db``) are pending
the wave run.
"""

from __future__ import annotations

import contextvars
import uuid
from typing import Any

import pytest
from _accounts_rows import person
from _sharing_rows import bulk_photos, library, link, link_session, partner
from fastapi import FastAPI
from fastapi.testclient import TestClient
from psycopg import errors
from sqlalchemy import Connection, text
from sqlalchemy.exc import DBAPIError, ProgrammingError
from sqlalchemy.orm import Session

from src.core.db_session import install_database_error_handlers
from src.db import session as session_mod
from src.db.session import (
    ACTOR_REFUSALS,
    ScopeError,
    actor_refusal,
    async_session_factory,
    bind_user_actor,
    current_actor,
    is_share_not_live,
    project_tx,
    share_actor,
)
from src.domain.share_words import SHARE_NOT_FOUND_WORDS
from src.schemas.curation.config_common import error_body
from tests._fake_args import fake_as


# --- the Python side ---------------------------------------------------------------------------------


class _Recorder:
    def __init__(self) -> None:
        self.calls: list[tuple[str, dict[str, Any]]] = []

    def execute(self, statement: Any, params: dict[str, Any]) -> None:
        self.calls.append((str(statement), params))


def _begin_under(actor_cm: Any) -> dict[str, Any]:
    recorder = _Recorder()

    def body() -> None:
        token = session_mod._scope.set(session_mod.Scope('project', str(uuid.uuid4())))
        try:
            with actor_cm():
                session_mod._reapply_scope(
                    fake_as(Session, None), None, fake_as(Connection, recorder)
                )
        finally:
            session_mod._scope.reset(token)

    contextvars.Context().run(body)
    [(sql, params)] = recorder.calls
    assert 'share_ref' in sql
    return params


@pytest.mark.parametrize(
    ('kind', 'ref', 'user', 'wanted'),
    [
        ('album', 7, 9, 'album:7'),
        ('partner', 8, 9, 'partner:8'),
        ('link', 11, None, 'link:11'),
    ],
)
def test_a_begin_under_a_share_sends_the_share_reference_and_the_person(
    kind: Any, ref: int, user: int | None, wanted: str
) -> None:
    params = _begin_under(lambda: share_actor(kind, ref, user))
    assert (params['actor_kind'], params['user_key'], params['share_ref']) == (
        'share',
        user,
        wanted,
    )


def test_a_person_and_the_system_send_no_share_reference() -> None:
    assert _begin_under(lambda: bind_user_actor(9))['share_ref'] is None


@pytest.mark.parametrize(
    ('kind', 'ref', 'user'),
    [
        ('album', 0, 9),
        ('album', -1, 9),
        ('album', True, 9),
        ('album', 1, None),  # an album share is a person's
        ('partner', 1, None),
        ('link', 1, 9),  # a visitor is no person
        ('link', 1, 0),
        ('folder', 1, 9),
    ],
)
def test_a_share_actor_that_cannot_be_right_is_refused_before_any_statement(
    kind: Any, ref: Any, user: int | None
) -> None:
    with pytest.raises(ScopeError):
        share_actor(kind, ref, user)


def test_a_share_actor_ends_with_its_block_and_nests_inside_a_person() -> None:
    def body() -> tuple[Any, Any, Any]:
        with bind_user_actor(5):
            with share_actor('album', 3, 5):
                inside = current_actor()
            return inside, current_actor(), None

    inside, after, _ = contextvars.Context().run(body)
    assert (inside.kind, inside.share_ref) == ('share', 'album:3')
    assert (after.kind, after.user_key) == ('user', 5)


def test_the_share_refusal_is_told_from_the_three_actor_refusals() -> None:
    refusal = DBAPIError(
        'SELECT op_bind_scope(...)', {}, errors.InsufficientPrivilege('share_not_live')
    )
    assert is_share_not_live(refusal)
    assert actor_refusal(refusal) is None
    assert 'share_not_live' not in ACTOR_REFUSALS
    other = DBAPIError('SELECT 1', {}, errors.InsufficientPrivilege('not_a_member'))
    assert not is_share_not_live(other)
    assert not is_share_not_live(ValueError('share_not_live'))
    wrong_state = DBAPIError('SELECT 1', {}, errors.UndefinedTable('share_not_live'))
    assert not is_share_not_live(wrong_state)


def test_a_revoke_between_the_guard_and_a_later_transaction_answers_the_one_404() -> None:
    app = FastAPI()
    install_database_error_handlers(app)

    @app.get('/work')
    def work() -> None:
        raise ProgrammingError(
            'SELECT op_bind_scope(...)', {}, errors.InsufficientPrivilege('share_not_live')
        )

    answer = TestClient(app, raise_server_exceptions=False).get('/work')
    assert (answer.status_code, answer.json()['detail']) == (
        404,
        error_body('share_not_found', SHARE_NOT_FOUND_WORDS),
    )


# --- against the database, as the application role --------------------------------------------------------


@pytest.fixture
def super_conn(pg: Any):
    import psycopg

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        yield conn


async def _settings(project: Any, actor: Any) -> tuple[Any, ...]:
    with actor:
        async with async_session_factory()() as session, project_tx(session, project):
            found = await session.execute(
                text(
                    "SELECT current_setting('op.actor_kind'), current_setting('op.user_key'), "
                    "current_setting('op.share_ref')"
                )
            )
            return tuple(found.one())


async def _refused(project: Any, actor: Any) -> None:
    with pytest.raises(DBAPIError) as caught:
        await _settings(project, actor)
    assert is_share_not_live(caught.value)
    assert actor_refusal(caught.value) is None


@pytest.mark.db
@pytest.mark.asyncio
async def test_each_live_share_binds_through_the_session_helpers(
    super_conn: Any, bound_async_engine: Any
) -> None:
    lib = library(super_conn, 'actor-live')
    alice, friend = person(super_conn), person(super_conn)
    from _sharing_rows import grant

    grant(super_conn, lib, user=alice)
    visitor = link_session(super_conn, lib, link(super_conn, lib))
    partnership = partner(super_conn, lib, friend)
    assert await _settings(lib.project, share_actor('album', lib.share, alice)) == (
        'share', str(alice), f'album:{lib.share}'
    )  # fmt: skip
    assert await _settings(lib.project, share_actor('link', visitor)) == (
        'share', '', f'link:{visitor}'
    )  # fmt: skip
    assert await _settings(lib.project, share_actor('partner', partnership, friend)) == (
        'share', str(friend), f'partner:{partnership}'
    )  # fmt: skip


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_share_that_is_not_live_raises_the_share_refusal_on_the_first_statement(
    super_conn: Any, bound_async_engine: Any
) -> None:
    lib, other = library(super_conn, 'actor-dead'), library(super_conn, 'actor-other')
    stranger = person(super_conn)
    revoked = link_session(super_conn, lib, link(super_conn, lib, revoked=True))
    gate = link_session(super_conn, lib, link(super_conn, lib), state='gate')
    live = link_session(super_conn, lib, link(super_conn, lib))
    await _refused(lib.project, share_actor('album', lib.share, stranger))  # no grant
    await _refused(lib.project, share_actor('link', revoked))
    await _refused(lib.project, share_actor('link', gate))
    await _refused(other.project, share_actor('link', live))  # the session is another library's
    await _refused(lib.project, share_actor('partner', 1_000_000, stranger))  # no such share


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_link_of_one_library_never_reads_another_library_s_rows(
    super_conn: Any, bound_async_engine: Any
) -> None:
    mine, theirs = library(super_conn, 'actor-mine'), library(super_conn, 'actor-theirs')
    bulk_photos(super_conn, mine.project, 3)
    bulk_photos(super_conn, theirs.project, 5)
    visitor = link_session(super_conn, mine, link(super_conn, mine))
    with share_actor('link', visitor):
        async with async_session_factory()() as session, project_tx(session, mine.project):
            seen = (await session.execute(text('SELECT count(*) FROM photos'))).scalar_one()
    assert (
        seen == 3
    )  # every row of the other library is out of sight: row security keys on the project
    await _refused(theirs.project, share_actor('link', visitor))


@pytest.mark.db
@pytest.mark.asyncio
async def test_a_share_stops_serving_at_the_next_transaction_after_a_revoke(
    super_conn: Any, bound_async_engine: Any
) -> None:
    lib = library(super_conn, 'actor-revoke')
    link_key = link(super_conn, lib)
    visitor = link_session(super_conn, lib, link_key)
    assert (await _settings(lib.project, share_actor('link', visitor)))[0] == 'share'
    super_conn.execute('UPDATE share_links SET revoked_at = now() WHERE link_key = %s', (link_key,))
    await _refused(
        lib.project, share_actor('link', visitor)
    )  # no cache in this process remembers it


@pytest.mark.db
def test_the_application_role_is_the_one_that_binds(pg: Any) -> None:
    import psycopg

    with (
        psycopg.connect(pg.conninfo('app')) as conn,
        pytest.raises(errors.InsufficientPrivilege, match='share_not_live'),
    ):
        conn.execute(
            'SELECT op_bind_scope(%s, %s, %s, %s, %s)',
            ('project', uuid.uuid4(), 'share', None, 'link:1'),
        )
