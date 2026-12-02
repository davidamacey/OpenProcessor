"""Membership and the person-bound reads on a real PostgreSQL, as the application runs them (pending the wave run).

Two people, each the owner of one library: the membership read, the project list, the owner a new project
gets, a send into another person's project and the source folders an admin grants. The offline tier is
``tests/auth/test_membership.py`` and ``tests/auth/test_source_roots.py``.
"""

from __future__ import annotations

import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import psycopg
import pytest
from _accounts_rows import member, owner_key, person
from _research_seed import make_project
from sqlalchemy import text
from sqlalchemy.exc import DBAPIError

from src.config import storage
from src.db.repos import project_members, user_source_roots
from src.db.session import (
    actor_refusal,
    async_session_factory,
    bind_user_actor,
    deployment_tx,
    project_tx,
    rebound_project,
    system_actor,
)
from src.services.accounts import audit, source_roots
from src.services.projects import listing, membership


pytestmark = pytest.mark.db


@pytest.fixture(scope='module')
def two_people(pg: Any) -> dict[str, Any]:
    """Two people, each the owner of one library, and the install owner."""
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        alice, bob = person(conn), person(conn)
        theirs = make_project(conn, f'mem-b-{uuid.uuid4().hex[:6]}')
        mine = make_project(conn, f'mem-a-{uuid.uuid4().hex[:6]}')
        member(conn, mine, alice)
        member(conn, theirs, bob)
        public = conn.execute(
            'SELECT user_key, id FROM users WHERE user_key = ANY(%s)', ([alice, bob],)
        ).fetchall()
        ids: dict[int, uuid.UUID] = dict(public)
        return {
            'alice': alice, 'bob': bob, 'owner': owner_key(conn), 'mine': mine, 'theirs': theirs,
            'alice_id': ids[alice], 'bob_id': ids[bob],
        }  # fmt: skip


@pytest.mark.asyncio
async def test_db_membership_reads_the_member_table_as_the_person(
    bound_async_engine: Any, two_people: dict[str, Any]
) -> None:
    w = two_people
    with bind_user_actor(w['alice']):
        assert await membership.member_role(w['mine'], w['alice']) == 'owner'
        assert await membership.member_role(w['theirs'], w['alice']) is None
        owned = await membership.owned_by_actor()
        assert owned is not None
        assert w['mine'] in owned
        assert w['theirs'] not in owned
    assert await membership.owned_by_actor() is None  # the system acts for no person


@pytest.mark.asyncio
async def test_db_the_project_list_shows_a_person_their_projects_only(
    bound_async_engine: Any, two_people: dict[str, Any]
) -> None:
    w = two_people

    async def slugs(member_of: int | None) -> set[str]:
        async with async_session_factory()() as session:
            records, _, total = await listing.fetch_page(
                session,
                statuses=('active',),
                q=None,
                sort=listing.sort_by_id('name:asc'),
                cursor=None,
                limit=listing.MAX_LIMIT,
                member_of=member_of,
            )
        assert total >= len(records)
        return {r.slug for r in records}

    with bind_user_actor(w['alice']):
        alice = await slugs(w['alice'])
    with bind_user_actor(w['bob']):
        bob = await slugs(w['bob'])
    everyone = await slugs(None)
    assert len(alice) == 1
    assert len(bob) == 1
    assert alice.isdisjoint(bob)
    assert alice | bob <= everyone


@pytest.mark.asyncio
async def test_db_a_project_made_by_a_person_is_theirs_and_one_made_by_the_system_is_the_owners(
    bound_async_engine: Any, two_people: dict[str, Any], pg: Any
) -> None:
    w = two_people
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        by_person = make_project(conn, f'mem-c-{uuid.uuid4().hex[:6]}')
        by_system = make_project(conn, f'mem-d-{uuid.uuid4().hex[:6]}')
    with bind_user_actor(w['alice']):
        async with async_session_factory()() as session, deployment_tx(session, 'test'):
            await project_members.add_owner(session, by_person)
            await project_members.add_owner(session, by_person)  # idempotent
    async with async_session_factory()() as session, deployment_tx(session, 'test'):
        await project_members.add_owner(session, by_system)
        assert await project_members.owner_key_of(session, by_person) == w['alice']
        assert await project_members.owner_key_of(session, by_system) == w['owner']


@pytest.mark.asyncio
async def test_db_a_send_to_another_persons_project_is_refused_and_writes_nothing(
    bound_async_engine: Any, two_people: dict[str, Any]
) -> None:
    w = two_people

    async def send(session: Any, target: uuid.UUID) -> None:
        async with rebound_project(session, target):
            await session.execute(text('SELECT 1'))

    with bind_user_actor(w['alice']):
        async with async_session_factory()() as session, project_tx(session, w['mine']):
            # a session begins at its first statement; a send rebinds inside a begun transaction
            await session.execute(text('SELECT 1'))
            with pytest.raises(DBAPIError) as caught:
                await send(session, w['theirs'])
    assert actor_refusal(caught.value) == 'not_a_member'


@pytest.mark.asyncio
async def test_db_source_roots_are_granted_by_the_admin_and_read_by_the_person_alone(
    bound_async_engine: Any, two_people: dict[str, Any], monkeypatch: pytest.MonkeyPatch
) -> None:
    w = two_people
    config: Any = SimpleNamespace(
        source_root=Path('/srv/photos'),
        upload_root=Path('/srv/upload'),
        source_path_aliases={'family': Path('/srv/family')},
    )
    monkeypatch.setattr(source_roots, 'get_curation_config', lambda: config)
    monkeypatch.setattr(storage, 'get_curation_config', lambda: config)
    with system_actor('test: the admin'):
        added, removed = await source_roots.set_grants(
            w['alice_id'], ['family'], audit.AuditContext()
        )
    assert (added, removed) == (['family'], [])
    await source_roots.limit_for(w['alice'], admin=False)
    assert storage.allowed_source_roots(config) == (Path('/srv/upload'), Path('/srv/family'))
    storage.limit_source_roots(None)
    with bind_user_actor(w['bob']):
        async with async_session_factory()() as session, deployment_tx(session, 'test'):
            assert await user_source_roots.granted_names(session, w['alice']) == frozenset()
    with system_actor('test: the audit'):
        async with async_session_factory()() as session, deployment_tx(session, 'test'):
            kinds = (
                await session.execute(
                    text(
                        "SELECT count(*) FROM audit_events WHERE kind = 'source_roots_changed' "
                        'AND subject_user_key = :u'
                    ),
                    {'u': w['alice']},
                )
            ).scalar_one()
    assert kinds == 1
