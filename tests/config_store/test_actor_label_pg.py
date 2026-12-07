"""A config write stores the bound person's key beside a plain label; a write with no person stores NULL."""

from __future__ import annotations

import uuid

import psycopg
import pytest
from _accounts_rows import person
from _config_fixtures import make_project

from src.db.repos import config as repo, settings as settings_repo
from src.db.session import async_session_factory, bind_user_actor, project_tx
from src.services.config_store.authors import public_ids


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]

BODY = {'schema_version': 1}


@pytest.fixture
def world(pg) -> tuple[uuid.UUID, int, uuid.UUID]:
    project = make_project(pg, f'act-{uuid.uuid4().hex[:12]}')
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        user = person(conn)
        public = conn.execute('SELECT id FROM users WHERE user_key = %s', (user,)).fetchone()
        conn.execute(
            "INSERT INTO project_members (project_id, user_key, role) VALUES (%s, %s, 'owner')",
            (project, user),
        )
    assert public is not None
    return project, user, public[0]


async def _save_activate_and_set(project: uuid.UUID, name: str) -> repo.ActiveRef:
    async with async_session_factory()() as session, project_tx(session, project):
        doc = await repo.save_config(
            session,
            project_id=project,
            kind='prompt_pack',
            name=name,
            body=BODY,
            expected_revision=None,
        )
        active = await repo.activate(
            session,
            project_id=project,
            axis='prompt_pack',
            config_id=doc.id,
            revision=doc.revision,
            expected_active=None,
        )
        await settings_repo.put_settings(
            session, project, expected_revision=1, changes={'defaults': {'sort': 'a'}}
        )
        return active


def _rows(pg, sql_text: str, *args) -> list[tuple]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        return conn.execute(sql_text, args).fetchall()


@pytest.mark.asyncio
async def test_a_person_s_save_and_activation_name_the_person(pg, pg_env, world) -> None:
    project, user, public = world
    with bind_user_actor(user):
        await _save_activate_and_set(project, 'mine')
        async with async_session_factory()() as session, project_tx(session, project):
            doc = await repo.get_config(
                session, project_id=project, kind='prompt_pack', name='mine'
            )
            settings = await settings_repo.get_settings(session, project)
    assert doc is not None
    assert (doc.updated_by, doc.updated_by_user_key) == ('user', user)
    assert settings is not None
    assert (settings.updated_by, settings.updated_by_user_key) == ('user', user)
    assert _rows(
        pg,
        'SELECT created_by, created_by_user_key FROM config_revisions WHERE config_id = %s',
        doc.id,
    ) == [('user', user)]
    assert _rows(
        pg,
        'SELECT activated_by, activated_by_user_key FROM config_activations WHERE project_id = %s',
        project,
    ) == [('user', user)]
    assert _rows(
        pg,
        'SELECT by, by_user_key FROM config_activation_events WHERE project_id = %s',
        project,
    ) == [('user', user)]
    assert await public_ids([user]) == {user: str(public)}


@pytest.mark.asyncio
async def test_a_write_with_no_person_stays_system(pg, pg_env, world) -> None:
    project, _user, _public = world
    await _save_activate_and_set(project, 'worker')
    async with async_session_factory()() as session, project_tx(session, project):
        doc = await repo.get_config(session, project_id=project, kind='prompt_pack', name='worker')
    assert doc is not None
    assert (doc.updated_by, doc.updated_by_user_key) == ('system', None)
    assert _rows(
        pg,
        'SELECT activated_by, activated_by_user_key FROM config_activations WHERE project_id = %s',
        project,
    ) == [('system', None)]


@pytest.mark.asyncio
async def test_a_second_person_s_activation_and_settings_save_replace_the_key(
    pg, pg_env, world
) -> None:
    project, first, _public = world
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        second = person(conn)
    with bind_user_actor(first):
        await _save_activate_and_set(project, 'shared')
    # a project has one member row, its owner (uq_project_members_owner): the second person takes it over
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'UPDATE project_members SET user_key = %s WHERE project_id = %s', (second, project)
        )
    with bind_user_actor(second):
        async with async_session_factory()() as session, project_tx(session, project):
            doc = await repo.get_config(
                session, project_id=project, kind='prompt_pack', name='shared'
            )
            assert doc is not None
            await repo.activate(
                session,
                project_id=project,
                axis='prompt_pack',
                config_id=None,
                revision=None,
                expected_active={'name': 'shared', 'revision': 1},
            )
            await settings_repo.put_settings(
                session, project, expected_revision=2, changes={'defaults': {'sort': 'b'}}
            )
    assert _rows(
        pg, 'SELECT updated_by_user_key FROM project_settings WHERE project_id = %s', project
    ) == [(second,)]
