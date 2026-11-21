"""The training-set choice on PostgreSQL (pending the wave run): read, save and the detector list."""

from __future__ import annotations

import uuid

import psycopg
import pytest
from _config_fixtures import make_project

from src.db.repos import settings as settings_repo, training_set as repo
from src.db.session import async_session_factory, project_tx
from src.domain.training_choice import (
    TrainingChoice,
    TrainingChoiceInvalidError,
    choice_document,
    detector_ref,
)


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


@pytest.fixture
def project(pg) -> uuid.UUID:
    return make_project(pg, f'ts-{uuid.uuid4().hex[:12]}')


@pytest.fixture
def project_without_settings(pg) -> uuid.UUID:
    project = make_project(pg, f'ts-{uuid.uuid4().hex[:12]}')
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute('DELETE FROM project_settings WHERE project_id = %s', (project,))
    return project


async def _read(project: uuid.UUID) -> TrainingChoice:
    async with async_session_factory()() as session, project_tx(session, project):
        return await repo.read_choice(session, project)


async def _put(project: uuid.UUID, expected: int, document: object) -> None:
    async with async_session_factory()() as session, project_tx(session, project):
        await settings_repo.put_settings(
            session, project, expected_revision=expected, changes={'training_set': document}
        )


@pytest.mark.asyncio
async def test_a_project_that_never_chose_has_every_detector_in(pg_env, project) -> None:
    assert await _read(project) == TrainingChoice(1, ())


@pytest.mark.asyncio
async def test_a_project_with_no_settings_row_reads_revision_zero_and_inserts_on_save(
    pg_env, project_without_settings
) -> None:
    assert await _read(project_without_settings) == TrainingChoice(0, ())
    await _put(project_without_settings, 0, choice_document([detector_ref('a@1')]))
    assert await _read(project_without_settings) == TrainingChoice(1, (detector_ref('a@1'),))


@pytest.mark.asyncio
async def test_the_choice_is_the_same_in_a_new_session_and_keeps_name_and_version(
    pg_env, project, pg
) -> None:
    refs = [detector_ref('a'), detector_ref('b@2')]
    await _put(project, 1, choice_document(refs))
    assert await _read(project) == TrainingChoice(2, tuple(refs))
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        row = conn.execute(
            'SELECT training_set FROM project_settings WHERE project_id = %s', (project,)
        ).fetchone()
    assert row is not None
    stored = row[0]
    assert stored['excluded_detectors'][1] == {'id': 'b@2', 'name': 'b', 'version': '2'}


@pytest.mark.asyncio
async def test_a_detector_with_no_version_is_switched_off_and_stays_off(pg_env, project) -> None:
    await _put(project, 1, choice_document([detector_ref('plain')]))
    choice = await _read(project)
    assert [(ref.name, ref.version) for ref in choice.excluded] == [('plain', '')]


@pytest.mark.asyncio
async def test_a_stored_document_that_does_not_parse_is_refused(pg_env, project) -> None:
    await _put(project, 1, {'excluded_detectors': 'everything'})
    with pytest.raises(TrainingChoiceInvalidError):
        await _read(project)
