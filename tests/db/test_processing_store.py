"""The processing choice on PostgreSQL (pending the wave run): the store reads and writes the real
settings row as the application role, the library's faces switch moves with it under one revision, and a
stored choice that breaks the rules is read as invalid and repaired by a write.

The fake-repository twin of these cases is ``tests/curation/test_processing_routes.py``; what only the
database proves is here: the row lock, the revision, the two columns of one write and the purge query.
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
from _config_fixtures import make_project
from fixtures.job_rows import insert_row
from psycopg.types.json import Jsonb

from src.core.exceptions import RequestRejectedError
from src.db.session import async_session_factory
from src.domain.processing_choice import PRESET_STAGES, STAGES
from src.schemas.curation.processing import ProcessingProposal, ProcessingStages
from src.services.curation import processing_store as store


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


@pytest.fixture
def project(pg) -> uuid.UUID:
    return make_project(pg, f'pr-{uuid.uuid4().hex[:12]}')


def _stages(*on: str) -> ProcessingStages:
    return ProcessingStages(**{s: s in on for s in STAGES})


async def _read(project: uuid.UUID, kind: Any = 'workspace') -> store.StoredProcessing:
    async with async_session_factory()() as session:
        return await store.read(session, project, kind)


async def _write(project: uuid.UUID, kind: Any, proposal: ProcessingProposal, revision: int):
    async with async_session_factory()() as session:
        return await store.write(session, project, kind, proposal, expected_revision=revision)


def _row(pg, project: uuid.UUID) -> tuple[Any, ...]:
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        found = conn.execute(
            'SELECT processing, library, revision FROM project_settings WHERE project_id = %s',
            (project,),
        ).fetchone()
    assert found is not None
    return found


@pytest.mark.asyncio
async def test_a_project_that_never_chose_reads_as_full(pg_env, project) -> None:
    read = await _read(project)
    assert (read.choice.preset, read.choice.stages) == ('full', PRESET_STAGES['full']['workspace'])
    assert read.revision == 1


@pytest.mark.asyncio
async def test_a_write_stores_the_document_and_moves_the_revision_by_one(
    pg_env, pg, project
) -> None:
    saved = await _write(project, 'workspace', ProcessingProposal(preset='detect_and_label'), 1)
    assert saved.revision == 2
    processing, library, revision = _row(pg, project)
    assert (processing['preset'], revision, library) == ('detect_and_label', 2, {})
    assert (await _read(project)).choice == saved.choice


@pytest.mark.asyncio
async def test_a_stale_revision_is_a_conflict_and_leaves_the_row(pg_env, pg, project) -> None:
    await _write(project, 'workspace', ProcessingProposal(preset='full'), 1)
    with pytest.raises(RequestRejectedError) as err:
        await _write(project, 'workspace', ProcessingProposal(preset='detect_and_label'), 1)
    assert err.value.status_code == 409
    assert err.value.detail['error'] == 'revision_conflict'
    assert _row(pg, project)[0]['preset'] == 'full'


@pytest.mark.asyncio
async def test_a_library_faces_write_moves_both_columns_in_one_revision(
    pg_env, pg, project
) -> None:
    await _write(project, 'library', ProcessingProposal(preset='detect_and_label'), 1)
    processing, library, revision = _row(pg, project)
    assert (library['faces_enabled'], revision) == (False, 2)
    assert 'faces' not in processing['stages']
    read = await _read(project, 'library')
    assert 'faces' not in read.choice.stages

    await _write(project, 'library', ProcessingProposal(stages=_stages('detect', 'faces')), 2)
    processing, library, revision = _row(pg, project)
    assert (library['faces_enabled'], revision) == (True, 3)
    assert 'faces' in (await _read(project, 'library')).choice.stages


@pytest.mark.asyncio
async def test_faces_cannot_turn_on_while_a_purge_runs_and_nothing_is_written(
    pg_env, pg, project
) -> None:
    await _write(project, 'library', ProcessingProposal(preset='detect_and_label'), 1)
    insert_row(
        pg, project, 'running', kind='library_erasure', params=Jsonb({'subject': 'faces_all'})
    )
    before = _row(pg, project)
    with pytest.raises(RequestRejectedError) as err:
        await _write(project, 'library', ProcessingProposal(preset='full'), 2)
    assert (err.value.status_code, err.value.detail['error']) == (409, 'in_use')
    assert _row(pg, project) == before


@pytest.mark.asyncio
async def test_a_stored_choice_that_breaks_the_rules_is_invalid_until_a_write_repairs_it(
    pg_env, pg, project
) -> None:
    bad = '{"preset": "custom", "stages": {"detect": false, "pose": false, "open_vocab": false, "classify": false, "obb": false, "region": false, "embed_crops": true, "embed_frame": false, "expressions": false, "face_traits": false, "ocr": false, "near_duplicates": false, "signals": false, "clustering": false, "previews": false}}'
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'UPDATE project_settings SET processing = %s::jsonb WHERE project_id = %s',
            (bad, project),
        )
    with pytest.raises(store.StoredChoiceInvalidError) as err:
        await _read(project, 'library')
    assert (err.value.error.reason, err.value.error.stage, err.value.revision) == (
        'missing_dependency',
        'detect',
        1,
    )
    await _write(project, 'library', ProcessingProposal(preset='full'), 1)
    assert (await _read(project, 'library')).choice.preset == 'full'


@pytest.mark.asyncio
async def test_the_rows_of_two_projects_are_independent(pg_env, pg, project) -> None:
    other = make_project(pg, f'pr-{uuid.uuid4().hex[:12]}')
    await _write(project, 'workspace', ProcessingProposal(preset='detect_and_label'), 1)
    assert (await _read(other)).choice.preset == 'full'
    assert _row(pg, other)[0] is None
