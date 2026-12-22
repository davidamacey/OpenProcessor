"""``0110_served_names`` on an install at ``0109_music_analysis_attempted``, up and down.

Rows of every kind the revision touches are written with their old names, upgraded, read through the repositories
under their new names, downgraded and compared with what was written.
"""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING, Any

import pytest
from alembic import command
from fixtures.job_rows import insert_row, make_project, sql
from psycopg.types.json import Jsonb
from sqlalchemy.orm import Session

from scripts.db import migrate
from src.db.repos import config as config_repo, embedding_spaces, jobs, models, training_runs
from src.db.session import async_session_factory, project_tx
from src.services.embedding_spaces.catalog import sync_catalog


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

pytestmark = [pytest.mark.db, pytest.mark.asyncio]

PREVIOUS = '0109_music_analysis_attempted'
NAME = 'cars'
RECIPE = {'max_batch': 8}


def _move(pg: PgDatabase, revision: str, *, down: bool) -> None:
    engine = pg.engine('owner')
    with engine.connect() as conn:
        cfg = migrate.alembic_config()
        cfg.attributes['connection'] = conn
        (command.downgrade if down else command.upgrade)(cfg, revision)
        conn.commit()
    engine.dispose()


def _seed(pg: PgDatabase) -> dict[str, Any]:
    """One row of each stored shape, with the names of ``0109``."""
    project = make_project(pg)
    train = insert_row(pg, project, 'completed', 'train')
    sql(
        pg,
        'INSERT INTO training_runs (id, project_id, job_id, spec, class_names, family, base_model, '
        "artifact_prefix, manifest) VALUES (%s, %s, %s, '{}', '{car}', 'yolo', 'b', 'models/cars/run', %s)",
        uuid.uuid4(),
        project,
        train,
        Jsonb({'kind': 'train', 'promoted_to': {'triton_model_name': NAME, 'force_used': False}}),
    )
    model = uuid.uuid4()
    sql(
        pg,
        'INSERT INTO models (id, project_id, name, version, origin, family, task, labels, artifact_storage_key, '
        "created_by) VALUES (%s, %s, %s, 1, 'trained', 'yolo', 'detect', '{car}', 'models/cars/1/model.onnx', 'test')",
        model,
        project,
        NAME,
    )
    sql(
        pg,
        'INSERT INTO model_engines (model_id, triton_model_name, precision, input_size, input_contract, '
        'output_contract, build_settings, build_stamp, max_batch, trt_version, gpu_arch, status) '
        "VALUES (%s, %s, 'fp16', 640, '{}', '{}', '{}', 's', 8, '10', 'sm_86', 'ready')",
        model,
        NAME,
    )
    sql(
        pg,
        'INSERT INTO promotions (project_id, model_id, triton_model_name, triton_version, promoted_by) '
        "VALUES (%s, %s, %s, 3, 'test')",
        project,
        model,
        NAME,
    )
    sql(
        pg,
        "INSERT INTO deployment_settings (key, value, updated_by) VALUES ('triton_model_residency', %s, 'test')",
        Jsonb({'models': {NAME: 1}}),
    )
    export = insert_row(
        pg,
        project,
        'completed',
        'model_export',
        params=Jsonb({'triton_name': NAME, **RECIPE}),
        result=Jsonb({'triton_loaded': True, 'version': 1}),
    )
    promote = insert_row(
        pg,
        project,
        'completed',
        'promote',
        params=Jsonb(
            {
                'triton_name': NAME,
                'request': {'triton_name': NAME, 'force': True},
                'job_status': {'suggested_triton_name': 'cars_1', 'job_id': 'j'},
            }
        ),
        result=Jsonb({'triton_name': NAME, 'triton_loaded': False}),
    )
    bakeoff = insert_row(
        pg,
        project,
        'completed',
        'bakeoff',
        params=Jsonb(
            {
                'job_id': 'b',
                'models': [
                    {'model': 'a', 'backend': 'triton', 'triton_model': NAME},
                    {'model': 'b', 'backend': 'ultralytics', 'triton_model': None},
                    {
                        'model': 'c',
                        'backend': 'two-stage',
                        'backend_options': {'secondary_backend': 'triton', 'secondary_imgsz': 640},
                    },
                ],
            }
        ),
    )
    return {
        'project': project,
        'train': train,
        'export': export,
        'promote': promote,
        'bakeoff': bakeoff,
    }


def _stored(pg: PgDatabase) -> dict[str, list[tuple[Any, ...]]]:
    """What the seeded install holds, by the names of ``0109``."""
    return {
        'promotions': sql(pg, 'SELECT triton_model_name, triton_version FROM promotions'),
        'engines': sql(
            pg, 'SELECT triton_model_name FROM model_engines WHERE triton_model_name = %s', NAME
        ),
        'encoders': sql(
            pg,
            'SELECT model_key, version, triton_image_model, triton_text_model FROM embedding_model_versions '
            'ORDER BY model_key, version',
        ),
        'settings': sql(
            pg,
            "SELECT key, value FROM deployment_settings WHERE key LIKE '%%model_residency' ORDER BY key",
        ),
        'jobs': sql(pg, 'SELECT kind, params, result FROM jobs ORDER BY kind'),
        'manifests': sql(pg, 'SELECT manifest FROM training_runs'),
    }


async def _read_new_names(seeded: dict[str, Any], before: dict[str, list[tuple[Any, ...]]]) -> None:
    project = seeded['project']
    async with async_session_factory()() as session, project_tx(session, project):
        live = await models.get_live(session, NAME)
        assert live is not None
        assert (live.promotion.served_name, live.promotion.served_version) == (NAME, 3)
        setting = await config_repo.get_deployment_setting(session, 'model_residency')
        assert setting is not None
        assert setting.value == {'models': {NAME: 1}}
        export, promote, bakeoff = [
            await session.run_sync(jobs.get, seeded[kind])
            for kind in ('export', 'promote', 'bakeoff')
        ]
        run = await session.run_sync(training_runs.get, seeded['train'])
        installed = await session.run_sync(embedding_spaces.ready_engine_contracts)
        for model_key, version, image_model, text_model in before['encoders']:
            found = await session.run_sync(embedding_spaces.get_model_version, model_key, version)
            assert found is not None
            assert (found.image_model, found.text_model) == (image_model, text_model)
    assert NAME in installed
    assert export is not None
    assert promote is not None
    assert bakeoff is not None
    assert bakeoff.params is not None
    assert export.params == {'served_name': NAME, **RECIPE}
    assert export.result == {'frame_engine_loaded': True, 'version': 1}
    assert promote.params == {
        'served_name': NAME,
        'request': {'served_name': NAME, 'force': True},
        'job_status': {'suggested_served_name': 'cars_1', 'job_id': 'j'},
    }
    assert promote.result == {'served_name': NAME, 'frame_engine_loaded': False}
    assert bakeoff.params['models'] == [
        {'model': 'a', 'backend': 'frame_engine', 'served_model': NAME},
        {'model': 'b', 'backend': 'ultralytics', 'served_model': None},
        {
            'model': 'c',
            'backend': 'two-stage',
            'backend_options': {'secondary_backend': 'frame_engine', 'secondary_imgsz': 640},
        },
    ]
    assert run is not None
    assert run.manifest is not None
    assert run.manifest['promoted_to'] == {'served_name': NAME, 'force_used': False}


async def test_every_stored_old_name_is_renamed_and_the_downgrade_puts_it_back(
    pg: PgDatabase, job_env
) -> None:
    # the encoder catalogue a deploy syncs: written at head (the sync speaks the new column names), then
    # carried down with the rows
    with Session(pg.engine('app')) as session:
        sync_catalog(session)
    _move(pg, PREVIOUS, down=True)
    seeded = _seed(pg)
    before = _stored(pg)
    assert before['encoders'], 'the shipped encoder catalogue is what the column rename is read on'

    _move(pg, 'head', down=False)
    await _read_new_names(seeded, before)

    _move(pg, PREVIOUS, down=True)
    assert _stored(pg) == before
    _move(pg, 'head', down=False)
    await _read_new_names(seeded, before)
