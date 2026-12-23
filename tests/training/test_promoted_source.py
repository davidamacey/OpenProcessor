"""``model_registry.promoted_source``: the checkpoint a live promotion's run left, for the 0.8.0 upgrade.

The upgrade converts a model promoted in 0.7.0 again from its run's checkpoint
(``export/convert_legacy.py``). The promotion names the promote job, the promote job names the run, the run's
manifest holds ``checkpoint_path``. Pending the wave run (PostgreSQL).
"""

from __future__ import annotations

import uuid

import pytest
from fixtures.job_rows import insert_row
from psycopg.types.json import Jsonb

from src.db.repos import models as repo, training_runs as runs_repo
from src.db.session import async_session_factory, project_tx
from src.services.training import jobs, model_registry


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]


async def _run_with_checkpoint(run_env, checkpoint: str | None) -> str:
    from src.services.training.job_models import TrainJobSpec

    spec = TrainJobSpec(dataset_export_dir='/exports/e1', cuda_visible_devices='0')
    async with async_session_factory()() as session:
        job_id = await jobs.start_run(session, spec)
    if checkpoint is not None:
        manifest = {'results': {'checkpoint_path': checkpoint}}
        async with async_session_factory()() as session, project_tx(session, run_env.project):
            await session.run_sync(
                lambda s: runs_repo.set_manifest(s, uuid.UUID(job_id), manifest, 'mlflow-1')
            )
    return job_id


async def _promote(run_env, name: str, run_job_id: str | None, status: str = 'completed') -> None:
    promote_job = (
        None
        if run_job_id is None
        else insert_row(
            run_env.pg,
            run_env.project,
            status,
            kind='promote',
            params=Jsonb({'run_job_id': run_job_id}),
        )
    )
    async with async_session_factory()() as session, project_tx(session, run_env.project):
        await repo.record_promotion(
            session,
            model=repo.NewModel(
                project_id=run_env.project,
                name=name,
                origin='trained',
                family='yolo26',
                task='detect',
                labels=['car', 'truck'],
                artifact_storage_key=f'models/{name}/1/model.safetensors',
                created_by='test',
            ),
            served_name=name,
            served_version=1,
            class_remap=None,
            job_id=promote_job,
            promoted_by='test',
        )


async def test_a_live_promotion_names_the_checkpoint_of_its_run(run_env) -> None:
    run = await _run_with_checkpoint(run_env, '/var/lib/openprocessor/runs/x/weights/best.pt')
    await _promote(run_env, 'cars__det', run)

    found = await model_registry.promoted_source('cars__det')

    assert found is not None
    assert found.version == 1
    assert found.checkpoint_path == '/var/lib/openprocessor/runs/x/weights/best.pt'
    assert found.run_job_id == run


async def test_a_run_without_a_recorded_checkpoint_gives_no_path(run_env) -> None:
    run = await _run_with_checkpoint(run_env, None)
    await _promote(run_env, 'cars__nockpt', run)

    found = await model_registry.promoted_source('cars__nockpt')

    assert found is not None
    assert found.checkpoint_path is None


async def test_a_promotion_with_no_job_gives_no_path_and_a_name_nobody_promoted_gives_none(
    run_env,
) -> None:
    await _promote(run_env, 'cars__nojob', None)

    found = await model_registry.promoted_source('cars__nojob')

    assert found is not None
    assert (found.checkpoint_path, found.run_job_id) == (None, None)
    assert await model_registry.promoted_source('never_promoted') is None


async def test_only_a_promotion_whose_job_still_runs_is_being_built(run_env) -> None:
    run = await _run_with_checkpoint(run_env, None)
    await _promote(run_env, 'cars__done', run)
    await _promote(run_env, 'cars__building', run, 'running')
    await _promote(run_env, 'cars__noone', None)

    assert await model_registry.names_being_built() == {'cars__building'}
