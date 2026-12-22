"""Plans of the model repository's statements (``src/db/repos/models.py``), run as the application role
(pending the wave run: needs PostgreSQL 18).

A project beside a neighbour that holds a hundred times more models (a deployment of many libraries), the
planner on its defaults. Each function runs in a rolled-back project transaction; the statements it sends are
captured and explained as the application role (``_site_plan``), and no plan may scan ``models`` or
``model_shares`` sequentially.
"""

from __future__ import annotations

import uuid
from typing import Any

import psycopg
import pytest
from _plan_seed import analyse
from _research_seed import make_project
from _site_plan import capturing, check_captured, undone_session
from fixtures.seed_cache import Seed, seed_handle

from src.db.repos import model_uploads, models


pytestmark = [pytest.mark.db, pytest.mark.asyncio, pytest.mark.usefixtures('bound_async_engine')]

OWN_MODELS = 200
NEIGHBOUR_MODELS = 20_000


def _models(conn: Any, project: uuid.UUID, count: int) -> None:
    conn.execute(
        'INSERT INTO models (project_id, name, version, origin, family, task, labels, '
        "artifact_storage_key, created_by) SELECT %s, 'm' || mod(n, 50), n / 50 + 1, 'trained', 'yolo', "
        "'detect', ARRAY['a'], 'models/' || n, 'plan' FROM generate_series(1, %s) n",
        (project, count),
    )


def _seed(conn: psycopg.Connection) -> dict[str, Any]:
    project = make_project(conn, f'mdl-{uuid.uuid4().hex[:8]}')
    neighbour = make_project(conn, f'mdl-{uuid.uuid4().hex[:8]}')
    _models(conn, project, OWN_MODELS)
    _models(conn, neighbour, NEIGHBOUR_MODELS)
    conn.execute(
        'INSERT INTO model_shares (model_id, consumer_project_id, created_by) '
        'SELECT id, %s, %s FROM models WHERE project_id = %s LIMIT 100',
        (neighbour, 'plan', project),
    )
    analyse(conn, 'models', 'model_shares')
    return {'project': str(project), 'neighbour': str(neighbour)}


PG_SEED = Seed(_seed)


@pytest.fixture(scope='module')
def world(pg: Any):
    handle = seed_handle(pg, PG_SEED)
    with psycopg.connect(
        pg.conninfo('super'), autocommit=True, cursor_factory=psycopg.ClientCursor
    ) as conn:
        model = conn.execute(
            'SELECT id FROM models WHERE project_id = %s ORDER BY id LIMIT 1',
            (handle['project'],),
        ).fetchone()
        assert model is not None
        yield conn, uuid.UUID(handle['project']), uuid.UUID(handle['neighbour']), model[0]


async def test_the_model_statements_read_their_indexes(world) -> None:
    conn, project, neighbour, model_id = world
    new = models.NewModel(
        project_id=project,
        name='m1',
        origin='trained',
        family='yolo',
        task='detect',
        labels=['a'],
        artifact_storage_key='models/plan',
        created_by='plan',
    )
    with capturing() as recorder:
        async with undone_session(project) as session:
            recorder.step('next version', None)
            await models.next_version(session, project, 'm1')
            recorder.step('record a promotion', None)
            _, promotion = await models.record_promotion(
                session,
                model=new,
                triton_model_name='plan-model',
                triton_version=1,
                class_remap=None,
                job_id=None,
                promoted_by='plan',
            )
            recorder.step('withdraw a promotion', None)
            await models.withdraw_promotion(session, promotion.id)
            recorder.step('latest promote job', None)
            await models.latest_promote_job_id(session, 'run-1')
            recorder.step('share consumers', None)
            await models.share_consumers(session, model_id)
            recorder.step('lock a model', None)
            await models.lock_model(session, model_id)
            recorder.step('bump the sharing revision', None)
            await models.bump_sharing_revision(session, model_id)
            recorder.step('replace shares', None)
            await models.replace_shares(session, model_id, [neighbour], 'plan')
            recorder.step('supersede the live promotion', None)
            await models.supersede_live(session, 'plan-model')
    check_captured(conn, recorder, project=project, large={'models', 'model_shares'})


@pytest.fixture(scope='module')
def uploads(world):
    """Deployment-wide uploaded models: fifty names of forty versions beside the projects' own."""
    conn, *_ = world
    conn.execute(
        'INSERT INTO models (project_id, name, version, origin, family, task, labels, '
        "artifact_storage_key, created_by) SELECT NULL, 'up' || mod(n, 50), n / 50 + 1, 'uploaded', "
        "'yolo', 'detect', ARRAY['a'], 'models/up/' || n, 'plan' FROM generate_series(1, 2000) n"
    )
    conn.execute('ANALYZE models')
    return world


async def test_the_upload_statements_read_the_deployment_model_key(uploads) -> None:
    conn, _project, _neighbour, _model = uploads
    by_key = 'uq_models_project_id_name_version'
    with capturing() as recorder:
        async with undone_session(None) as session:
            recorder.step('next version and insert', by_key)
            added = await session.run_sync(
                lambda s: model_uploads.add_model_version(
                    s,
                    name='up7',
                    labels=[],
                    family='yolo',
                    artifact_storage_key='models/up/new',
                    created_by='plan',
                )
            )
            recorder.step('set the facts the conversion read', ('pk_models', 'models_pkey'))
            await session.run_sync(
                lambda s: model_uploads.set_model_facts(s, added.id, labels=['a'], task='detect')
            )
            recorder.step('delete an unbuilt version', ('pk_models', 'models_pkey'))
            await session.run_sync(lambda s: model_uploads.delete_unbuilt_version(s, added.id))
            recorder.step('latest version', by_key)
            await session.run_sync(lambda s: model_uploads.latest_model_version(s, 'up7'))
            recorder.step('has an uploaded version', by_key)
            await session.run_sync(lambda s: model_uploads.has_uploaded_version(s, 'up7'))
            recorder.step('the deployment model names', by_key)
            await session.run_sync(lambda s: model_uploads.deployment_model_names(s, limit=1000))
    check_captured(conn, recorder, project=None, large={'models'})
