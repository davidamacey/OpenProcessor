"""The workflow facts read from PostgreSQL decide the Workspace default view."""

from __future__ import annotations

import uuid
from typing import TYPE_CHECKING

import psycopg
import pytest
from _research_seed import make_partition, make_project

from src.db.session import async_session_factory
from src.services.curation.class_counts import ClassCounts
from src.services.curation.workflow_steps import build_steps, gather_facts


if TYPE_CHECKING:
    from fixtures.postgres import PgDatabase

# gather_facts scans the exports folder in the store, named by the bound project's lock_key.
pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine', 'export_store')]


@pytest.fixture
def conn(pg: PgDatabase):
    with psycopg.connect(pg.conninfo('super'), autocommit=True) as c:
        yield c


async def _steps(project: uuid.UUID):
    async with async_session_factory()() as session:
        facts = await gather_facts(session, project, [], ClassCounts())
    return build_steps(facts)


@pytest.mark.asyncio
async def test_workflow_steps_default_view_is_gallery_without_a_serving_partition(
    pg_env, conn
) -> None:
    project = make_project(conn, f'p{uuid.uuid4().hex[:12]}')
    make_partition(conn, project, status='ready')
    result = await _steps(project)
    assert result.workspace_default_view == 'gallery'
    assert {s.id: s.done for s in result.steps}['cluster'] is True
    assert {s.id: s.done for s in result.steps}['activate'] is False


@pytest.mark.asyncio
async def test_workflow_steps_default_view_is_clusters_with_a_serving_partition(
    pg_env, conn
) -> None:
    project = make_project(conn, f'p{uuid.uuid4().hex[:12]}')
    partition = make_partition(conn, project, status='ready')
    conn.execute(
        'INSERT INTO cluster_activations (project_id, target, level, embedding_field, '
        "serving_partition_id, updated_by) VALUES (%s, 'item', 'class', 'f', %s, 'test')",
        (project, partition),
    )
    assert (await _steps(project)).workspace_default_view == 'clusters'


@pytest.mark.asyncio
async def test_an_export_on_disk_and_a_finished_run_mark_both_steps_done(
    pg_env, conn, monkeypatch: pytest.MonkeyPatch
) -> None:
    from src.services.curation import workflow_steps

    project = make_project(conn, f'p{uuid.uuid4().hex[:12]}')
    job = uuid.uuid4()
    conn.execute(
        'INSERT INTO jobs (id, project_id, kind, queue, status, max_queue_wait, requested_by, finished_at) '
        "VALUES (%s, %s, 'train', 'gpu_train', 'completed', interval '1 hour', 'test', now())",
        (job, project),
    )
    conn.execute(
        'INSERT INTO training_runs (project_id, job_id, spec, class_names, family, base_model, '
        "artifact_prefix) VALUES (%s, %s, '{}', '{}', 'yolo', 'base', 'p/')",
        (project, job),
    )
    monkeypatch.setattr(workflow_steps, 'scan_export_datasets', lambda: [{'kind': 'yolo'}])
    done = {s.id: s.done for s in (await _steps(project)).steps}
    assert done['export'] is True
    assert done['train'] is True
