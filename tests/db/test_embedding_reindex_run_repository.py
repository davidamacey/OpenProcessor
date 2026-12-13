"""The reindex-run repository and the registry's epoch reads, called as the services call them
(pending the wave run: needs PostgreSQL 18)."""

from __future__ import annotations

import uuid

import psycopg
import pytest
from _research_seed import ensure_model_version, make_job, make_project, make_space

from src.db.repos import embedding_reindex_runs as runs, embedding_spaces
from src.db.session import async_session_factory, deployment_tx, project_tx


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('bound_async_engine')]


@pytest.fixture
def world(pg_env):
    with psycopg.connect(pg_env.conninfo('super'), autocommit=True) as conn:
        model = ensure_model_version(conn)
        slug = f'rr-{uuid.uuid4().hex[:8]}'
        project = make_project(conn, slug)
        space = make_space(conn, project, model, 'rrspace', target='frame', role='optional')
        job = make_job(conn, project, 'embedding_reindex')
        return project, slug, space, job


@pytest.mark.asyncio
async def test_a_run_is_created_counted_finished_and_read_back(world) -> None:
    project, _slug, space, job = world
    async with async_session_factory()() as session, project_tx(session, project):
        run_id = await runs.create_run(
            session, project_id=project, space_id=space, job_id=job, mode='build'
        )
        await runs.record_counts(session, job, total=10, done=4, failed=1, skipped=2)
        await runs.finish_run(session, job)
        view = await runs.get_run_view(session, run_id)
        ref = await runs.get_run_ref(session, run_id)
        latest = await runs.latest_runs_by_space(session, [space])
    assert view is not None
    assert (view['docs_total'], view['docs_done'], view['docs_failed'], view['docs_skipped']) == (
        10,
        4,
        1,
        2,
    )
    assert view['finished_at'] is not None
    assert ref is not None
    assert (ref.job_id, ref.space_id, ref.mode) == (job, space, 'build')
    assert latest[space].run_id == run_id


@pytest.mark.asyncio
async def test_the_config_epoch_is_read_by_slug(world) -> None:
    project, slug, _space, _job = world
    async with async_session_factory()() as session, deployment_tx(session, 'test epoch'):
        found = await embedding_spaces.project_id_and_epoch(session, slug)
        epoch = await embedding_spaces.config_epoch_of(session, slug)
        missing = await embedding_spaces.config_epoch_of(session, 'no-such-project')
    assert found is not None
    assert found[0] == project
    assert found[1] == epoch
    assert missing is None
