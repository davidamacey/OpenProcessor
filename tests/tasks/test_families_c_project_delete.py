"""``project_delete`` through the whole job path: queue, claim, handler, rows, event, retired slug.

A fake producer stands in for the broker; Celery's ``Task.apply`` runs the registered task with
the real wrapper (https://docs.celeryq.dev/en/stable/userguide/testing.html).
"""

from __future__ import annotations

import asyncio
from typing import Any, cast

import pytest
from fixtures.job_rows import sql

from src.db.session import async_session_factory
from src.services.projects import delete as delete_mod, lifecycle
from src.services.projects.registry import ProjectRegistry, set_project_registry


pytestmark = [pytest.mark.db, pytest.mark.usefixtures('pg_registry', 'fake_photo_path')]


@pytest.fixture(autouse=True)
def _env(tmp_path, monkeypatch):
    import src.config.curation_accessors as curation_mod

    monkeypatch.setenv('OP_STATE_DIR', str(tmp_path / 'state'))
    monkeypatch.setenv('OP_PROJECTS_DATA_ROOT', str(tmp_path / 'projects_data'))
    curation_mod.base_curation_config.cache_clear()
    set_project_registry(ProjectRegistry())
    yield
    curation_mod.base_curation_config.cache_clear()
    set_project_registry(None)


@pytest.fixture
def worker_app(queue_env):
    from src.tasks.app import app

    app.loader.import_default_modules()
    return app


async def _two_projects():
    await lifecycle.create_project(slug='alpha', display_name='Alpha')
    await lifecycle.create_project(slug='beta', display_name='Beta')
    deleting = await delete_mod.delete_project(slug='alpha', confirm='alpha')
    async with async_session_factory()() as session:
        started = await delete_mod.start_project_delete(session, 'alpha')
    return deleting, started


def test_the_registered_task_runs_the_finish_once_and_the_slug_is_retired(
    pg, job_env, producer, wakes, kinds, worker_app, queue_env
) -> None:
    deleting, started = asyncio.run(_two_projects())
    job_id = started.job.id
    assert deleting.status == 'deleting'
    assert producer.sent() == [str(job_id)]
    [(project_id, scope, status)] = sql(
        pg, 'SELECT project_id, scope, status FROM jobs WHERE id = %s', job_id
    )
    assert (project_id, scope, status) == (None, 'alpha', 'queued')

    async def run() -> None:
        outcome = await asyncio.to_thread(
            worker_app.tasks['op.families_c.project_delete'].apply,
            args=[str(job_id)],
            task_id=str(job_id),
        )
        assert outcome.successful(), outcome.traceback

    asyncio.run(run())

    [(status, result)] = sql(pg, 'SELECT status, result FROM jobs WHERE id = %s', job_id)
    assert status == 'completed'
    assert result['project'] == 'alpha'
    assert sql(pg, "SELECT 1 FROM projects WHERE slug = 'alpha'") == []
    assert sql(pg, "SELECT retired_at IS NOT NULL FROM project_slugs WHERE slug = 'alpha'") == [
        (True,)
    ]
    assert sql(pg, "SELECT 1 FROM projects WHERE slug = 'beta'") == [(1,)]
    deleted = sql(pg, "SELECT payload->>'target' FROM events WHERE type = 'project.deleted'")
    assert deleted == [('alpha',)]


def test_a_delete_its_owner_started_finishes_though_the_purge_removes_their_membership(
    pg, job_env, producer, wakes, kinds, worker_app, queue_env
) -> None:
    """The job of a person's DELETE ran as that person, the purge deleted their
    ``project_members`` row, and the next batch's bind failed ``not_a_member``: the project stayed
    ``deleting`` for good. The finish of an authorised delete runs as the system."""
    import psycopg
    from _accounts_rows import person

    from src.db.session import bind_user_actor

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        key = person(conn, state='active')
    with bind_user_actor(key):
        _, started = asyncio.run(_two_projects())
    job_id = started.job.id
    assert sql(pg, 'SELECT requested_by_user_key FROM jobs WHERE id = %s', job_id) == [(key,)]
    members = (
        'SELECT count(*) FROM project_members m JOIN projects p ON p.id = m.project_id '
        "WHERE p.slug = 'alpha'"
    )
    assert sql(pg, members) == [(1,)]

    outcome = worker_app.tasks['op.families_c.project_delete'].apply(
        args=[str(job_id)], task_id=str(job_id)
    )
    assert outcome.successful(), outcome.traceback

    [(status, error)] = sql(pg, 'SELECT status, error_code FROM jobs WHERE id = %s', job_id)
    assert (status, error) == ('completed', None)
    assert sql(pg, "SELECT 1 FROM projects WHERE slug = 'alpha'") == []
    assert sql(pg, "SELECT retired_at IS NOT NULL FROM project_slugs WHERE slug = 'alpha'") == [
        (True,)
    ]


def test_the_finish_is_idempotent_a_rerun_after_completion_changes_nothing(
    pg, job_env, producer, wakes, kinds
) -> None:
    """A reaper resume (or a second job) finds the slug retired and answers without work."""
    from src.tasks import jobs_c

    asyncio.run(_two_projects())

    class Ctx:
        params = {'slug': 'alpha'}

        async def checkpoint(self, _cursor):
            return None

        async def progress(self, *_a, **_k):
            return None

    first = asyncio.run(jobs_c.project_delete(cast('Any', Ctx())))
    second = asyncio.run(jobs_c.project_delete(cast('Any', Ctx())))
    assert first['project'] == second['project'] == 'alpha'
    assert sql(pg, "SELECT 1 FROM projects WHERE slug = 'alpha'") == []


def _backdate(pg, slug: str, minutes: int = 10) -> None:
    import psycopg

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        conn.execute(
            'UPDATE projects SET updated_at = now() - make_interval(mins => %s) WHERE slug = %s',
            (minutes, slug),
        )


def test_a_delete_whose_job_never_started_is_finished_by_the_sweep(
    pg, job_env, producer, wakes, kinds, worker_app, queue_env
) -> None:
    """The API worker died between the ``deleting`` write and the job start (two transactions):
    the sweep starts the finish, and the finish completes."""
    from src.services.periodic import project_delete_sweep

    async def mark() -> None:
        await lifecycle.create_project(slug='alpha', display_name='Alpha')
        await lifecycle.create_project(slug='beta', display_name='Beta')
        await delete_mod.delete_project(slug='alpha', confirm='alpha')

    asyncio.run(mark())
    _backdate(pg, 'alpha')

    report = asyncio.run(project_delete_sweep.tick())
    assert report.done == ['alpha']
    [job_id] = producer.sent()
    outcome = worker_app.tasks['op.families_c.project_delete'].apply(args=[job_id], task_id=job_id)
    assert outcome.successful(), outcome.traceback
    assert sql(pg, 'SELECT status FROM jobs WHERE id = %s', job_id) == [('completed',)]
    assert sql(pg, "SELECT 1 FROM projects WHERE slug = 'alpha'") == []

    again = asyncio.run(project_delete_sweep.tick())
    assert again.done == []
    assert producer.sent() == [job_id]


def test_the_sweep_restarts_a_failed_finish_and_leaves_live_or_fresh_deletes_alone(
    pg, job_env, producer, wakes, kinds
) -> None:
    from src.services.periodic import project_delete_sweep

    _, started = asyncio.run(_two_projects())
    first = str(started.job.id)

    # fresh: the route's own job may still be on its way
    assert asyncio.run(project_delete_sweep.tick()).done == []
    _backdate(pg, 'alpha')
    # a live (queued) finish: nothing to start
    report = asyncio.run(project_delete_sweep.tick())
    assert (report.done, report.skipped_busy) == ([], ['alpha'])
    assert producer.sent() == [first]

    sql(pg, "UPDATE jobs SET status = 'failed', finished_at = now() WHERE id = %s", first)
    report = asyncio.run(project_delete_sweep.tick())
    assert report.done == ['alpha']
    [(second, requested_by_user)] = sql(
        pg,
        'SELECT id::text, requested_by_user_key FROM jobs '
        "WHERE kind = 'project_delete' AND id <> %s",
        first,
    )
    assert requested_by_user is None
    assert producer.sent() == [first, second]
