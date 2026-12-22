"""The near-duplicate beat ticks: a rescore for each built level with pending members, and the
weekly full build of the image level. Neither starts anything for a level that was never built or a
project without an active profile; both skip a level whose job is live and start one job when the
same slot is delivered twice.
"""

from __future__ import annotations

import asyncio
import dataclasses
import datetime as dt
import uuid
from typing import Any

import pytest
from fixtures.job_rows import insert_row, sql
from near_duplicates.conftest import make_project, scope_for

from src.config.curation_accessors import base_curation_config
from src.config.project_context import bind_project
from src.config.projects import new_project_record
from src.db.repos import near_dup as repo
from src.services.library import stack_chain
from src.services.near_duplicates import pending, profiles
from src.services.periodic import near_dup_ticks
from src.services.periodic.runner import run_periodic


pytestmark = [
    pytest.mark.db,
    pytest.mark.usefixtures('pg_registry', 'job_env', 'producer', 'wakes'),
]


def new_project(pg) -> uuid.UUID:
    project = asyncio.run(make_project())
    sql(pg, "UPDATE projects SET status = 'active' WHERE id = %s", project)
    return project


def build_level(project: uuid.UUID, level: str) -> None:
    async def go() -> None:
        async with scope_for(project)() as session:
            profile = await profiles.active_profile(session, project)
            run = await repo.start_run(
                session,
                project_id=project,
                level=level,
                mode='full',
                job_id=None,
                started_at=dt.datetime.now(dt.UTC),
                parent_run_id=None,
                profile=(profile.config_id, profile.revision),
                params={},
                space='pe@abc:pe_embedding',
                algorithm_version='nd-1',
            )
            row = await repo.get_run(session, run)
            assert row is not None
            await repo.flip_current(session, row, {})

    asyncio.run(go())


def mark_pending(project: uuid.UUID, level: str) -> None:
    async def go() -> None:
        async with scope_for(project)() as session:
            await pending.enqueue_keys(session, project, level, [1, 2], 'vector_changed')

    asyncio.run(go())


def jobs(pg, project: uuid.UUID) -> list[tuple[str, Any]]:
    rows = sql(
        pg,
        "SELECT kind, params FROM jobs WHERE project_id = %s AND kind <> 'bulk_ingest_run' "
        'ORDER BY created_at',
        project,
    )
    return [(kind, params['level']) for kind, params in rows]


def rescore(now: float = 1_800_000_000.0) -> Any:
    return run_periodic('near_dup_rescore', near_dup_ticks.rescore_tick(now=now))


def test_a_built_level_with_pending_members_gets_one_rescore(pg) -> None:
    project = new_project(pg)
    build_level(project, 'image')
    mark_pending(project, 'image')

    rescore()
    rescore()  # the same slot delivered twice, and the first job is still live

    assert jobs(pg, project) == [('near_dup_rescore', 'image')]


def test_a_level_never_built_or_with_nothing_pending_starts_nothing(pg) -> None:
    unbuilt, quiet = new_project(pg), new_project(pg)
    mark_pending(unbuilt, 'image')  # pending, but there is no run to rescore from
    build_level(quiet, 'image')  # built, nothing pending

    rescore()

    assert jobs(pg, unbuilt) == []
    assert jobs(pg, quiet) == []


def test_each_built_level_with_pending_members_gets_its_own_job(pg) -> None:
    project = new_project(pg)
    for level in ('image', 'item'):
        build_level(project, level)
        mark_pending(project, level)

    rescore()

    assert sorted(jobs(pg, project)) == [
        ('near_dup_rescore', 'image'),
        ('near_dup_rescore', 'item'),
    ]


def test_a_project_without_an_active_profile_starts_nothing(pg) -> None:
    project = new_project(pg)
    build_level(project, 'image')
    mark_pending(project, 'image')
    sql(pg, "DELETE FROM config_activations WHERE project_id = %s AND axis = 'near_dup'", project)

    rescore()

    assert jobs(pg, project) == []


def test_the_weekly_full_build_is_asked_each_day_until_the_week_has_one(pg) -> None:
    built, unbuilt = new_project(pg), new_project(pg)
    build_level(built, 'image')
    sql(pg, "UPDATE near_dup_runs SET started_at = '2026-11-03' WHERE project_id = %s", built)
    monday = dt.date(2026, 11, 9)

    def build(today: dt.date) -> None:
        run_periodic('near_dup_full_build', near_dup_ticks.full_build_tick(today=today))

    build(monday)
    build(monday)  # the same day: the idempotency key repeats
    assert jobs(pg, built) == [('near_dup_score', 'image')]

    sql(pg, "UPDATE jobs SET status = 'failed', finished_at = now() WHERE project_id = %s", built)
    build(monday + dt.timedelta(days=1))
    assert jobs(pg, built) == [('near_dup_score', 'image')] * 2

    sql(
        pg,
        "UPDATE jobs SET status = 'running', owner = 'w:1', "
        "lease_expires_at = now() + interval '2 minutes' WHERE project_id = %s AND status = 'queued'",
        built,
    )
    sql(
        pg,
        "UPDATE jobs SET status = 'completed', finished_at = now() "
        "WHERE project_id = %s AND status = 'running'",
        built,
    )
    sql(pg, "UPDATE near_dup_runs SET started_at = '2026-11-10' WHERE project_id = %s", built)
    build(monday + dt.timedelta(days=2))
    assert jobs(pg, built) == [('near_dup_score', 'image')] * 2
    assert jobs(pg, unbuilt) == []


def end_run(project: uuid.UUID, run: uuid.UUID) -> bool:
    """The end of a photo run of a library project, as ``bulk_ingest_run`` reports it."""
    record = dataclasses.replace(
        new_project_record('memories', base_curation_config()), kind='library'
    )
    with bind_project(record):
        return asyncio.run(stack_chain.start_after_run(project, run))


def test_a_library_run_end_builds_the_stacks_once_and_only_while_the_library_has_none(pg) -> None:
    fresh, built = new_project(pg), new_project(pg)
    build_level(built, 'image')
    run = insert_row(pg, fresh, 'completed', 'bulk_ingest_run')  # the build is this job's child

    assert end_run(fresh, run)
    assert end_run(fresh, run)  # the same run again: the key repeats and answers the same job
    assert not end_run(built, uuid.uuid4())  # it has a current run

    assert jobs(pg, fresh) == [('near_dup_score', 'image')]
    assert jobs(pg, built) == []


def test_a_library_without_an_active_profile_gets_no_first_build(pg) -> None:
    project = new_project(pg)
    sql(pg, "DELETE FROM config_activations WHERE project_id = %s AND axis = 'near_dup'", project)

    assert not end_run(project, uuid.uuid4())
    assert jobs(pg, project) == []
