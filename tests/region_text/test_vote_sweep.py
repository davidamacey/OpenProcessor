"""``op.periodic.region_text_vote`` starts a vote once readings newer than the last vote have settled.

The sweep compares the highest key of a project's readings with the marks in its
``region_text_vote_marker`` state row (``seen`` and ``voted``). A reader run stands for a reading
here: its start is half of the mark. No newer reading, a mark seen a moment ago, or region work still
pending starts nothing; a live job of the same project defers the start to the next tick.
https://docs.celeryq.dev/en/stable/userguide/periodic-tasks.html
"""

from __future__ import annotations

import asyncio
import datetime as dt
import json
from typing import TYPE_CHECKING

import pytest
from fixtures.job_rows import make_project, sql

from src.db.session import async_session_factory
from src.services.jobs.service import start_job
from src.services.periodic import region_text_vote
from src.services.periodic.runner import run_periodic


if TYPE_CHECKING:
    import uuid

KEY = 'region_text_vote_marker'


def add_reading(pg, project: uuid.UUID) -> int:
    """A reader run, newer than any mark; returns the run half of the project's mark."""
    sql(
        pg,
        'INSERT INTO region_text_runs (project_id, trigger, reader, reader_version, created_by) '
        "VALUES (%s, 'reread', 'reader', '1', 'test')",
        project,
    )
    ((run_us,),) = sql(
        pg,
        'SELECT floor(extract(epoch FROM max(started_at)) * 1000000)::bigint '
        'FROM region_text_runs WHERE project_id = %s',
        project,
    )
    return int(run_us)


def set_state(pg, project: uuid.UUID, doc: dict[str, list[int]], *, age_s: int) -> None:
    sql(
        pg,
        'INSERT INTO project_state (project_id, key, value, revision, updated_at) '
        'VALUES (%s, %s, %s::jsonb, 1, now() - make_interval(secs => %s))',
        project,
        KEY,
        json.dumps(doc),
        age_s,
    )


def state_of(pg, project: uuid.UUID) -> dict[str, list[int]] | None:
    rows = sql(
        pg, 'SELECT value FROM project_state WHERE project_id = %s AND key = %s', project, KEY
    )
    return rows[0][0] if rows else None


def vote_jobs(pg, project: uuid.UUID) -> list[str]:
    rows = sql(
        pg, "SELECT kind FROM jobs WHERE project_id = %s AND kind LIKE 'region_text_%%'", project
    )
    return [kind for (kind,) in rows]


async def start_reread(project: uuid.UUID) -> None:
    async with async_session_factory()() as session:
        await start_job(session, 'region_text_reread', project, requested_by='test')


def sweep(*, later_s: int = 0) -> object:
    now = dt.datetime.now(dt.UTC) + dt.timedelta(seconds=later_s)
    return run_periodic('region_text_vote', region_text_vote.tick(now=now))


@pytest.mark.db
@pytest.mark.usefixtures('pg_env', 'job_env', 'producer', 'wakes')
def test_a_settled_mark_starts_one_vote(pg) -> None:
    project = make_project(pg)
    run_us = add_reading(pg, project)
    set_state(pg, project, {'seen': [0, run_us], 'voted': [0, 0]}, age_s=120)
    sweep()
    sweep()  # delivered twice: the idempotency key and the exclusive group keep it to one
    assert vote_jobs(pg, project) == ['region_text_vote']


@pytest.mark.db
@pytest.mark.usefixtures('pg_env', 'job_env', 'producer', 'wakes')
def test_new_readings_are_noted_first_and_voted_once_they_have_settled(pg) -> None:
    project = make_project(pg)
    run_us = add_reading(pg, project)
    sweep()
    assert vote_jobs(pg, project) == []
    assert state_of(pg, project) == {'seen': [0, run_us]}
    sweep(later_s=60)
    assert vote_jobs(pg, project) == ['region_text_vote']


@pytest.mark.db
@pytest.mark.usefixtures('pg_env', 'job_env', 'producer', 'wakes')
def test_a_mark_noted_within_30_seconds_starts_nothing(pg) -> None:
    project = make_project(pg)
    run_us = add_reading(pg, project)
    set_state(pg, project, {'seen': [0, run_us], 'voted': [0, 0]}, age_s=5)
    sweep()
    assert vote_jobs(pg, project) == []


@pytest.mark.db
@pytest.mark.usefixtures('pg_env', 'job_env', 'producer', 'wakes')
def test_no_new_readings_means_no_job(pg) -> None:
    never, voted = make_project(pg), make_project(pg)
    run_us = add_reading(pg, voted)
    set_state(pg, voted, {'seen': [0, run_us], 'voted': [0, run_us]}, age_s=600)
    sweep()
    assert vote_jobs(pg, never) == []
    assert state_of(pg, never) is None
    assert vote_jobs(pg, voted) == []


@pytest.mark.db
@pytest.mark.usefixtures('pg_env', 'job_env', 'producer', 'wakes')
def test_a_live_reread_defers_the_vote_to_a_later_tick(pg) -> None:
    project = make_project(pg)
    run_us = add_reading(pg, project)
    set_state(pg, project, {'seen': [0, run_us], 'voted': [0, 0]}, age_s=120)
    asyncio.run(start_reread(project))
    sweep()  # job_busy is not an error: the next tick tries again
    assert vote_jobs(pg, project) == ['region_text_reread']
