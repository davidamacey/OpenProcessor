"""``op.periodic.region_text_vote`` starts a vote once the readings have settled.

The marker (``project_state`` key ``region_text_vote_marker``) is touched whenever readings change;
one untouched for 30 s means the burst is over. No marker, a cleared one, or a fresh one starts
nothing; a live job of the same project defers the start to the next tick.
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
NOW = dt.datetime(2026, 1, 1, 12, 0, 0, tzinfo=dt.UTC)


@pytest.mark.parametrize(
    ('value', 'age_s', 'expected'),
    [
        ({'dirty': True}, 120, True),
        ({'dirty': True}, 30, True),
        ({'dirty': True}, 5, False),
        ({'dirty': False}, 600, False),
        ({}, 600, False),
        (None, 600, False),
    ],
)
def test_a_marker_is_settled_when_dirty_and_untouched_for_the_settle_time(
    value: object, age_s: int, expected: bool
) -> None:
    touched = NOW - dt.timedelta(seconds=age_s)
    assert region_text_vote.settled(value, touched, now=NOW) is expected


def set_marker(pg, project: uuid.UUID, *, age_s: int, dirty: bool = True) -> None:
    sql(
        pg,
        'INSERT INTO project_state (project_id, key, value, revision, updated_at) '
        'VALUES (%s, %s, %s::jsonb, 1, now() - make_interval(secs => %s))',
        project,
        KEY,
        json.dumps({'dirty': dirty}),
        age_s,
    )


def vote_jobs(pg, project: uuid.UUID) -> list[str]:
    rows = sql(
        pg, "SELECT kind FROM jobs WHERE project_id = %s AND kind LIKE 'region_text_%%'", project
    )
    return [kind for (kind,) in rows]


async def start_reread(project: uuid.UUID) -> None:
    async with async_session_factory()() as session:
        await start_job(session, 'region_text_reread', project, requested_by='test')


def sweep() -> object:
    return run_periodic('region_text_vote', region_text_vote.tick())


@pytest.mark.db
@pytest.mark.usefixtures('pg_env', 'job_env', 'producer', 'wakes')
def test_a_settled_marker_starts_one_vote(pg) -> None:
    project = make_project(pg)
    set_marker(pg, project, age_s=120)
    sweep()
    sweep()  # delivered twice: the idempotency key and the exclusive group keep it to one
    assert vote_jobs(pg, project) == ['region_text_vote']


@pytest.mark.db
@pytest.mark.usefixtures('pg_env', 'job_env', 'producer', 'wakes')
def test_a_marker_touched_within_30_seconds_starts_nothing(pg) -> None:
    project = make_project(pg)
    set_marker(pg, project, age_s=5)
    sweep()
    assert vote_jobs(pg, project) == []


@pytest.mark.db
@pytest.mark.usefixtures('pg_env', 'job_env', 'producer', 'wakes')
def test_no_new_readings_means_no_job(pg) -> None:
    never, cleared = make_project(pg), make_project(pg)
    set_marker(pg, cleared, age_s=600, dirty=False)
    sweep()
    assert vote_jobs(pg, never) == []
    assert vote_jobs(pg, cleared) == []


@pytest.mark.db
@pytest.mark.usefixtures('pg_env', 'job_env', 'producer', 'wakes')
def test_a_live_reread_defers_the_vote_to_a_later_tick(pg) -> None:
    project = make_project(pg)
    set_marker(pg, project, age_s=120)
    asyncio.run(start_reread(project))
    sweep()  # job_busy is not an error: the next tick tries again
    assert vote_jobs(pg, project) == ['region_text_reread']
