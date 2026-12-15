"""A held queue is held where the work starts: the worker's claim and the reaper, not the broker.

The job table is the queue's truth. A message already sent when the queue is held finds its row ``queued``
and is acknowledged without running; its attempt count and row are untouched and its dispatch marker is
cleared, so the resume sends it again (Celery acknowledges a delivery the task does not run:
https://docs.celeryq.dev/en/stable/userguide/tasks.html; worker remote control is not used,
https://docs.celeryq.dev/en/stable/userguide/workers.html). ``library_erasure`` always runs.
"""

from __future__ import annotations

import asyncio
import datetime as dt
import uuid
from types import SimpleNamespace
from typing import TYPE_CHECKING

import pytest
from fixtures.job_rows import insert_row, make_project, project_session, sql, start
from fixtures.reaper_support import Broker, environment, reaper, row, status
from sqlalchemy.orm import Session

from src.config.job_kinds import KINDS
from src.core.exceptions import RequestRejectedError
from src.db.engine import dispose_engines, get_sync_engine
from src.db.repos import jobs as repo, jobs_reaper
from src.db.session import async_session_factory
from src.domain.queue_words import EXEMPT_KINDS
from src.services.jobs import blockers
from src.services.jobs.service import resume_job
from src.tasks.runtime import job_task
from src.tasks.runtime.job_task import run_job
from tests._fake_args import fake_as


if TYPE_CHECKING:
    from fixtures.job_fixtures import FakeQueueHooks

LIBRARY = 'library'
HOUR = dt.timedelta(hours=1)


@pytest.fixture
def broker() -> Broker:
    return Broker()


@pytest.fixture
def env(pg, pg_env, wakes, monkeypatch):
    yield from environment(pg, monkeypatch)
    sql(pg, 'DELETE FROM queue_controls')


def hold(env, queue: str = LIBRARY) -> None:
    sql(
        env,
        "INSERT INTO queue_controls (queue, paused_at, paused_by) VALUES (%s, now(), 'test') "
        'ON CONFLICT (queue) DO UPDATE SET paused_at = now()',
        queue,
    )


def release(env, queue: str = LIBRARY) -> None:
    sql(env, 'UPDATE queue_controls SET paused_at = NULL, paused_by = NULL WHERE queue = %s', queue)


def queued(env, kind: str = 'library_places', queue: str = LIBRARY, **columns) -> uuid.UUID:
    return insert_row(env, make_project(env), 'queued', kind=kind, queue=queue, **columns)


def three_days_ago() -> dt.datetime:
    return dt.datetime.now(dt.UTC) - dt.timedelta(days=3)


def deliver(job: uuid.UUID, kind: str, runs: list[int]) -> None:
    async def handler(ctx):
        runs.append(ctx.attempt)
        return {'ok': True}

    run_job(KINDS[kind], handler, {}, str(job))


def test_the_exempt_kinds_are_registered_kinds() -> None:
    assert set(KINDS) >= EXEMPT_KINDS


def test_a_held_delivery_clears_its_marker_and_is_acknowledged(
    queue_hooks: FakeQueueHooks,
) -> None:
    head = repo.JobHead(uuid.uuid4(), None, 'library_places', None, None)
    job_task._refused(NO_SESSION, head, repo.ClaimRefused('queue_paused', 'queued'))
    assert queue_hooks.calls == [('clear', str(head.id))]


@pytest.mark.db
def test_a_message_in_the_broker_before_the_pause_is_held(env, queue_hooks) -> None:
    project = make_project(env)
    job = start(get_sync_engine(), project, 'library_places', queue=LIBRARY)
    hold(env)  # the message was sent before this; it is delivered now
    runs: list[int] = []
    deliver(job.id, 'library_places', runs)
    assert runs == []
    assert row(env, job.id)[:3] == ('queued', 0, 0)  # status, retry_count, attempt
    assert sql(env, 'SELECT count(*) FROM job_attempts WHERE job_id = %s', job.id) == [(0,)]
    assert ('clear', str(job.id)) in queue_hooks.calls

    release(env)
    deliver(job.id, 'library_places', runs)  # the resume sends it again; it runs once
    assert runs == [1]
    assert status(env, job.id) == 'completed'


@pytest.mark.db
def test_a_held_queue_stays_held_across_a_worker_restart(env, queue_hooks) -> None:
    job = queued(env)
    hold(env)
    runs: list[int] = []
    deliver(job, 'library_places', runs)
    asyncio.run(dispose_engines())  # a new worker process opens new connections
    deliver(job, 'library_places', runs)
    assert runs == []
    assert status(env, job) == 'queued'


@pytest.mark.db
def test_another_queue_is_not_held(env, queue_hooks) -> None:
    hold(env, 'media_render')
    job = queued(env)
    runs: list[int] = []
    deliver(job, 'library_places', runs)
    assert runs == [1]


@pytest.mark.db
def test_a_cancel_requested_job_is_not_called_held(env) -> None:
    job = queued(env, cancel_requested_at=dt.datetime.now(dt.UTC))
    hold(env)
    [(project,)] = sql(env, 'SELECT project_id FROM jobs WHERE id = %s', job)
    with project_session(get_sync_engine(), project) as session:
        refused = repo.claim(session, job, 'w:1', 60)
    assert refused == repo.ClaimRefused('not_queued', 'queued')


@pytest.mark.db
@pytest.mark.parametrize('kind', sorted(EXEMPT_KINDS))
def test_an_erasure_runs_while_its_queue_is_held(env, queue_hooks, kind) -> None:
    hold(env)
    job = queued(env, kind=kind)
    runs: list[int] = []
    deliver(job, kind, runs)
    assert runs == [1]


@pytest.mark.db
def test_a_held_queue_is_not_sent_again_nor_failed_for_its_wait(env, broker) -> None:
    job = queued(env, queued_at=three_days_ago(), max_queue_wait=HOUR)
    hold(env)
    for _ in range(4):  # a 30-second tick each: two minutes of ticks
        reaper(broker).tick()
    assert broker.sent == []
    assert status(env, job) == 'queued'


@pytest.mark.db
def test_a_queue_not_held_is_sent_and_failed_as_before(env, broker) -> None:
    hold(env, 'media_render')
    sent = queued(env)
    # dispatched when it was queued, so rule c leaves it and rule d fails it (as test_reaper_rules)
    late = queued(
        env,
        queued_at=three_days_ago(),
        max_queue_wait=HOUR,
        last_dispatched_at=dt.datetime.now(dt.UTC),
    )
    report = reaper(broker).tick()
    assert report.queue_wait_failed == 1
    assert status(env, late) == 'failed'
    assert [j for _k, j in broker.sent] == [sent]


@pytest.mark.db
def test_the_erasure_of_a_held_queue_is_still_sent_by_rule_c(env, broker) -> None:
    hold(env)
    job = queued(env, kind='library_erasure')
    reaper(broker).tick()
    assert [j for _k, j in broker.sent] == [job]


# --- a person's resume in a held queue --------------------------------------------------------


# The blockers read the job's fields and hand the session only to the repository calls the tests replace.
NO_SESSION = fake_as(Session, None)


def fake_job(kind: str = 'library_places', queue: str = LIBRARY) -> repo.JobRow:
    return fake_as(
        repo.JobRow,
        SimpleNamespace(kind=kind, queue=queue, project_id=None, pause_reason='user'),
    )


def no_sequencer_hold(monkeypatch) -> None:
    """The home sequencer's hold, the second source of a held queue, is absent in these person-pause cases."""
    monkeypatch.setattr(blockers.arbiter_repo, 'read_value', lambda _s: None)


def test_a_resume_in_a_held_queue_is_refused_with_its_reason(monkeypatch) -> None:
    no_sequencer_hold(monkeypatch)
    monkeypatch.setattr(blockers.queue_controls, 'is_paused', lambda _s, queue: queue == LIBRARY)
    assert blockers.resume_blocker(NO_SESSION, fake_job(), vlm_ok=True) == 'queue_paused'
    assert blockers.resume_blocker(NO_SESSION, fake_job(queue='media_render'), vlm_ok=True) is None
    assert blockers.resume_blocker(NO_SESSION, fake_job('library_erasure'), vlm_ok=True) is None


def test_a_job_paused_for_its_queue_is_the_reapers_to_resume_once_the_queue_runs(
    monkeypatch,
) -> None:
    assert 'queue_paused' in str(jobs_reaper._SELECT_SYSTEM_PAUSED)
    held = {LIBRARY}
    no_sequencer_hold(monkeypatch)
    monkeypatch.setattr(blockers.queue_controls, 'is_paused', lambda _s, queue: queue in held)
    assert blockers.queue_is_held(NO_SESSION, fake_job())
    assert not blockers.queue_is_held(NO_SESSION, fake_job(queue='media_render'))
    assert not blockers.queue_is_held(NO_SESSION, fake_job('library_erasure'))
    held.clear()
    assert not blockers.queue_is_held(NO_SESSION, fake_job())


@pytest.mark.db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_a_person_pause_stays_through_the_queue_pause_and_resumes_after_it(
    env, producer, kinds
) -> None:
    project = make_project(env)
    job = insert_row(env, project, 'paused', kind='library_places', queue=LIBRARY)
    hold(env)
    async with async_session_factory()() as session:
        with pytest.raises(RequestRejectedError) as refused:
            await resume_job(session, job, project)
    assert refused.value.status_code == 409
    assert refused.value.detail['reason'] == 'queue_paused'
    assert status(env, job) == 'paused'

    release(env)
    async with async_session_factory()() as session:
        resumed = await resume_job(session, job, project)
    assert resumed.job.status == 'queued'
