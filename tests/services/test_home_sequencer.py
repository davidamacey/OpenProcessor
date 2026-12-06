"""The home GPU sequencer's hold: a second source beside a person's queue pause.

Offline part: the two sources the claim's refusal reads, and the statements that read them. The ``db`` part (pending
the wave run: needs PostgreSQL 18) runs a person's pause and resume and the sequencer's hold against the real
claim and reaper, and shows that each side leaves the other's hold standing.
"""

from __future__ import annotations

import inspect
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from fixtures.job_rows import deployment_session, insert_row, make_project, sql
from fixtures.reaper_support import Broker, environment, reaper, status

from src.db.engine import get_sync_engine
from src.db.repos import gpu_arbiter as arbiter_repo, jobs as jobs_repo, jobs_reaper
from src.db.session import async_session_factory
from src.domain import gpu_arbiter_state as state
from src.services.jobs import blockers, queue_controls as person


# --- the two hold sources -----------------------------------------------------------------------


@pytest.fixture
def holds(monkeypatch: pytest.MonkeyPatch) -> SimpleNamespace:
    world = SimpleNamespace(person=False, document=None)
    monkeypatch.setattr(blockers.queue_controls, 'is_paused', lambda _s, _q: world.person)
    monkeypatch.setattr(blockers.arbiter_repo, 'read_value', lambda _s: world.document)
    return world


def _job(kind: str = 'library_places', queue: str = 'library') -> Any:
    return SimpleNamespace(kind=kind, queue=queue)


def _sequencer(*queues: str) -> dict[str, Any]:
    return {state.SEQUENCER: state.SequencerRecord(held_queues=queues).to_json()}


def test_a_queue_is_held_by_a_person_or_by_the_sequencer(holds: SimpleNamespace) -> None:
    assert not blockers.queue_is_held(None, _job())  # type: ignore[arg-type]
    holds.person = True
    assert blockers.queue_is_held(None, _job())  # type: ignore[arg-type]
    holds.person, holds.document = False, _sequencer('library')
    assert blockers.queue_is_held(None, _job())  # type: ignore[arg-type]
    assert not blockers.queue_is_held(None, _job(queue='media_render'))  # type: ignore[arg-type]


def test_an_erasure_runs_whoever_holds_the_queue(holds: SimpleNamespace) -> None:
    holds.person, holds.document = True, _sequencer('library')
    assert not blockers.queue_is_held(None, _job('library_erasure'))  # type: ignore[arg-type]


def test_every_statement_that_reads_a_hold_reads_both_sources() -> None:
    from src.db.repos import queue_controls

    statements = {
        'claim': str(jobs_repo._CLAIM),
        'claim refusal': str(jobs_repo._REFUSAL),
        'rule c': str(jobs_reaper._SELECT_UNDISPATCHED),
        'rule d': str(jobs_reaper._FAIL_QUEUE_WAIT),
    }
    for name, text in statements.items():
        assert 'FROM queue_controls q' in text, name
        assert f"d.key = '{state.KEY}'" in text, name
        assert f"'{{{state.SEQUENCER},{state.HELD_QUEUES}}}'" in text, name
        assert '@> to_jsonb(jobs.queue)' in text, name
    # a person's resume and pause touch only their own row
    assert 'deployment_settings' not in inspect.getsource(queue_controls.resume)
    assert 'deployment_settings' not in inspect.getsource(queue_controls.pause)


# --- on a database (pending the wave run) --------------------------------------------------------

db = pytest.mark.db
LIBRARY = 'library'


@pytest.fixture
def env(pg, pg_env, wakes, monkeypatch):
    yield from environment(pg, monkeypatch)
    sql(pg, 'DELETE FROM queue_controls')
    sql(pg, 'DELETE FROM deployment_settings WHERE key = %s', state.KEY)


def sequencer_holds(env, *queues: str) -> None:
    with deployment_session(get_sync_engine()) as session:
        arbiter_repo.set_section(
            session, state.SEQUENCER, state.SequencerRecord(held_queues=queues).to_json()
        )


def sequencer_releases(env) -> None:
    with deployment_session(get_sync_engine()) as session:
        arbiter_repo.drop_section(session, state.SEQUENCER)


def try_claim(env, project: uuid.UUID, job: uuid.UUID) -> object:
    from fixtures.job_rows import project_session

    with project_session(get_sync_engine(), project) as session:
        return jobs_repo.claim(session, job, 'owner', 60)


async def call(fn, *args):
    async with async_session_factory()() as session:
        return await fn(session, *args)


@db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_a_persons_resume_leaves_the_sequencers_hold_standing(env) -> None:
    project = make_project(env)
    job = insert_row(env, project, 'queued', kind='library_places', queue=LIBRARY)
    sequencer_holds(env, LIBRARY)
    await call(person.pause_queue, project, LIBRARY)
    await call(person.resume_queue, project, LIBRARY)

    refused = try_claim(env, project, job)

    assert getattr(refused, 'reason', None) == 'queue_paused'
    assert sql(env, "SELECT paused_at IS NULL FROM queue_controls WHERE queue = 'library'") == [
        (True,)
    ]
    assert state.sequencer_holds(
        sql(env, 'SELECT value FROM deployment_settings WHERE key = %s', state.KEY)[0][0], LIBRARY
    )


@db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_the_sequencers_release_leaves_a_persons_pause_standing(env) -> None:
    project = make_project(env)
    job = insert_row(env, project, 'queued', kind='library_places', queue=LIBRARY)
    await call(person.pause_queue, project, LIBRARY)
    sequencer_holds(env, LIBRARY)
    sequencer_releases(env)

    refused = try_claim(env, project, job)

    assert getattr(refused, 'reason', None) == 'queue_paused'
    await call(person.resume_queue, project, LIBRARY)
    assert isinstance(try_claim(env, project, job), jobs_repo.Claimed)


@db
def test_the_reaper_sends_nothing_into_a_queue_the_sequencer_holds(env) -> None:
    project = make_project(env)
    job = insert_row(env, project, 'queued', kind='library_places', queue=LIBRARY)
    broker = Broker()
    sequencer_holds(env, LIBRARY)

    reaper(broker).tick()
    assert broker.sent == []
    assert status(env, job) == 'queued'

    sequencer_releases(env)
    reaper(broker).tick()
    assert [j for _k, j in broker.sent] == [job]


@db
def test_a_job_that_waited_out_the_hold_is_not_failed_for_it(env) -> None:
    import datetime as dt

    project = make_project(env)
    long_ago = dt.datetime.now(dt.UTC) - dt.timedelta(days=2)
    job = insert_row(
        env, project, 'queued', kind='library_places', queue=LIBRARY, queued_at=long_ago,
        max_queue_wait=dt.timedelta(hours=1),
    )  # fmt: skip
    sequencer_holds(env, LIBRARY)

    report = reaper(Broker()).tick()

    assert report.queue_wait_failed == 0
    assert status(env, job) == 'queued'
