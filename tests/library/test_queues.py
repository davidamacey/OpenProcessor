"""The queues page: the closed lists, the view, hold and resume (lane L-JB).

The offline tests read the lists and the pure parts; the ``db`` tests run the service on a real database.
A hold is a deployment-wide row, so a second project shows the same state and counts only its own jobs.
"""

from __future__ import annotations

import datetime as dt
import uuid
from types import SimpleNamespace
from typing import Any

import pytest
from fixtures.job_rows import insert_row, make_project, sql
from fixtures.reaper_support import Broker, environment, reaper, status
from psycopg.types.json import Jsonb

from src.config.job_kinds import KINDS
from src.config.queue import TaskQueues
from src.core.exceptions import RequestRejectedError
from src.db.models.analysis import ANALYSER_KINDS
from src.db.repos import library_stage_runs
from src.db.session import async_session_factory
from src.domain import queue_words as words
from src.schemas.curation.library_running import StageRunRequest
from src.services.jobs import queue_controls as service
from src.services.library import stage_runs


# --- the closed lists -------------------------------------------------------------------------


def test_the_beat_and_what_a_person_waits_for_are_never_held() -> None:
    held = set(words.PAUSABLE_QUEUES)
    assert not held & {TaskQueues.PERIODIC, TaskQueues.INTERACTIVE, TaskQueues.ARBITER}
    assert not held & {TaskQueues.JOBS}  # project create and delete


def test_every_held_queue_is_known_and_has_a_label_and_a_kind() -> None:
    assert set(words.PAUSABLE_QUEUES) <= set(TaskQueues.ALL)
    assert set(words.QUEUE_LABELS) == set(words.PAUSABLE_QUEUES)
    assert all(words.kinds_of(queue) for queue in words.PAUSABLE_QUEUES)


def test_the_gpu_hold_reason_names_what_uses_the_gpu() -> None:
    assert words.gpu_hold_reason(['train']) == 'Paused while training uses the GPU.'
    assert words.gpu_hold_reason(['train', 'train']) == 'Paused while training uses the GPU.'
    assert (
        words.gpu_hold_reason(['train', 'bakeoff'])
        == 'Paused while a bake-off and training use the GPU.'
    )
    assert words.gpu_hold_reason(['somekind']) == 'Paused while a GPU job uses the GPU.'
    assert words.gpu_hold_reason([]) == 'Paused while the GPU is handed back.'


def test_the_sequencer_hold_is_served_for_exactly_the_queues_it_holds() -> None:
    value = {
        'sequencer': {
            'held_queues': [TaskQueues.LIBRARY, TaskQueues.MEDIA_ANALYSE],
            'at': 1_765_000_000.0,
        }
    }
    holds = service._gpu_holds(value, ['probe'])
    assert set(holds) == {TaskQueues.LIBRARY, TaskQueues.MEDIA_ANALYSE}
    hold = holds[TaskQueues.LIBRARY]
    assert hold.reason == 'Paused while a model test uses the GPU.'
    assert hold.since == '2025-12-06T05:46:40+00:00'
    states = service._states({}, {}, holds)
    held = {q.queue for q in states if q.gpu_hold is not None}
    assert held == {TaskQueues.LIBRARY, TaskQueues.MEDIA_ANALYSE}
    assert not any(q.paused for q in states)


def test_no_sequencer_hold_serves_none_and_a_person_pause_is_separate() -> None:
    assert service._gpu_holds(None, []) == {}
    assert (
        service._gpu_holds({'sequencer': {'held_queues': [], 'unloaded': ['m']}}, ['train']) == {}
    )
    assert all(q.gpu_hold is None for q in service._states({}, {}, {}))


def test_a_status_counts_under_a_key_that_has_a_served_word() -> None:
    assert set(words.COUNT_OF_STATUS.values()) == set(words.COUNT_LABELS)
    assert {'queued', 'running', 'paused', 'failed'} <= set(words.COUNT_OF_STATUS)


def test_the_erasure_kinds_run_on_a_held_queue_and_are_registered() -> None:
    assert set(KINDS) >= words.EXEMPT_KINDS
    assert {KINDS[k].queue for k in words.EXEMPT_KINDS} <= set(words.PAUSABLE_QUEUES)


def test_a_stage_names_a_real_job_a_held_queue_and_a_ledger_kind() -> None:
    for stage in words.STAGES:
        assert stage.job_kind in KINDS
        assert KINDS[stage.job_kind].queue in words.PAUSABLE_QUEUES
        assert stage.ledger_kind in ANALYSER_KINDS
        assert stage.scopes == ('missing',)  # no job of these takes a scope that means every photo


@pytest.mark.asyncio
@pytest.mark.parametrize('queue', ['periodic', 'interactive', 'jobs', 'nonsense'])
async def test_a_queue_that_cannot_be_held_is_not_found(queue: str) -> None:
    for act in (service.pause_queue, service.resume_queue):
        with pytest.raises(RequestRejectedError) as refused:
            await act(None, uuid.uuid4(), queue)  # type: ignore[arg-type]
        assert refused.value.status_code == 404


def test_counts_are_kept_per_queue_and_every_key_is_served() -> None:
    counts = {
        ('library_places', 'queued'): 3,
        ('library_places', 'interrupted'): 1,
        ('library_places', 'running'): 1,
        ('library_render', 'failed'): 2,
    }
    by_queue = {s.queue: s for s in service._states({}, counts, {})}
    assert by_queue['library'].counts == {'queued': 4, 'running': 1, 'paused': 0, 'failed': 0}
    assert by_queue['media_render'].counts == {'queued': 0, 'running': 0, 'paused': 0, 'failed': 2}
    assert not any(s.paused for s in by_queue.values())


# --- a hold pauses the running work that can pause, and the resume gives it back -------------


class _Session:
    """``run_sync`` runs the function at once, as the repository functions of the service expect."""

    async def run_sync(self, fn, *args):
        return fn(self, *args)


class _Tx:
    def __init__(self, session, *_args) -> None:
        self.session = session

    async def __aenter__(self):
        return self.session

    async def __aexit__(self, *_exc) -> None:
        return None


@pytest.fixture
def hold_calls(monkeypatch):
    """Running jobs as the repository reads them, the asks made through ``pause_job``, the asks cleared."""
    calls = SimpleNamespace(running=[], asked=[], refuse=set(), cleared=[], released=[])
    monkeypatch.setattr(service, 'deployment_tx', _Tx)
    monkeypatch.setattr(service.repo, 'pause', lambda _s, _q, _by: True)
    monkeypatch.setattr(service.repo, 'resume', lambda _s, q: calls.released.append(q) or True)
    monkeypatch.setattr(service.repo, 'restart_waits', lambda _s, _q: 0)
    monkeypatch.setattr(service.repo, 'running_jobs', lambda _s, _q: calls.running)
    monkeypatch.setattr(
        service.jobs_reaper, 'clear_queue_pause_asks', lambda _s, q: calls.cleared.append(q) or []
    )

    async def pause_job(_session, job_id, project, *, reason):
        calls.asked.append((job_id, project, reason))
        if job_id in calls.refuse:
            raise RequestRejectedError(409, {'error': 'job_finished', 'message': 'done'})

    async def read(_session, _project, sentence=''):
        calls.sentence = sentence

    monkeypatch.setattr(service, 'pause_job', pause_job)
    monkeypatch.setattr(service, 'read_queues', read)
    return calls


def _running(kind: str, status: str = 'running'):
    return SimpleNamespace(id=uuid.uuid4(), project_id=uuid.uuid4(), kind=kind, status=status)


@pytest.mark.asyncio
async def test_a_hold_asks_the_running_jobs_that_can_pause_and_counts_the_ones_that_finish(
    hold_calls,
) -> None:
    pausable = next(k for k, s in KINDS.items() if s.queue == 'library' and s.pausable)
    plain = next(k for k, s in KINDS.items() if s.queue == 'library' and not s.pausable)
    hold_calls.running = [
        _running(pausable),
        _running(plain),
        _running('library_erasure'),
        _running(pausable, 'cancelling'),
    ]
    await service.pause_queue(_Session(), uuid.uuid4(), 'library')  # type: ignore[arg-type]
    assert [(job, project, reason) for job, project, reason in hold_calls.asked] == [
        (hold_calls.running[0].id, hold_calls.running[0].project_id, 'queue_paused')
    ]  # only a running job of a pausable kind, never an erasure, never one being cancelled
    assert '1 running job will pause at its next step' in hold_calls.sentence
    assert '3 jobs that are running now will finish what they started' in hold_calls.sentence


@pytest.mark.asyncio
async def test_a_job_that_finished_while_the_hold_was_written_does_not_stop_the_hold(
    hold_calls,
) -> None:
    pausable = next(k for k, s in KINDS.items() if s.queue == 'library' and s.pausable)
    gone, kept = _running(pausable), _running(pausable)
    hold_calls.running = [gone, kept]
    hold_calls.refuse = {gone.id}
    await service.pause_queue(_Session(), uuid.uuid4(), 'library')  # type: ignore[arg-type]
    assert [a[0] for a in hold_calls.asked] == [gone.id, kept.id]
    assert '1 running job will pause at its next step' in hold_calls.sentence
    assert 'will finish' not in hold_calls.sentence  # the one that was gone is not running


@pytest.mark.asyncio
async def test_a_release_takes_back_the_asks_of_the_hold_and_only_those(hold_calls) -> None:
    await service.resume_queue(_Session(), uuid.uuid4(), 'library')  # type: ignore[arg-type]
    assert hold_calls.cleared == ['library']


@pytest.mark.asyncio
async def test_a_resume_of_a_queue_that_was_not_held_takes_back_nothing(
    hold_calls, monkeypatch
) -> None:
    monkeypatch.setattr(service.repo, 'resume', lambda _s, _q: False)
    await service.resume_queue(_Session(), uuid.uuid4(), 'library')  # type: ignore[arg-type]
    assert hold_calls.cleared == []


# --- a retry reads the job with its project --------------------------------------------------------------


def test_a_job_read_for_a_project_carries_the_project_predicate() -> None:
    from src.db.repos import jobs as jobs_repo

    statements: list[str] = []

    class Result:
        def mappings(self) -> Result:
            return self

        def first(self) -> None:
            return None

    class Session:
        def execute(self, statement):
            statements.append(str(statement))
            return Result()

    assert jobs_repo.get(Session(), uuid.uuid4(), project_id=uuid.uuid4()) is None  # type: ignore[arg-type]
    assert 'jobs.project_id = ' in statements[0]
    jobs_repo.get(Session(), uuid.uuid4())  # type: ignore[arg-type]
    assert (
        'jobs.project_id' not in statements[1].split('WHERE')[1]
    )  # the claim and the reaper read by id


@pytest.mark.asyncio
async def test_a_retry_names_the_project_it_reads_the_job_in(monkeypatch) -> None:
    asked: dict = {}

    def get(_s, job_id, project_id=None):
        asked.update(job=job_id, project=project_id)

    monkeypatch.setattr(service.jobs_repo, 'get', get)
    monkeypatch.setattr(service, 'project_tx', _Tx)
    project, job = uuid.uuid4(), uuid.uuid4()
    with pytest.raises(RequestRejectedError) as refused:
        await service.retry_job(_Session(), project, job)  # type: ignore[arg-type]
    assert refused.value.status_code == 404
    assert asked == {'job': job, 'project': project}


# --- what a stage counts is what its job takes ---------------------------------------------------------


def test_the_people_stage_counts_only_the_rows_its_job_takes() -> None:
    from src.db.repos import person_faces

    people = words.stage_of('people')
    assert people is not None
    assert people.ledger_states == ('pending',)
    sql = str(person_faces._PENDING)  # the work list of the assign job
    assert all(f"state = '{state}'" in sql for state in people.ledger_states)
    assert "state = 'failed'" not in sql


def test_a_stage_adds_up_only_the_states_it_counts() -> None:
    rows = {
        ('face_grouping', 'pending'): 3,
        ('face_grouping', 'failed'): 2,
        ('geocoder', 'pending'): 4,
        ('geocoder', 'failed'): 1,
        ('geocoder', 'skipped'): 9,
    }
    by_stage = {s.stage: s.n_missing for s in service._stages(rows)}
    assert by_stage == {'people': 3, 'places': 5, 'meanings': 0, 'plates': 0}


def test_the_statements_the_plan_tests_explain_are_the_ones_the_repository_sends() -> None:
    from src.db.repos import queue_controls

    restart = str(queue_controls._RESTART_WAITS)
    assert "WHERE queue = :queue AND status = 'queued'" in restart
    assert "queue = :queue AND status IN ('running', 'cancelling')" in str(queue_controls._RUNNING)


# --- hold and resume on a database ------------------------------------------------------------

db = pytest.mark.db
HOUR = dt.timedelta(hours=1)


@pytest.fixture
def reaper_broker() -> Broker:
    return Broker()


@pytest.fixture
def env(pg, pg_env, wakes, monkeypatch):
    yield from environment(pg, monkeypatch)
    sql(pg, 'DELETE FROM queue_controls')


async def call(fn, *args):
    async with async_session_factory()() as session:
        return await fn(session, *args)


def state_of(view, queue: str):
    return next(q for q in view.queues if q.queue == queue)


@db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_pause_holds_for_every_library_and_running_jobs_finish(env) -> None:
    mine, other = make_project(env), make_project(env)
    plain = next(k for k, s in KINDS.items() if s.queue == 'library' and not s.pausable)
    running = insert_row(env, mine, 'running', kind=plain, queue='library')
    insert_row(env, mine, 'queued', kind='library_places', queue='library')
    insert_row(env, other, 'queued', kind='library_places', queue='library')

    view = await call(service.pause_queue, mine, 'library')
    assert state_of(view, 'library').paused
    assert state_of(view, 'library').counts == {'queued': 1, 'running': 1, 'paused': 0, 'failed': 0}
    assert '1 job that is running now will finish' in view.sentence
    assert status(env, running) == 'running'  # nothing stops what started

    seen_by_other = await call(service.read_queues, other)
    assert state_of(seen_by_other, 'library').paused  # one machine: held for every library
    assert state_of(seen_by_other, 'library').counts['queued'] == 1  # its own jobs only
    assert not state_of(seen_by_other, 'media_render').paused


@db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_a_hold_pauses_running_pausable_jobs_and_a_release_gives_them_back_but_not_a_persons(
    env, reaper_broker
) -> None:
    project = make_project(env)
    pausable = next(k for k, s in KINDS.items() if s.queue == 'library' and s.pausable)
    ours = insert_row(env, project, 'running', kind=pausable, queue='library')
    paused_by_a_person = insert_row(env, project, 'paused', kind=pausable, queue='library')

    view = await call(service.pause_queue, project, 'library')
    assert '1 running job will pause at its next step' in view.sentence
    assert sql(
        env, 'SELECT pause_requested_at IS NOT NULL, pause_reason FROM jobs WHERE id = %s', ours
    ) == [(True, 'queue_paused')]
    # the job reaches its next step: the worker writes the pause with the reason it was asked for
    sql(
        env,
        "UPDATE jobs SET status = 'paused', owner = NULL, lease_expires_at = NULL WHERE id = %s",
        ours,
    )
    reaper(reaper_broker).tick()
    assert status(env, ours) == 'paused'  # held: the reaper leaves it while the queue is held

    await call(service.resume_queue, project, 'library')
    reaper(reaper_broker).tick()
    assert status(env, ours) == 'queued'
    assert [j for _k, j in reaper_broker.sent] == [ours]
    assert sql(env, 'SELECT pause_reason FROM jobs WHERE id = %s', ours) == [(None,)]
    assert status(env, paused_by_a_person) == 'paused'  # a person's pause stands


@db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_a_release_before_the_job_reached_its_step_takes_the_ask_back(env) -> None:
    project = make_project(env)
    pausable = next(k for k, s in KINDS.items() if s.queue == 'library' and s.pausable)
    ours = insert_row(env, project, 'running', kind=pausable, queue='library')
    asked_by_a_person = insert_row(
        env, project, 'running', kind=pausable, queue='library', pause_requested_at=dt.datetime.now(dt.UTC), pause_reason='user'
    )  # fmt: skip
    await call(service.pause_queue, project, 'library')
    await call(service.resume_queue, project, 'library')
    assert sql(
        env, 'SELECT pause_requested_at IS NOT NULL, pause_reason FROM jobs WHERE id = %s', ours
    ) == [(False, None)]
    assert sql(
        env,
        'SELECT pause_requested_at IS NOT NULL, pause_reason FROM jobs WHERE id = %s',
        asked_by_a_person,
    ) == [(True, 'user')]


@db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_pausing_twice_changes_nothing_the_second_time(env) -> None:
    project = make_project(env)
    await call(service.pause_queue, project, 'library')
    [first] = sql(env, "SELECT paused_at, paused_by FROM queue_controls WHERE queue = 'library'")
    await call(service.pause_queue, project, 'library')
    assert sql(env, "SELECT paused_at, paused_by FROM queue_controls WHERE queue = 'library'") == [
        first
    ]


@db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_resume_starts_the_wait_again_and_the_next_tick_sends_the_jobs(
    env, reaper_broker
) -> None:
    project = make_project(env)
    long_ago = dt.datetime.now(dt.UTC) - dt.timedelta(days=2)
    waiting = insert_row(
        env, project, 'queued', kind='library_places', queue='library', queued_at=long_ago,
        max_queue_wait=HOUR, last_dispatched_at=long_ago,
    )  # fmt: skip
    person_paused = insert_row(env, project, 'paused', kind='library_places', queue='library')
    await call(service.pause_queue, project, 'library')
    reaper(reaper_broker).tick()
    assert reaper_broker.sent == []
    assert status(env, waiting) == 'queued'  # not failed for the held time

    view = await call(service.resume_queue, project, 'library')
    assert not state_of(view, 'library').paused
    assert state_of(view, 'library').counts['paused'] == 1
    report = reaper(reaper_broker).tick()
    assert report.queue_wait_failed == 0  # the wait began again at the resume
    assert [j for _k, j in reaper_broker.sent] == [waiting]  # sent within one tick
    assert status(env, person_paused) == 'paused'  # a person's pause stands


@db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_resuming_a_queue_that_is_not_held_leaves_the_waits_alone(env) -> None:
    project = make_project(env)
    waiting = insert_row(env, project, 'queued', kind='library_places', queue='library')
    [(before,)] = sql(env, 'SELECT queued_at FROM jobs WHERE id = %s', waiting)
    await call(service.resume_queue, project, 'library')
    assert sql(env, 'SELECT queued_at FROM jobs WHERE id = %s', waiting) == [(before,)]


@db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_the_view_serves_the_sequencer_hold_without_a_person_pause(env) -> None:
    project = make_project(env)
    held = Jsonb(
        {'sequencer': {'held_queues': ['library', 'media_analyse'], 'at': 1_765_000_000.0}}
    )
    sql(
        env,
        "INSERT INTO deployment_settings (key, value, updated_by) VALUES ('vlm_paused_for_training', %s, 'test') "
        'ON CONFLICT (key) DO UPDATE SET value = EXCLUDED.value',
        held,
    )
    view = await call(service.read_queues, project)
    by_queue = {q.queue: q for q in view.queues}
    assert by_queue['library'].gpu_hold is not None
    assert by_queue['media_analyse'].gpu_hold is not None
    assert by_queue['backup'].gpu_hold is None
    assert not any(q.paused for q in view.queues)


@db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_a_stage_counts_the_photos_with_an_open_ledger_row(env) -> None:
    project = make_project(env)
    analyser = sql(
        env,
        "INSERT INTO analysers (kind, name, version, config_sha256) VALUES ('geocoder', 'q', '1', %s) "
        'RETURNING analyser_id',
        'b' * 64,
    )[0][0]
    for state in ('pending', 'failed', 'done', 'skipped'):
        image_id = uuid.uuid4()
        [(photo,)] = sql(
            env,
            'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, height, '
            "frame, decode_route, source) VALUES (%s, %s, %s, %s, 10, 640, 480, 1, 'gpu', 'test') "
            'RETURNING photo_key',
            project, image_id, image_id.bytes, f'source/{image_id.hex}.jpg',
        )  # fmt: skip
        sql(
            env,
            'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
            "VALUES (%s, %s, 'geocoder', %s, %s)",
            photo, project, analyser, state,
        )  # fmt: skip
    view = await call(service.read_queues, project)
    places = next(s for s in view.stages if s.stage == 'places')
    assert (places.n_missing, places.scopes, places.job_kind) == (2, ['missing'], 'library_places')
    assert next(s for s in view.stages if s.stage == 'meanings').n_missing == 0


# --- retry and clear failed -------------------------------------------------------------------


def test_a_job_has_a_word_from_its_stage_or_its_queue() -> None:
    assert words.kind_word('library_places') == 'Places'
    assert words.kind_word('library_render') == 'Movies and music'


def failed(env, project, kind: str = 'library_places', queue: str = 'library', **columns):
    return insert_row(env, project, 'failed', kind=kind, queue=queue, **columns)


@db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_a_failed_job_with_its_budget_spent_runs_again_as_a_new_job(
    env, broker, wakes
) -> None:
    project = make_project(env)
    old = failed(env, project, retry_count=3, max_attempts=3, params=Jsonb({'n': 1}))
    ref = await call(service.retry_job, project, old)
    assert ref.id != str(old)
    assert (ref.kind, ref.kind_label) == ('library_places', 'Places')
    assert sql(env, 'SELECT status, retry_count, params FROM jobs WHERE id = %s', ref.id) == [
        ('queued', 0, {'n': 1})
    ]
    assert status(env, old) == 'failed'  # the old row keeps its history
    assert broker.sent() == [ref.id]


@db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_only_a_failed_job_of_this_library_can_be_retried(env, broker, wakes) -> None:
    project, other = make_project(env), make_project(env)
    done = insert_row(env, project, 'completed', kind='library_places', queue='library')
    with pytest.raises(RequestRejectedError) as refused:
        await call(service.retry_job, project, done)
    assert (refused.value.status_code, refused.value.detail['error']) == (409, 'invalid_transition')
    with pytest.raises(RequestRejectedError) as refused:
        await call(service.retry_job, project, failed(env, other))
    assert refused.value.status_code == 404
    with pytest.raises(RequestRejectedError) as refused:
        await call(service.retry_job, project, uuid.uuid4())
    assert refused.value.status_code == 404
    assert broker.sent() == []


@db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_clear_failed_removes_this_librarys_failed_jobs_of_the_queue_only(env) -> None:
    project, other = make_project(env), make_project(env)
    gone = [failed(env, project), failed(env, project, kind='library_people_assign')]
    kept = [
        failed(env, other),  # another library's
        failed(env, project, kind='library_render', queue='media_render'),  # another queue's
        insert_row(env, project, 'completed', kind='library_places', queue='library'),
        insert_row(env, project, 'queued', kind='library_places', queue='library'),
    ]
    view = await call(service.clear_failed, project, 'library', 2)
    assert state_of(view, 'library').counts['failed'] == 0
    assert state_of(view, 'media_render').counts['failed'] == 1
    assert view.sentence == 'Removed 2 failed jobs.'
    left = {r[0] for r in sql(env, 'SELECT id FROM jobs')}
    assert left.isdisjoint(gone)
    assert set(kept) <= left


@db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_clear_failed_with_a_stale_count_removes_nothing(env) -> None:
    project = make_project(env)
    jobs = [failed(env, project), failed(env, project)]
    with pytest.raises(RequestRejectedError) as refused:
        await call(service.clear_failed, project, 'library', 1)
    assert (refused.value.status_code, refused.value.detail['error']) == (409, 'confirm_mismatch')
    assert {r[0] for r in sql(env, 'SELECT id FROM jobs')} == set(jobs)


# --- run a stage ------------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_every_scope_but_missing_is_refused_and_an_unknown_stage_is_not_found() -> None:
    project = uuid.uuid4()
    every = StageRunRequest(scope='all', confirm_count=10)
    for stage in words.STAGES:
        with pytest.raises(RequestRejectedError) as refused:
            await stage_runs.run_stage(None, project, stage.stage, every)  # type: ignore[arg-type]
        assert refused.value.status_code == 409
    with pytest.raises(RequestRejectedError) as refused:
        await stage_runs.run_stage(None, project, 'signals', StageRunRequest(scope='missing'))  # type: ignore[arg-type]
    assert refused.value.status_code == 404


@db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
@pytest.mark.parametrize(
    ('stage', 'kind'), [('places', 'library_places'), ('people', 'library_people_assign')]
)
async def test_run_for_missing_starts_one_job_of_the_stage(
    env, broker, wakes, stage: str, kind: str
) -> None:
    project = make_project(env)
    ref = await call(stage_runs.run_stage, project, stage, StageRunRequest(scope='missing'))
    assert (ref.kind, ref.id) == (kind, broker.sent()[0])
    assert sql(env, 'SELECT kind, status, params FROM jobs WHERE id = %s', ref.id) == [
        (kind, 'queued', {})
    ]
    with pytest.raises(RequestRejectedError) as busy:  # one job per stage at a time
        await call(stage_runs.run_stage, project, stage, StageRunRequest(scope='missing'))
    assert busy.value.detail['error'] == 'job_busy'


@db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_a_stage_is_refused_while_its_queue_is_paused(env, broker, wakes) -> None:
    project = make_project(env)
    await call(service.pause_queue, project, 'library')
    with pytest.raises(RequestRejectedError) as refused:
        await call(stage_runs.run_stage, project, 'places', StageRunRequest(scope='missing'))
    assert refused.value.status_code == 409
    assert refused.value.detail['message'] == words.PAUSED_REFUSAL
    assert sql(env, "SELECT count(*) FROM jobs WHERE kind = 'library_places'") == [(0,)]


@db
@pytest.mark.asyncio
@pytest.mark.usefixtures('bound_async_engine')
async def test_the_people_count_after_a_run_is_the_rows_the_job_leaves(env) -> None:
    """Pending rows are the job's work; a failed row is not, and the count never promises it."""
    from src.db.repos import person_faces
    from src.db.session import project_tx

    project = make_project(env)
    analyser = sql(
        env,
        "INSERT INTO analysers (kind, name, version, config_sha256) VALUES ('face_grouping', 'q', '1', %s) "
        'RETURNING analyser_id',
        'c' * 64,
    )[0][0]
    photos = []
    for state in ('pending', 'pending', 'failed', 'done'):
        image_id = uuid.uuid4()
        [(photo,)] = sql(
            env,
            'INSERT INTO photos (project_id, image_id, imohash, storage_key, size_bytes, width, height, '
            "frame, decode_route, source) VALUES (%s, %s, %s, %s, 10, 640, 480, 1, 'gpu', 'test') "
            'RETURNING photo_key',
            project, image_id, image_id.bytes, f'source/{image_id.hex}.jpg',
        )  # fmt: skip
        sql(
            env,
            'INSERT INTO analysis_ledger (photo_key, project_id, kind, analyser_id, state) '
            "VALUES (%s, %s, 'face_grouping', %s, %s)",
            photo, project, analyser, state,
        )  # fmt: skip
        photos.append(photo)

    view = await call(service.read_queues, project)
    people = next(s for s in view.stages if s.stage == 'people')
    async with async_session_factory()() as session, project_tx(session, project):
        taken = await person_faces.pending_photos(session, project, after=0, limit=100)
    assert people.n_missing == len(taken) == 2  # what the job would take
    sql(
        env,
        "UPDATE analysis_ledger SET state = 'done' WHERE photo_key = ANY(%s) AND state = 'pending'",
        photos,
    )
    after = next(
        s for s in (await call(service.read_queues, project)).stages if s.stage == 'people'
    )
    assert after.n_missing == 0  # the failed row stays failed and is not counted as waiting


class _Rows:
    def __init__(self, rows: list[SimpleNamespace]) -> None:
        self._rows = rows

    def __iter__(self) -> object:
        return iter(self._rows)


class _StageSession:
    """Answers the one grouped open-rows read; a second statement is a failure of the test."""

    def __init__(self, open_rows: list[SimpleNamespace]) -> None:
        self._answers = [_Rows(open_rows)]

    def execute(self, _statement: object, _params: object) -> _Rows:
        return self._answers.pop(0)


def test_the_people_stage_counts_only_what_its_job_takes_not_the_videos_it_cannot_run() -> None:
    """A video's faces come from its analysis (the video backlog line), which the people assignment
    job never takes: counting them made the stage report every video as missing and a run clear none."""
    rows = [SimpleNamespace(kind='face_grouping', state='pending', n=3)]
    session: Any = _StageSession(rows)
    counts = library_stage_runs.open_counts(session, uuid.uuid4(), ['geocoder', 'face_grouping'])
    assert counts == {('face_grouping', 'pending'): 3}
