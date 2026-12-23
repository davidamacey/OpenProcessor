"""Every entry point that opens a transaction binds an actor (chapter 13 INTERFACE section 7, entry points).

A request gets the principal's person (L-AU). A job's wrapper is the system and its handler the person who
started the job (``jobs.requested_by_user_key`` of the claimed row), or the system for a job no person
started. The database refuses a transaction with no actor (``actor_not_set``), so a missed entry point fails
closed; these tests find it before a deployment does. The database cases are marked ``db`` (wave run).

The system also runs: each body of every task the real Celery app registers (its task class, Celery
"Custom task classes", ``task_cls``), the periodic runner, the worker's liveness and inventory writes, the
API's startup and the tasks it starts. A script binds a process-level system actor, which neither the API
nor a worker ever sets.
"""

from __future__ import annotations

import asyncio
import contextvars
import threading
from typing import Any

import pytest
from fastapi import FastAPI
from sqlalchemy.exc import ProgrammingError
from sqlalchemy.orm import Session

from src.config.job_kinds.kind import JobKind
from src.db import session as session_mod
from src.db.session import Actor, current_actor
from src.tasks.runtime.heartbeat import JobHeartbeat
from tests._fake_args import fake_as


def _fresh(fn: Any, *args: Any) -> Any:
    """Run ``fn`` in an empty context, as a Celery pool child or a uvicorn task starts: no actor."""
    return contextvars.Context().run(fn, *args)


def _refusal(code: str) -> ProgrammingError:
    import psycopg

    return ProgrammingError(
        'SELECT op_bind_scope(...)', {}, psycopg.errors.InsufficientPrivilege(code)
    )


# --- the job runtime, offline -------------------------------------------------------------------------


def test_a_job_started_by_a_person_acts_as_that_person() -> None:
    from src.tasks.runtime.scoped import job_actor

    def body() -> Actor | None:
        with job_actor(7, 't_plain'):
            return current_actor()

    assert _fresh(body) == Actor('user', 7)


def test_a_job_no_person_started_acts_as_the_system() -> None:
    from src.tasks.runtime.scoped import job_actor

    def body() -> Actor | None:
        with job_actor(None, 't_plain'):
            return current_actor()

    assert _fresh(body) == Actor('system', None, 'job t_plain started by no person')


def test_the_wrappers_own_writes_act_as_the_system_even_under_a_person(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import uuid
    from contextlib import nullcontext

    from src.db.session import bind_user_actor
    from src.tasks.runtime import scoped

    seen: list[Actor | None] = []

    def opened(_session: object, *_a: object) -> Any:
        seen.append(current_actor())
        return nullcontext()

    monkeypatch.setattr(scoped, 'sync_project_tx', opened)
    monkeypatch.setattr(scoped, 'sync_deployment_tx', opened)

    session = fake_as(Session, object())

    def body() -> None:
        with bind_user_actor(7):
            with scoped.job_transaction(session, uuid.uuid4()):
                pass
            with scoped.job_transaction(session, None):
                pass
            with scoped.head_transaction(session):
                pass
            assert current_actor() == Actor('user', 7)

    _fresh(body)
    assert [a.kind if a else None for a in seen] == ['system', 'system', 'system']


@pytest.mark.parametrize('code', ['not_a_member', 'user_not_active'])
def test_a_refused_person_is_found_before_the_handler(
    monkeypatch: pytest.MonkeyPatch, code: str
) -> None:
    from types import SimpleNamespace

    from src.tasks.runtime import job_task

    def refused(_session: object, _project: object) -> Any:
        raise _refusal(code)

    monkeypatch.setattr(job_task, 'actor_transaction', refused)
    monkeypatch.setattr(job_task, 'get_sync_engine', lambda: None)
    job = SimpleNamespace(requested_by_user_key=7, kind='t_plain', project_id=None)
    assert _fresh(job_task._refused_actor, job) == code


def test_any_other_database_error_of_the_bind_is_raised(monkeypatch: pytest.MonkeyPatch) -> None:
    from types import SimpleNamespace

    from src.tasks.runtime import job_task

    def broken(_session: object, _project: object) -> Any:
        raise _refusal('permission denied for table jobs')

    monkeypatch.setattr(job_task, 'actor_transaction', broken)
    monkeypatch.setattr(job_task, 'get_sync_engine', lambda: None)
    job = SimpleNamespace(requested_by_user_key=7, kind='t_plain', project_id=None)
    with pytest.raises(ProgrammingError):
        _fresh(job_task._refused_actor, job)


@pytest.mark.parametrize('code', ['not_a_member', 'user_not_active'])
def test_a_handler_refused_mid_run_fails_the_job_with_the_code(
    monkeypatch: pytest.MonkeyPatch, code: str
) -> None:
    from types import SimpleNamespace

    from src.tasks.runtime import job_task

    failed: list[str] = []
    object_session = fake_as(Session, object())

    def fail(_session: object, _job: object, got: str, _message: str, outcome: str) -> object:
        failed.append(f'{got}:{outcome}')
        return object()

    monkeypatch.setattr(job_task, '_fail', fail)
    claim = fake_as(job_task._Claim, SimpleNamespace(job=SimpleNamespace(fencing_token=1)))
    no_kind = fake_as(JobKind, None)
    no_beat = fake_as(JobHeartbeat, SimpleNamespace(lost=threading.Event(), may_write=lambda: True))
    ran = job_task._Ran('error', error=_refusal(code))
    _moved, dispatch = job_task._write_terminal(object_session, no_kind, claim, no_beat, ran)
    assert failed == [f'{code}:failed']
    assert dispatch is False


# --- the job runtime on a database (wave run) ---------------------------------------------------------


@pytest.fixture
def engine(job_env: Any, wakes: Any) -> Any:
    from src.db.engine import get_sync_engine

    return get_sync_engine()


def _person_in(pg: Any, project: Any, *, state: str = 'active', member: bool = True) -> int:
    import psycopg
    from _accounts_rows import member as add_member, person

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        key = person(conn, state='active')
        if member:
            add_member(conn, project, key)
        if state != 'active':
            conn.execute('UPDATE users SET state = %s WHERE user_key = %s', (state, key))
    return key


def _start_as(engine: Any, project: Any, user_key: int | None) -> Any:
    from contextlib import nullcontext

    from fixtures.job_rows import start

    from src.db.session import bind_user_actor

    with bind_user_actor(user_key) if user_key is not None else nullcontext():
        return start(engine, project, 't_plain')


def _row(pg: Any, job_id: Any) -> tuple[Any, ...]:
    from fixtures.job_rows import sql

    [found] = sql(
        pg,
        'SELECT status, error_code, retry_count, requested_by_user_key FROM jobs WHERE id = %s',
        job_id,
    )
    return found


@pytest.mark.db
def test_a_handler_acts_as_the_person_who_started_the_job(pg: Any, engine: Any, kinds: Any) -> None:
    from fixtures.job_rows import make_project
    from sqlalchemy import text

    from src.tasks.runtime.job_task import run_job

    project = make_project(pg)
    alice = _person_in(pg, project)
    job = _start_as(engine, project, alice)
    assert job.requested_by_user_key == alice  # the column default reads the bound person
    seen: dict[str, Any] = {}

    async def handler(ctx: Any) -> None:
        seen['actor'] = current_actor()
        async with ctx.session() as session:
            seen['bound'] = (await session.execute(text('SELECT op_scope_user()'))).scalar_one()

    _fresh(run_job, kinds['t_plain'], handler, {}, str(job.id))
    assert seen == {'actor': Actor('user', alice), 'bound': alice}
    assert _row(pg, job.id)[0] == 'completed'


@pytest.mark.db
def test_a_job_no_person_started_runs_its_handler_as_the_system(
    pg: Any, engine: Any, kinds: Any
) -> None:
    from fixtures.job_rows import make_project

    from src.tasks.runtime.job_task import run_job

    project = make_project(pg)
    job = _start_as(engine, project, None)
    assert job.requested_by_user_key is None
    seen: list[Actor | None] = []

    async def handler(_ctx: Any) -> None:
        seen.append(current_actor())

    _fresh(run_job, kinds['t_plain'], handler, {}, str(job.id))
    assert [a.kind if a else None for a in seen] == ['system']


@pytest.mark.db
@pytest.mark.parametrize(
    ('change', 'code'),
    [('DELETE FROM project_members WHERE user_key = %s', 'not_a_member'),
     ("UPDATE users SET state = 'disabled' WHERE user_key = %s", 'user_not_active')],
)  # fmt: skip
def test_a_job_whose_person_lost_the_project_fails_with_the_code_and_is_not_retried(
    pg: Any, engine: Any, kinds: Any, change: str, code: str
) -> None:
    from fixtures.job_rows import make_project, sql

    from src.tasks.runtime.job_task import run_job

    project = make_project(pg)
    alice = _person_in(pg, project)
    job = _start_as(engine, project, alice)
    sql(pg, change, alice)
    ran: list[bool] = []

    async def handler(_ctx: Any) -> None:
        ran.append(True)

    _fresh(run_job, kinds['t_plain'], handler, {}, str(job.id))
    status, error_code, retry_count, _user = _row(pg, job.id)
    assert ran == []
    assert (status, error_code) == ('failed', code)
    _fresh(run_job, kinds['t_plain'], handler, {}, str(job.id))  # a second delivery claims nothing
    assert ran == []
    assert _row(pg, job.id)[:3] == ('failed', code, retry_count)


# --- every task of the app, the ticks, the worker signals, the API startup -----------------------------


def test_every_task_the_real_app_registers_runs_its_body_as_the_system(
    worker_app: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    names = sorted(worker_app.tasks)
    assert 'op.periodic.reaper' in names  # the registry is populated: the check is not vacuous
    assert 'op.periodic.job_stats' in names
    seen: dict[str, Actor | None] = {}
    for name in names:
        task = worker_app.tasks[name]

        def body(*_args: Any, _name: str = name, **_kwargs: Any) -> None:
            seen[_name] = current_actor()

        monkeypatch.setattr(task, 'run', body)
        _fresh(task)
    assert {name: actor.kind if actor else None for name, actor in seen.items()} == dict.fromkeys(
        names, 'system'
    )
    assert seen['op.periodic.reaper'] == Actor('system', None, 'celery task op.periodic.reaper')


def test_the_actor_ends_with_the_task_body(
    worker_app: Any, monkeypatch: pytest.MonkeyPatch
) -> None:
    task = worker_app.tasks['op.periodic.reaper']
    monkeypatch.setattr(task, 'run', lambda: None)

    def call_then_read() -> Actor | None:
        task()
        return current_actor()

    assert _fresh(call_then_read) is None


def test_the_api_and_the_worker_app_set_no_process_actor() -> None:
    import importlib

    importlib.import_module('src.main')  # importing the API and the worker app is the subject
    importlib.import_module('src.tasks.app')
    assert session_mod._PROCESS.actor is None
    assert _fresh(current_actor) is None


def test_the_periodic_runner_reads_the_tick_projects_as_the_system(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.services.periodic import runner

    seen: list[Actor | None] = []

    class _Session:
        def __init__(self, *_a: Any, **_k: Any) -> None:
            pass

        def __enter__(self) -> _Session:
            return self

        def __exit__(self, *_exc: object) -> None:
            return None

    def deployment(_session: object, _reason: str) -> Any:
        seen.append(current_actor())
        return _Session()

    monkeypatch.setattr(runner, 'Session', _Session)
    monkeypatch.setattr(runner, 'get_sync_engine', lambda: None)
    monkeypatch.setattr(runner, 'sync_deployment_tx', deployment)
    monkeypatch.setattr(runner.projects_repo, 'list_projects_sync', lambda _s: [])
    assert _fresh(runner.read_tick_projects) == []
    assert [a.kind if a else None for a in seen] == ['system']


def test_the_periodic_runner_runs_each_project_body_as_the_system(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import uuid
    from contextlib import asynccontextmanager

    from src.services.periodic import runner

    project = runner.TickProject(uuid.uuid4(), 'default', 1, _default_record())
    monkeypatch.setattr(runner, 'read_tick_projects', lambda: [project])

    @asynccontextmanager
    async def held(_cls: int, _obj: int = 0) -> Any:
        yield True

    monkeypatch.setattr(runner, 'tick_lock', held)
    seen: list[Actor | None] = []

    async def body(_project: object) -> None:
        seen.append(current_actor())

    _fresh(asyncio.run, runner.for_each_project(1, body, task='probe'))
    assert [a.kind if a else None for a in seen] == ['system']


def _default_record() -> Any:
    from _default_record import DEFAULT_RECORD

    return DEFAULT_RECORD


class _OpenedError(Exception):
    """Raised where a transaction would open, after the actor of that moment is recorded."""


def _open_records(seen: list[Actor | None]) -> Any:
    def opened(*_a: Any, **_k: Any) -> Any:
        seen.append(current_actor())
        raise _OpenedError

    return opened


def test_queue_liveness_touches_its_row_as_the_system(monkeypatch: pytest.MonkeyPatch) -> None:
    from src.db import engine as engine_mod
    from src.tasks import queue_liveness

    seen: list[Actor | None] = []
    monkeypatch.setattr(engine_mod, 'one_off_connection', _open_records(seen))
    with pytest.raises(_OpenedError):
        _fresh(queue_liveness.touch, 'jobs')
    assert [a.kind if a else None for a in seen] == ['system']


@pytest.mark.parametrize(
    ('method', 'args'),
    [('upsert_devices', ([],)), ('touch_devices', ([],)), ('record_capabilities', ({},))],
)
def test_the_gpu_inventory_writes_as_the_system(
    monkeypatch: pytest.MonkeyPatch, method: str, args: tuple[Any, ...]
) -> None:
    from src.tasks.runtime import inventory

    seen: list[Actor | None] = []
    monkeypatch.setattr(inventory.DbInventoryWriter, '_session', _open_records(seen))
    writer = inventory.DbInventoryWriter('jobs')
    with pytest.raises(_OpenedError):
        _fresh(getattr(writer, method), *args)
    assert [a.kind if a else None for a in seen] == ['system']


def test_the_api_startup_and_the_tasks_it_starts_act_as_the_system_and_the_warmup_does_not(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from src.app import lifespan as lifespan_module, startup_gate

    seen: dict[str, Actor | None] = {}

    def record(step: str) -> Any:
        def sync(*_a: Any, **_k: Any) -> None:
            seen[step] = current_actor()

        return sync

    def record_async(step: str) -> Any:
        async def run(*_a: Any, **_k: Any) -> None:
            seen[step] = current_actor()

        return run

    async def start_tasks() -> None:
        seen['startup step'] = current_actor()

        async def background() -> None:
            seen['background task'] = current_actor()

        await asyncio.get_running_loop().create_task(background())

    monkeypatch.setattr(lifespan_module, '_preflight', record('preflight'))
    monkeypatch.setattr(lifespan_module, '_check_store_versioning', record_async('store'))
    monkeypatch.setattr(lifespan_module, 'check_direct_upload_config', record('upload config'))
    monkeypatch.setattr(startup_gate, 'require_control_plane', record_async('control plane'))
    monkeypatch.setattr(lifespan_module, '_start_pools', record_async('pools'))
    monkeypatch.setattr(lifespan_module, '_check_core_library', record_async('core library'))
    monkeypatch.setattr(lifespan_module, '_start_background_tasks', start_tasks)
    monkeypatch.setattr(lifespan_module, '_start_event_listener', record_async('listener'))
    monkeypatch.setattr(lifespan_module, '_warm_pe_encoder', record('pe warm'))
    monkeypatch.setattr(lifespan_module, 'warm_dates', record('dates'))
    monkeypatch.setattr(lifespan_module, 'warm_detector', record('detector'))
    monkeypatch.setattr(lifespan_module, '_warm_routes', record_async('route warmup'))
    monkeypatch.setattr(lifespan_module, '_run_shutdown', record_async('shutdown'))

    async def run() -> None:
        async with lifespan_module.lifespan(FastAPI()):
            seen['serving'] = current_actor()

    _fresh(asyncio.run, run())
    warm = {'route warmup', 'serving'}
    assert {k: v.kind if v else None for k, v in seen.items() if k not in warm} == {
        k: 'system' for k in seen if k not in warm
    }
    assert len(seen) == 15
    # a request (the warmup is one) never inherits the system: it gets its actor from the principal
    assert seen['route warmup'] is None
    assert seen['serving'] is None
