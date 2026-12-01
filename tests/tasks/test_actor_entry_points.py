"""Every entry point that opens a transaction binds an actor (chapter 13 INTERFACE section 7, entry points).

A request gets the principal's person (L-AU). A job's wrapper is the system and its handler the person who
started the job (``jobs.requested_by_user_key`` of the claimed row), or the system for a job no person
started. The database refuses a transaction with no actor (``actor_not_set``), so a missed entry point fails
closed; these tests find it before a deployment does. The database cases are marked ``db`` (wave run).
"""

from __future__ import annotations

import contextvars
from typing import Any

import pytest
from sqlalchemy.exc import ProgrammingError

from src.db.session import Actor, current_actor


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

    def body() -> None:
        with bind_user_actor(7):
            with scoped.job_transaction(object(), uuid.uuid4()):  # type: ignore[arg-type]
                pass
            with scoped.job_transaction(object(), None):  # type: ignore[arg-type]
                pass
            with scoped.head_transaction(object()):  # type: ignore[arg-type]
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

    def fail(_session: object, _job: object, got: str, _message: str, outcome: str) -> object:
        failed.append(f'{got}:{outcome}')
        return object()

    monkeypatch.setattr(job_task, '_fail', fail)
    claim = SimpleNamespace(job=SimpleNamespace(fencing_token=1))
    ran = job_task._Ran('error', error=_refusal(code))
    _moved, dispatch = job_task._write_terminal(object(), None, claim, None, ran)  # type: ignore[arg-type]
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
