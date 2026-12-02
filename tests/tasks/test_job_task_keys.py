"""A job's key through the job runtime, on a database (wave run, ``-m db``): minted for a flagged kind as
the person who started the job, held in the handler's context, revoked when the handler ends, however it
ends, and a job with nobody to act as fails before it runs (chapter 13 INTERFACE section 12)."""

from __future__ import annotations

import contextvars
import dataclasses
from typing import Any

import psycopg
import pytest

from src.db.session import bind_user_actor
from src.tasks.runtime import job_keys
from src.tasks.runtime.job_task import run_job


pytestmark = pytest.mark.db


@pytest.fixture
def engine(job_env: Any, wakes: Any) -> Any:
    from src.db.engine import get_sync_engine

    return get_sync_engine()


def _fresh(fn: Any, *args: Any) -> Any:
    return contextvars.Context().run(fn, *args)


def _person_in(pg: Any, project: Any) -> int:
    from _accounts_rows import member, person

    with psycopg.connect(pg.conninfo('super'), autocommit=True) as conn:
        key = person(conn)
        member(conn, project, key)
    return key


def _keys_of(pg: Any, job_id: Any) -> list[tuple[Any, ...]]:
    from fixtures.job_rows import sql

    return sql(
        pg,
        'SELECT kind, user_key, project_id, scopes, revoked_at IS NOT NULL, expires_at > now() '
        'FROM api_keys WHERE job_id = %s',
        job_id,
    )


def _flagged(kinds: Any) -> Any:
    return dataclasses.replace(kinds['t_plain'], api_scopes=('curation.write',))


def _start(engine: Any, project: Any, user: int | None) -> Any:
    from contextlib import nullcontext

    from fixtures.job_rows import start

    with bind_user_actor(user) if user is not None else nullcontext():
        return start(engine, project, 't_plain')


def test_a_flagged_job_holds_a_key_as_its_person_and_loses_it_when_it_ends(
    pg: Any, engine: Any, kinds: Any
) -> None:
    from fixtures.job_rows import make_project, sql

    project = make_project(pg)
    alice = _person_in(pg, project)
    job = _start(engine, project, alice)
    seen: dict[str, Any] = {}

    async def handler(_ctx: Any) -> None:
        seen['header'] = job_keys.authorization_header()
        seen['during'] = _keys_of(pg, job.id)

    _fresh(run_job, _flagged(kinds), handler, {}, str(job.id))
    assert seen['header']['Authorization'].startswith('Bearer op_')
    assert seen['during'] == [('job', alice, project, ['curation.write'], False, True)]
    assert _keys_of(pg, job.id) == [('job', alice, project, ['curation.write'], True, True)]
    [(status,)] = sql(pg, 'SELECT status FROM jobs WHERE id = %s', job.id)
    assert status == 'completed'


def test_the_key_is_revoked_when_the_handler_fails(pg: Any, engine: Any, kinds: Any) -> None:
    from fixtures.job_rows import make_project

    project = make_project(pg)
    alice = _person_in(pg, project)
    job = _start(engine, project, alice)

    async def handler(_ctx: Any) -> None:
        raise RuntimeError('boom')

    _fresh(run_job, _flagged(kinds), handler, {}, str(job.id))
    assert [row[4] for row in _keys_of(pg, job.id)] == [True]


def test_a_kind_that_is_not_flagged_gets_no_key(pg: Any, engine: Any, kinds: Any) -> None:
    from fixtures.job_rows import make_project

    project = make_project(pg)
    job = _start(engine, project, _person_in(pg, project))

    async def handler(_ctx: Any) -> None:
        with pytest.raises(job_keys.MissingJobKeyError):
            job_keys.authorization_header()

    _fresh(run_job, kinds['t_plain'], handler, {}, str(job.id))
    assert _keys_of(pg, job.id) == []


def test_a_job_nobody_started_acts_as_the_owner_of_its_project(
    pg: Any, engine: Any, kinds: Any
) -> None:
    from _accounts_rows import member
    from fixtures.job_rows import make_project

    project = make_project(pg)
    owner = _person_in(pg, project)
    del member
    job = _start(engine, project, None)

    async def handler(_ctx: Any) -> None:
        return None

    _fresh(run_job, _flagged(kinds), handler, {}, str(job.id))
    assert [row[1] for row in _keys_of(pg, job.id)] == [owner]


def test_a_job_with_nobody_to_act_as_fails_before_it_runs(pg: Any, engine: Any, kinds: Any) -> None:
    from fixtures.job_rows import make_project, sql

    project = make_project(pg)  # no owner member
    job = _start(engine, project, None)
    ran: list[bool] = []

    async def handler(_ctx: Any) -> None:
        ran.append(True)

    _fresh(run_job, _flagged(kinds), handler, {}, str(job.id))
    assert ran == []
    [(status, code)] = sql(pg, 'SELECT status, error_code FROM jobs WHERE id = %s', job.id)
    assert (status, code) == ('failed', 'job_key_unavailable')
    assert _keys_of(pg, job.id) == []
